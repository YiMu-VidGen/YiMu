# SPDX-License-Identifier: Apache-2.0

# Adapted from torchtune
# Copyright 2024 The TorchTune Authors.
# Copyright 2025 The FastVideo Authors.

from __future__ import annotations
import os
import contextlib
from collections.abc import Callable, Generator
from datetime import timedelta
from itertools import chain
from typing import Any

import torch
from torch import nn
from torch.distributed import DeviceMesh, init_device_mesh
from torch.distributed._tensor import distribute_tensor
from torch.distributed.fsdp import (CPUOffloadPolicy, FSDPModule, MixedPrecisionPolicy, fully_shard)
from torch.nn.modules.module import _IncompatibleKeys

from fastvideo.logger import init_logger
from fastvideo.models.loader.utils import (get_param_names_mapping, hf_to_custom_state_dict)
from fastvideo.models.loader.weight_utils import safetensors_weights_iterator
from fastvideo.utils import set_mixed_precision_policy, is_pin_memory_available

logger = init_logger(__name__)





# TODO(PY): move this to utils elsewhere
@contextlib.contextmanager
def set_default_dtype(dtype: torch.dtype) -> Generator[None, None, None]:
    """
    Context manager to set torch's default dtype.

    Args:
        dtype (torch.dtype): The desired default dtype inside the context manager.

    Returns:
        ContextManager: context manager for setting default dtype.

    Example:
        >>> with set_default_dtype(torch.bfloat16):
        >>>     x = torch.tensor([1, 2, 3])
        >>>     x.dtype
        torch.bfloat16


    """
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)


def maybe_load_fsdp_model(
    model_cls: type[nn.Module],
    init_params: dict[str, Any],
    weight_dir_list: list[str],
    device: torch.device,
    hsdp_replicate_dim: int,
    hsdp_shard_dim: int,
    default_dtype: torch.dtype,
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    strict: bool = True,
    cpu_offload: bool = False,
    fsdp_inference: bool = False,
    output_dtype: torch.dtype | None = None,
    pin_cpu_memory: bool = True,
    pre_fsdp_model_transform: Callable[[nn.Module], None] | None = None,
) -> torch.nn.Module:
    """Load frozen parameters using the requested FSDP mesh."""
    # NOTE(will): cast_forward_inputs=True shouldn't be needed as we are
    # manually casting the inputs to the model
    mp_policy = MixedPrecisionPolicy(param_dtype, reduce_dtype, output_dtype, cast_forward_inputs=False)

    set_mixed_precision_policy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=output_dtype,
        mp_policy=mp_policy,
    )

    logger.info("Loading model with default_dtype: %s", default_dtype)
    with set_default_dtype(default_dtype), torch.device("meta"):
        model = model_cls(**init_params)

    if pre_fsdp_model_transform is not None:
        logger.info("Applying pre-FSDP model transform to %s", type(model).__name__)
        pre_fsdp_model_transform(model)

    use_fsdp = fsdp_inference

    # Disable FSDP for MPS as it's not compatible
    from fastvideo.platforms import current_platform
    if current_platform.is_mps():
        use_fsdp = False
        logger.info("Disabling FSDP for MPS platform as it's not compatible")

    if use_fsdp:
        pin_cpu_memory = pin_cpu_memory and is_pin_memory_available()
        if current_platform.is_npu():
            with torch.device("cpu"):
                device_mesh = init_device_mesh(
                    "npu",
                    # (Replicate(), Shard(dim=0))
                    mesh_shape=(hsdp_replicate_dim, hsdp_shard_dim),
                    mesh_dim_names=("replicate", "shard"),
                )
        else:
            nccl_options = torch.distributed.ProcessGroupNCCL.Options()
            nccl_options._timeout = timedelta(seconds=1200)
            device_mesh = init_device_mesh(
                "cuda",
                # (Replicate(), Shard(dim=0))
                mesh_shape=(hsdp_replicate_dim, hsdp_shard_dim),
                mesh_dim_names=("replicate", "shard"),
                backend_override={
                    "replicate": ("nccl", nccl_options),
                    "shard": ("nccl", nccl_options),
                },
            )
        shard_model(model,
                    cpu_offload=cpu_offload,
                    reshard_after_forward=True,
                    mp_policy=mp_policy,
                    mesh=device_mesh,
                    fsdp_shard_conditions=model._fsdp_shard_conditions,
                    pin_cpu_memory=pin_cpu_memory)

    weight_iterator = safetensors_weights_iterator(weight_dir_list, to_cpu=True)
    param_names_mapping_fn = get_param_names_mapping(model.param_names_mapping)
    load_model_from_full_model_state_dict(
        model,
        weight_iterator,
        device,
        default_dtype,
        strict=strict,
        cpu_offload=cpu_offload,
        param_names_mapping=param_names_mapping_fn,
    )
    if hasattr(model, "materialize_non_persistent_buffers"):
        model.materialize_non_persistent_buffers(device=device, dtype=default_dtype)
    for n, p in chain(model.named_parameters(), model.named_buffers()):
        if p.is_meta:
            raise RuntimeError(f"Unexpected param or buffer {n} on meta device.")
        # Avoid unintended computation graph accumulation during inference
        if isinstance(p, torch.nn.Parameter):
            p.requires_grad = False
    return model


def shard_model(
    model,
    *,
    cpu_offload: bool,
    reshard_after_forward: bool = True,
    mp_policy: MixedPrecisionPolicy | None = MixedPrecisionPolicy(),  # noqa
    mesh: DeviceMesh | None = None,
    fsdp_shard_conditions: list[Callable[[str, nn.Module], bool]] = [],  # noqa
    pin_cpu_memory: bool = True,
) -> None:
    """
    Utility to shard a model with FSDP using the PyTorch Distributed fully_shard API.

    This method will over the model's named modules from the bottom-up and apply shard modules
    based on whether they meet any of the criteria from shard_conditions.

    Args:
        model (TransformerDecoder): Model to shard with FSDP.
        shard_conditions (List[Callable[[str, nn.Module], bool]]): A list of functions to determine
            which modules to shard with FSDP. Each function should take module name (relative to root)
            and the module itself, returning True if FSDP should shard the module and False otherwise.
            If any of shard_conditions return True for a given module, it will be sharded by FSDP.
        cpu_offload (bool): Move inactive parameters to CPU.
        reshard_after_forward (bool): Whether to reshard parameters and buffers after
            the forward pass. Setting this to True corresponds to the FULL_SHARD sharding strategy
            from FSDP1, while setting it to False corresponds to the SHARD_GRAD_OP sharding strategy.
        mesh (Optional[DeviceMesh]): Device mesh to use for FSDP sharding under multiple parallelism.
            Default to None.
        fsdp_shard_conditions (List[Callable[[str, nn.Module], bool]]): A list of functions to determine
            which modules to shard with FSDP.
        pin_cpu_memory (bool): If set to True, FSDP will pin the CPU memory of the offloaded parameters.

    Raises:
        ValueError: If no layer modules were sharded, indicating that no shard_condition was triggered.
    """
    # Check if we should use size-based filtering
    use_size_filtering = os.environ.get("FASTVIDEO_FSDP2_AUTOWRAP", "0") == "1"

    if not fsdp_shard_conditions:
        logger.warning("No FSDP shard conditions provided; nothing will be sharded.")
        return

    default_param_dtype = getattr(mp_policy, "param_dtype", None)
    dtype_selector = getattr(model, "_get_parameter_dtype", None)
    ignored_params: set[nn.Parameter] = set()
    if callable(dtype_selector) and default_param_dtype is not None:
        ignored_params = {
            parameter
            for name, parameter in model.named_parameters()
            if dtype_selector(name, default_param_dtype) != default_param_dtype
        }
    named_modules = list(model.named_modules())
    ignored_params_by_module = {
        id(module): ignored_params.intersection(set(module.parameters()))
        for _, module in named_modules
    }

    fsdp_kwargs = {
        "reshard_after_forward": reshard_after_forward,
        "mesh": mesh,
        "mp_policy": mp_policy,
    }
    if cpu_offload:
        fsdp_kwargs["offload_policy"] = CPUOffloadPolicy(pin_memory=pin_cpu_memory)

    # iterating in reverse to start with
    # lowest-level modules first
    num_layers_sharded = 0

    if use_size_filtering:
        # Size-based filtering mode
        min_params = int(os.environ.get("FASTVIDEO_FSDP2_MIN_PARAMS", "10000000"))
        logger.info("Using size-based filtering with threshold: %.2fM", min_params / 1e6)

        for n, m in reversed(named_modules):
            if any([shard_condition(n, m) for shard_condition in fsdp_shard_conditions]):
                # Count all parameters
                param_count = sum(p.numel() for p in m.parameters(recurse=True))

                # Skip small modules
                if param_count < min_params:
                    logger.info("Skipping module %s (%.2fM params < %.2fM threshold)", n, param_count / 1e6,
                                min_params / 1e6)
                    continue

                # Shard this module
                logger.info("Sharding module %s (%.2fM params)", n, param_count / 1e6)
                module_kwargs = fsdp_kwargs
                local_ignored_params = ignored_params_by_module[id(m)]
                if local_ignored_params:
                    module_kwargs = {**fsdp_kwargs, "ignored_params": local_ignored_params}
                fully_shard(m, **module_kwargs)
                num_layers_sharded += 1
    else:
        # Shard all modules matching conditions
        for n, m in reversed(named_modules):
            if any([shard_condition(n, m) for shard_condition in fsdp_shard_conditions]):
                module_kwargs = fsdp_kwargs
                local_ignored_params = ignored_params_by_module[id(m)]
                if local_ignored_params:
                    module_kwargs = {**fsdp_kwargs, "ignored_params": local_ignored_params}
                fully_shard(m, **module_kwargs)
                num_layers_sharded += 1

        if num_layers_sharded == 0:
            raise ValueError("No layer modules were sharded. Please check if shard conditions are working as expected.")

    # Finally shard the entire model to account for any stragglers
    root_kwargs = fsdp_kwargs
    if ignored_params:
        root_kwargs = {**fsdp_kwargs, "ignored_params": ignored_params}
    fully_shard(model, **root_kwargs)


# TODO(PY): device mesh for cfg parallel
def load_model_from_full_model_state_dict(
    model: FSDPModule | torch.nn.Module,
    full_sd_iterator: Generator[tuple[str, torch.Tensor], None, None],
    device: torch.device,
    param_dtype: torch.dtype,
    strict: bool = False,
    cpu_offload: bool = False,
    param_names_mapping: Callable[[str], tuple[str, Any, Any]] | None = None,
) -> _IncompatibleKeys:
    """
    Converting full state dict into a sharded state dict
    and loading it into the inference model.
    Args:
        model (Union[FSDPModule, torch.nn.Module]): Model to generate fully qualified names for cpu_state_dict
        full_sd_iterator (Generator): an iterator yielding (param_name, tensor) pairs
        device (torch.device): device used to move full state dict tensors
        param_dtype (torch.dtype): dtype used to move full state dict tensors
        strict (bool): flag to check if to load the model in strict mode
        cpu_offload (bool): flag to check if FSDP offload is enabled
        param_names_mapping (Optional[Callable[[str], str]]): a function that maps full param name to sharded param name
    Returns:
        ``NamedTuple`` with ``missing_keys`` and ``unexpected_keys`` fields:
            * **missing_keys** is a list of str containing the missing keys
            * **unexpected_keys** is a list of str containing the unexpected keys

    Raises:
        NotImplementedError: If got FSDP with more than 1D.
    """
    meta_sd = model.state_dict()
    named_parameters = dict(model.named_parameters())
    named_buffers = dict(model.named_buffers())
    sharded_sd = {}
    custom_param_sd, reverse_param_names_mapping = hf_to_custom_state_dict(full_sd_iterator,
                                                                           param_names_mapping)  # type: ignore
    checkpoint_key_aliases = getattr(model, "_fastvideo_checkpoint_key_aliases", {})
    if checkpoint_key_aliases:
        for original_name, transformed_name in checkpoint_key_aliases.items():
            if original_name not in custom_param_sd:
                continue
            if transformed_name in custom_param_sd:
                raise ValueError(f"Checkpoint transform maps multiple tensors to {transformed_name!r}")
            custom_param_sd[transformed_name] = custom_param_sd.pop(original_name)
            reverse_param_names_mapping[transformed_name] = reverse_param_names_mapping.pop(original_name)
    # Consume checkpoint tensors destructively while materializing the device
    # state. Keeping ``custom_param_sd`` intact here retains a full CPU copy as
    # ``sharded_sd`` grows to a full device copy, which can exceed unified-memory
    # systems even when the final model itself fits comfortably.
    for target_param_name in tuple(custom_param_sd):
        full_tensor = custom_param_sd.pop(target_param_name)
        meta_sharded_param = meta_sd.get(target_param_name)
        if meta_sharded_param is None:
            # Some checkpoints include extra entries that are not part of the
            # instantiated model's state_dict (e.g. `_extra_state` keys from
            # some FSDP checkpoint formats). These can be safely skipped.
            if (target_param_name.endswith("._extra_state") or target_param_name.endswith("_extra_state")):
                logger.warning(
                    "Skipping non-parameter checkpoint key: %s",
                    target_param_name,
                )
                continue

            # For non-strict loads, treat this as an "unexpected key" and skip it
            # (mirrors torch.nn.Module.load_state_dict(strict=False)).
            if not strict:
                logger.warning(
                    "Skipping unexpected checkpoint key (not present in model): %s",
                    target_param_name,
                )
                continue

            raise ValueError(
                f"Parameter {target_param_name} not found in custom model state dict. The hf to custom mapping may be incorrect."
            )
        target_dtype = param_dtype
        dtype_selector = getattr(model, "_get_parameter_dtype", None)
        if callable(dtype_selector):
            target_dtype = dtype_selector(target_param_name, param_dtype)
        if not hasattr(meta_sharded_param, "device_mesh"):
            full_tensor = full_tensor.to(device=device, dtype=target_dtype)
            target_param = named_parameters.get(target_param_name)
            weight_loader = getattr(target_param, "weight_loader", None)
            # Gated on a shape mismatch: only fused/stacked params with a custom
            # weight_loader (e.g. Qwen3's merged QKV/gate-up) take this path.
            # Existing models whose unsharded params match the checkpoint shape
            # fall through to the original `sharded_tensor = full_tensor` below.
            if target_param is not None and callable(weight_loader) and tuple(target_param.shape) != tuple(
                    full_tensor.shape):
                loaded_param = nn.Parameter(torch.empty(tuple(target_param.shape), device=device, dtype=target_dtype),
                                            requires_grad=False)
                for attr_name, attr_value in vars(target_param).items():
                    setattr(loaded_param, attr_name, attr_value)
                weight_loader(loaded_param, full_tensor)
                sharded_tensor = loaded_param.data
            else:
                # In cases where parts of the model aren't sharded, some parameters will be plain tensors.
                sharded_tensor = full_tensor
        else:
            # Only transfer this rank's slice. All ranks read the same CPU checkpoint.
            from torch.distributed.tensor import DTensor
            from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
            mesh, placements = meta_sharded_param.device_mesh, meta_sharded_param.placements
            shape, offset = compute_local_shape_and_global_offset(full_tensor.shape, mesh, placements)
            local = full_tensor[tuple(slice(i, i + n) for i, n in zip(offset, shape))]
            local = local.to(device=device, dtype=target_dtype, copy=True).contiguous()
            sharded_tensor = DTensor.from_local(local, mesh, placements, run_check=False,
                                                shape=full_tensor.shape, stride=full_tensor.stride())
            if cpu_offload:
                sharded_tensor = sharded_tensor.cpu()
        if target_param_name in named_buffers:
            sharded_sd[target_param_name] = sharded_tensor
        else:
            sharded_sd[target_param_name] = nn.Parameter(sharded_tensor)

    model.reverse_param_names_mapping = reverse_param_names_mapping
    unused_keys = set(meta_sd.keys()) - set(sharded_sd.keys())
    if unused_keys:
        logger.debug("Loading %d additional tensors", len(unused_keys))

    # List of allowed parameter name patterns
    ALLOWED_NEW_PARAM_PATTERNS = ["gate_compress", "proj_l"]  # Can be extended as needed
    missing_parameter_initializer = getattr(model, "_fastvideo_missing_parameter_initializer", None)
    for new_param_name in sorted(unused_keys):
        meta_sharded_param = meta_sd.get(new_param_name)
        if meta_sharded_param is None:
            raise RuntimeError(f"Missing meta state for unloaded parameter {new_param_name!r}")
        target_dtype = param_dtype
        dtype_selector = getattr(model, "_get_parameter_dtype", None)
        if callable(dtype_selector):
            target_dtype = dtype_selector(new_param_name, param_dtype)

        initialized_tensor = None
        if callable(missing_parameter_initializer):
            initialized_tensor = missing_parameter_initializer(
                new_param_name,
                meta_sharded_param.shape,
                target_dtype,
            )

        if initialized_tensor is None and not any(pattern in new_param_name for pattern in ALLOWED_NEW_PARAM_PATTERNS):
            logger.error("Unsupported new parameter: %s. Allowed patterns: %s", new_param_name,
                         ALLOWED_NEW_PARAM_PATTERNS)
            raise ValueError(f"New parameter '{new_param_name}' is not supported. "
                             f"Currently only parameters containing {ALLOWED_NEW_PARAM_PATTERNS} are allowed.")
        if initialized_tensor is None:
            initialized_tensor = torch.zeros(tuple(meta_sharded_param.shape), device="cpu", dtype=target_dtype)
        else:
            if tuple(initialized_tensor.shape) != tuple(meta_sharded_param.shape):
                raise ValueError(f"Initializer returned shape {tuple(initialized_tensor.shape)} for {new_param_name!r}; "
                                 f"expected {tuple(meta_sharded_param.shape)}")
            initialized_tensor = initialized_tensor.to(dtype=target_dtype)
        if not hasattr(meta_sharded_param, "device_mesh"):
            sharded_tensor = initialized_tensor.to(device=device)
        else:
            full_tensor = initialized_tensor.to(device=device)
            sharded_tensor = distribute_tensor(
                full_tensor,
                meta_sharded_param.device_mesh,
                meta_sharded_param.placements,
            )
            if cpu_offload:
                sharded_tensor = sharded_tensor.cpu()
        sharded_sd[new_param_name] = nn.Parameter(sharded_tensor)

    # choose `assign=True` since we cannot call `copy_` on meta tensor
    return model.load_state_dict(sharded_sd, strict=strict, assign=True)
