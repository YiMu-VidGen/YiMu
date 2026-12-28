# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/utils.py

import importlib
import importlib.util
import json
import os
import threading
from dataclasses import dataclass
from functools import cache
from typing import Any, cast

import torch

from torch.distributed.fsdp import MixedPrecisionPolicy

import fastvideo.envs as envs
from fastvideo.logger import init_logger

logger = init_logger(__name__)

PRECISION_TO_TYPE = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

STR_BACKEND_ENV_VAR: str = "FASTVIDEO_ATTENTION_BACKEND"


def find_nccl_library() -> str:
    """
    We either use the library file specified by the `FASTVIDEO_NCCL_SO_PATH`
    environment variable, or we find the library file brought by PyTorch.
    After importing `torch`, `libnccl.so.2` or `librccl.so.1` can be
    found by `ctypes` automatically.
    """
    so_file = envs.FASTVIDEO_NCCL_SO_PATH

    # manually load the nccl library
    if so_file:
        logger.info("Found nccl from environment variable FASTVIDEO_NCCL_SO_PATH=%s", so_file)
    else:
        if torch.version.cuda is not None:
            so_file = "libnccl.so.2"
        elif torch.version.hip is not None:
            so_file = "librccl.so.1"
        else:
            raise ValueError("NCCL only supports CUDA and ROCm backends.")
        logger.info("Found nccl from library %s", so_file)
    return str(so_file)


prev_set_stream = torch.cuda.set_stream

_current_stream = None


def _patched_set_stream(stream: torch.cuda.Stream | None) -> None:
    global _current_stream
    _current_stream = stream
    if stream is not None:
        prev_set_stream(stream)


torch.cuda.set_stream = _patched_set_stream


def current_stream() -> torch.cuda.Stream | None:
    """
    replace `torch.cuda.current_stream()` with `fastvideo.utils.current_stream()`.
    it turns out that `torch.cuda.current_stream()` is quite expensive,
    as it will construct a new stream object at each call.
    here we patch `torch.cuda.set_stream` to keep track of the current stream
    directly, so that we can avoid calling `torch.cuda.current_stream()`.

    the underlying hypothesis is that we do not call `torch._C._cuda_setStream`
    from C/C++ code.
    """
    from fastvideo.platforms import current_platform

    # For non-CUDA platforms, return None
    if not current_platform.is_cuda_alike():
        return None

    global _current_stream
    if _current_stream is None:
        # when this function is called before any stream is set,
        # we return the default stream.
        # On ROCm using the default 0 stream in combination with RCCL
        # is hurting performance. Therefore creating a dedicated stream
        # per process
        _current_stream = torch.cuda.Stream() if current_platform.is_rocm() else torch.cuda.current_stream()
    return _current_stream


def resolve_obj_by_qualname(qualname: str) -> Any:
    """
    Resolve an object by its fully qualified name.
    """
    module_name, obj_name = qualname.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, obj_name)


# From vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/utils.py
def import_pynvml():
    """Use the NVML bindings provided by nvidia-ml-py."""
    import pynvml

    return pynvml


def verify_model_config_and_directory(
    model_path: str,
    required_component_dirs: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """
    Verify that the model directory contains a valid Diffusers configuration.

    Args:
        model_path: Path to the model directory
        required_component_dirs: Component directories required by the selected
            pipeline. ``None`` preserves full-snapshot validation; an empty
            collection validates only the manifest.

    Returns:
        The loaded model configuration as a dictionary
    """

    # Some Diffusers checkpoints publish a modular manifest instead of model_index.json.
    config_filename = next(
        (
            name
            for name in ("model_index.json", "modular_model_index.json")
            if os.path.isfile(os.path.join(model_path, name))
        ),
        None,
    )
    if config_filename is None:
        raise ValueError(
            f"Model directory {model_path} does not contain model_index.json or "
            "modular_model_index.json. Only Hugging Face Diffusers format is supported."
        )
    config_path = os.path.join(model_path, config_filename)

    # Load the config first so directory checks below can be conditional on
    # what the manifest actually declares.
    with open(config_path) as f:
        config = json.load(f)

    if required_component_dirs is not None:
        for component_dir in required_component_dirs:
            if not os.path.isdir(os.path.join(model_path, component_dir)):
                raise ValueError(
                    f"Model directory {model_path} is missing the selected "
                    f"{component_dir}/ component directory."
                )
    return config


@dataclass
class MixedPrecisionState:
    param_dtype: torch.dtype | None = None
    reduce_dtype: torch.dtype | None = None
    output_dtype: torch.dtype | None = None
    compute_dtype: torch.dtype | None = None
    mp_policy: MixedPrecisionPolicy | None = None


# Thread-local storage for mixed precision state
_mixed_precision_state = threading.local()


def get_mixed_precision_state() -> MixedPrecisionState:
    """Get the current mixed precision state."""
    if not hasattr(_mixed_precision_state, "state"):
        raise ValueError("Mixed precision state not set")
    return cast(MixedPrecisionState, _mixed_precision_state.state)


def set_mixed_precision_policy(
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    output_dtype: torch.dtype | None = None,
    mp_policy: MixedPrecisionPolicy | None = None,
):
    """Set mixed precision policy globally.

    Args:
        param_dtype: Parameter dtype
        reduce_dtype: Reduction dtype used for gradients
        output_dtype: Optional output dtype
    """
    state = MixedPrecisionState(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=output_dtype,
        mp_policy=mp_policy,
    )
    _mixed_precision_state.state = state


def get_compute_dtype() -> torch.dtype:
    """Get the current compute dtype from mixed precision policy.

    Returns:
        torch.dtype: The compute dtype to use, defaults to get_default_dtype() if no policy set
    """
    if not hasattr(_mixed_precision_state, "state"):
        return torch.get_default_dtype()
    else:
        state = get_mixed_precision_state()
        return state.param_dtype


def _probe_pin_memory() -> bool:
    from fastvideo.platforms import current_platform

    if current_platform.is_cpu() or current_platform.is_mps() or current_platform.is_npu():
        return False

    try:
        if torch.cuda.is_available():
            torch.cuda.current_device()
        _ = torch.empty(1024, device="cpu").pin_memory()
        _ = torch.empty(1024, device="cpu", pin_memory=True)
    except Exception as exc:
        logger.warning("Pinned memory is unavailable: %s", exc)
        return False

    return True


@cache
def _cached_pin_memory_available(pid: int) -> bool:
    return _probe_pin_memory()


def is_pin_memory_available() -> bool:
    return _cached_pin_memory_available(os.getpid())
