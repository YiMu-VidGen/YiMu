# SPDX-License-Identifier: Apache-2.0

import glob
import os
from copy import deepcopy

import torch
from safetensors.torch import load_file as safetensors_load_file
from transformers import AutoProcessor, AutoTokenizer

from fastvideo.attention.selector import (
    _component_attention_backend_scope,
    record_resolved_attention_backend,
)
from fastvideo.configs.models import EncoderConfig
from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.models.hf_transformer_utils import get_diffusers_config
from fastvideo.models.loader.fsdp_load import maybe_load_fsdp_model, shard_model
from fastvideo.models.loader.utils import set_default_torch_dtype
from fastvideo.utils import PRECISION_TO_TYPE

from fastvideo.models.loader.weight_utils import resolve_safetensors_files, safetensors_weights_iterator

logger = init_logger(__name__)


class TextEncoderLoader:
    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        model_config = get_diffusers_config(model=model_path)
        model_config.pop("_name_or_path", None)
        model_config.pop("transformers_version", None)
        model_config.pop("model_type", None)
        model_config.pop("tokenizer_class", None)
        model_config.pop("torch_dtype", None)
        cfg = fastvideo_args.pipeline_config
        encoder_config = cfg.text_encoder_configs[0]
        encoder_config.update_model_arch(model_config)
        record_resolved_attention_backend(encoder_config)
        if "MiniMaxH3Qwen3VLConditioner" not in encoder_config.architectures:
            raise ValueError(f"Unsupported encoder: {encoder_config.architectures}")
        return self._load_sharded_qwen(model_path, encoder_config, cfg.text_encoder_precisions[0])

    def _load_sharded_qwen(self, model_path: str, model_config: EncoderConfig, dtype: str) -> torch.nn.Module:
        """Build on meta and copy only this rank's parameter slices to the GPU."""
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        from fastvideo.models.encoders.minimax_h3_qwen3_vl import MiniMaxH3Qwen3VLConditioner
        from fastvideo.models.loader.fsdp_load import set_default_dtype

        precision = PRECISION_TO_TYPE[dtype]
        device = torch.device("cuda", torch.cuda.current_device())
        with set_default_dtype(precision), torch.device("meta"):
            model = MiniMaxH3Qwen3VLConditioner(model_config)
        # Reconstruct only small non-persistent rotary constants on CPU.
        buffers = {}
        for name, module in model.named_modules():
            if hasattr(module, "inv_freq"):
                if "TextRotary" in type(module).__name__:
                    dimension = model_config.head_dim
                    theta = model_config.rope_theta
                else:
                    dimension = module.inv_freq.numel() * 2
                    theta = 10000.0
                buffers[name + ".inv_freq"] = 1.0 / (
                    theta ** (torch.arange(0, dimension, 2, dtype=torch.float32) / dimension)
                )

        mesh = init_device_mesh("cuda", (torch.distributed.get_world_size(),))
        shard_model(
            model,
            cpu_offload=False,
            reshard_after_forward=True,
            mesh=mesh,
            fsdp_shard_conditions=model._fsdp_shard_conditions,
            pin_cpu_memory=False,
        )

        params = dict(model.named_parameters())
        loaded = set()
        files = resolve_safetensors_files(model_path)
        for source, tensor in safetensors_weights_iterator(files, to_cpu=True):
            if source == "lm_head.weight":
                continue
            name = source[6:] if source.startswith("model.") else source
            if model._is_omitted_checkpoint_key(name):
                continue
            if name not in params:
                raise ValueError("Unexpected Qwen tensor " + name)
            template = params[name]
            if tuple(tensor.shape) != tuple(template.shape):
                raise ValueError("Shape mismatch " + name)
            if isinstance(template, DTensor):
                shape, offset = compute_local_shape_and_global_offset(
                    tensor.shape, template.device_mesh, template.placements
                )
                local = (
                    tensor[tuple(slice(a, a + b) for a, b in zip(offset, shape))]
                    .to(dtype=template.dtype, device=device, copy=True)
                    .contiguous()
                )
                value = DTensor.from_local(
                    local,
                    template.device_mesh,
                    template.placements,
                    run_check=False,
                    shape=template.shape,
                    stride=template.stride(),
                )
            else:
                value = tensor.to(dtype=template.dtype, device=device, copy=True)
            parent, _, attr = name.rpartition(".")
            model.get_submodule(parent).register_parameter(attr, torch.nn.Parameter(value, requires_grad=False))
            loaded.add(name)

        if loaded != set(params):
            raise ValueError("Missing Qwen tensors " + str(set(params) - loaded))
        for name, value in buffers.items():
            parent, _, attr = name.rpartition(".")
            setattr(model.get_submodule(parent), attr, value.to(device))
        model.load_state_dict({}, strict=False)
        assert not any(p.is_meta for p in model.parameters())
        assert not any(b.is_meta for b in model.buffers())
        return model.eval()


def _load_vae(model_path, args, audio):
    from fastvideo.models.vaes.minimax_h3_video import AutoencoderKLMiniMaxH3
    from fastvideo.models.vaes.minimax_h3_audio import AutoencoderKLMiniMaxH3Audio

    cfg = args.pipeline_config
    config = get_diffusers_config(model=model_path)
    expected = "AutoencoderKLMiniMaxH3Audio" if audio else "AutoencoderKLMiniMaxH3"
    if config.pop("_class_name") != expected:
        raise ValueError(f"Expected {expected} at {model_path}")
    config.pop("_name_or_path", None)
    device = torch.device("cpu") if args.vae_cpu_offload else get_local_torch_device()
    dtype = torch.float32 if audio else PRECISION_TO_TYPE[cfg.vae_precision]
    with set_default_torch_dtype(dtype):
        vae_config = deepcopy(cfg.audio_vae_config) if audio else cfg.vae_config
        vae_config.update_model_arch(config)
        vae_cls = AutoencoderKLMiniMaxH3Audio if audio else AutoencoderKLMiniMaxH3
        vae = vae_cls(vae_config).to(device=device, dtype=dtype)
    loaded = {}
    for f in glob.glob(os.path.join(model_path, "*.safetensors")):
        loaded.update(safetensors_load_file(f))
    vae.load_state_dict(loaded, strict=True)
    return vae.eval()


class TransformerLoader:
    def load(self, model_path: str, fastvideo_args: FastVideoArgs):
        from fastvideo.models.dits.minimax_h3 import MiniMaxH3Transformer3DModel

        config = get_diffusers_config(model=model_path)
        hf_config = deepcopy(config)
        if config.pop("_class_name") != "MiniMaxH3Transformer3DModel":
            raise ValueError(f"Expected MiniMax H3 transformer at {model_path}")
        config.pop("_name_or_path", None)
        dit_config = deepcopy(fastvideo_args.pipeline_config.dit_config)
        dit_config.update_model_arch(config)
        safetensors_list = glob.glob(os.path.join(str(model_path), "*.safetensors"))
        if not safetensors_list:
            raise ValueError(f"No safetensors files found in {model_path}")
        default_dtype = PRECISION_TO_TYPE[fastvideo_args.pipeline_config.dit_precision]
        record_resolved_attention_backend(dit_config)
        model = maybe_load_fsdp_model(
            model_cls=MiniMaxH3Transformer3DModel,
            init_params={"config": dit_config, "hf_config": hf_config},
            weight_dir_list=safetensors_list,
            device=get_local_torch_device(),
            hsdp_replicate_dim=1,
            hsdp_shard_dim=fastvideo_args.world_size,
            strict=True,
            cpu_offload=False,
            pin_cpu_memory=False,
            fsdp_inference=True,
            default_dtype=default_dtype,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            output_dtype=None,
            pre_fsdp_model_transform=getattr(fastvideo_args, "_pre_fsdp_model_transform", None),
        )
        return model.eval()


class PipelineComponentLoader:
    """Load only the six components in the local Ref2VA checkpoint."""

    @staticmethod
    def load_module(module_name, component_model_path, transformers_or_diffusers, fastvideo_args):
        path = component_model_path
        cfg = fastvideo_args.pipeline_config
        with _component_attention_backend_scope("TORCH_SDPA", component=module_name):
            if module_name == "transformer_ref":
                return TransformerLoader().load(path, fastvideo_args)
            if module_name == "text_encoder":
                return TextEncoderLoader().load(path, fastvideo_args)
            if module_name in ("vae", "audio_vae"):
                return _load_vae(path, fastvideo_args, module_name == "audio_vae")
            if module_name == "processor":
                return AutoProcessor.from_pretrained(path, local_files_only=True)
            if module_name == "tokenizer":
                tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
                side = getattr(cfg.text_encoder_configs[0].arch_config, "padding_side", None)
                if side:
                    tokenizer.padding_side = side
                if tokenizer.pad_token is None and tokenizer.eos_token is not None:
                    tokenizer.pad_token = tokenizer.eos_token
                return tokenizer
        raise ValueError(f"Unsupported H3 component: {module_name}")
