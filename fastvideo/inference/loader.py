# SPDX-License-Identifier: Apache-2.0
"""Load MiniMax-H3 with sharded YiMu weights and separate Pika factors."""

from dataclasses import dataclass, field
from pathlib import Path
from safetensors import safe_open
from fastvideo.attention.selector import _component_attention_backend_scope
from fastvideo.configs.pipelines.minimax_h3 import MiniMaxH3PipelineConfig
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.layers.lora.linear import AdapterLinear, adapter_keys
from fastvideo.models.loader.component_loader import PipelineComponentLoader
from fastvideo.platforms import AttentionBackendEnum


@dataclass
class InferenceConfig:
    world_size: int
    height: int = 768
    width: int = 1344
    pipeline_config: MiniMaxH3PipelineConfig = field(default_factory=MiniMaxH3PipelineConfig)


def make_inference_args(settings: InferenceConfig, *, model_path: str, single: bool = False) -> FastVideoArgs:
    size = 1 if single else settings.world_size
    settings.pipeline_config.dit_precision = "bf16"
    settings.pipeline_config.check_pipeline_config()
    return FastVideoArgs(pipeline_config=settings.pipeline_config, world_size=size)


def attach_adapter(model, weights, names):
    """Use the file's projection names and dimensions to build the adapter on meta."""
    keys = set(weights.keys())
    aliases = {}
    for name in names:
        parent, _, attr = name.rpartition(".")
        layer = model.get_submodule(name)
        rank, width = weights.get_slice(name + ".lora_A.weight").get_shape()
        height, other_rank = weights.get_slice(name + ".lora_B.weight").get_shape()
        if rank != other_rank or (height, width) != tuple(layer.weight.shape):
            raise ValueError(f"Incompatible adapter dimensions for {name}")
        for field_name in layer.state_dict():
            aliases[f"{name}.{field_name}"] = f"{name}.base_layer.{field_name}"
        setattr(model.get_submodule(parent), attr, AdapterLinear(layer, rank))

    loaded = set()

    def read_tensor(name, shape, dtype):
        key = name + ".weight"
        if key not in keys:
            return None
        loaded.add(key)
        return weights.get_tensor(key).to(dtype=dtype)

    model._fastvideo_checkpoint_key_aliases = aliases
    model._fastvideo_missing_parameter_initializer = read_tensor
    return loaded


def load_transformer(base: Path, pika_path: Path, scene_path: Path, settings: InferenceConfig):
    settings.pipeline_config.dit_config.uniform_parameter_dtype = True
    args = make_inference_args(settings, model_path=str(base))
    with safe_open(scene_path, framework="pt") as weights, safe_open(pika_path, framework="pt") as pika:
        pairs = adapter_keys(weights, pika, pika_path.with_name("manifest.json"))
        loaded = set()

        def prepare(model):
            nonlocal loaded
            loaded = attach_adapter(model, weights, pairs)

        args._pre_fsdp_model_transform = prepare
        with _component_attention_backend_scope(AttentionBackendEnum.TORCH_SDPA, component="transformer_ref"):
            model = PipelineComponentLoader.load_module(
                module_name="transformer_ref",
                component_model_path=str(base / "transformer_ref"),
                transformers_or_diffusers="diffusers",
                fastvideo_args=args,
            )
        if loaded != set(weights.keys()):
            raise ValueError("Incomplete adapter load")
        del model._fastvideo_missing_parameter_initializer
        del model._fastvideo_checkpoint_key_aliases

        # Attach after FSDP initialization so the FP32 factors keep their original precision.
        for name, source in pairs.items():
            layer = model.get_submodule(name)
            for side in "AB":
                tensor = pika.get_tensor(f"{source}.lora_{side}.default.weight")
                layer.register_buffer(f"pika_{side}", tensor.to(layer.lora_A.device).float(), persistent=False)
    return model.requires_grad_(False).eval()
