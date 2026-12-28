# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from fastvideo.configs.models import DiTConfig, EncoderConfig, VAEConfig, UpsamplerConfig
from fastvideo.configs.models.encoders import BaseEncoderOutput
from fastvideo.logger import init_logger

logger = init_logger(__name__)


def preprocess_text(prompt: str) -> str:
    return prompt


def postprocess_text(output: BaseEncoderOutput) -> torch.tensor:
    raise NotImplementedError


# config for a single pipeline
@dataclass
class PipelineConfig:
    """Base configuration for all pipeline architectures."""

    model_path: str = ""
    pipeline_config_path: str | None = None

    # Video generation parameters
    embedded_cfg_scale: float = 6.0
    flow_shift: float | None = None
    flow_shift_sr: float | None = None
    disable_autocast: bool = False
    # When True, the scheduler's Euler update runs in fp32 outside the autocast
    # block (Diffusers-style; avoids BF16 drift over multiple steps). Flux2 sets
    # this True for reference parity; other models keep the legacy in-autocast
    # behavior to preserve existing SSIM references.
    scheduler_step_in_fp32: bool = False

    # Model configuration
    dit_config: DiTConfig = field(default_factory=DiTConfig)
    dit_precision: str = "bf16"
    upsampler_config: UpsamplerConfig = field(default_factory=UpsamplerConfig)
    upsampler_precision: str = "fp32"

    # VAE configuration
    vae_config: VAEConfig = field(default_factory=VAEConfig)
    vae_precision: str = "fp32"
    # Optional decode-only precision override. When None, the decode stage falls
    # back to `vae_precision`. This lets a pipeline run a faster, lossless bf16
    # decode while keeping a higher-precision *encode* (the image/video VAE
    # encode seeds the denoising trajectory, so lowering its precision can shift
    # the output for I2V/streaming models — decode is output-only and safe to lower).
    vae_decode_precision: str | None = None
    vae_tiling: bool = True
    vae_sp: bool = True

    # Image encoder configuration
    image_encoder_config: EncoderConfig = field(default_factory=EncoderConfig)
    image_encoder_precision: str = "fp32"
    # Optional multi-encoder contract. Existing pipelines continue to use the
    # singular fields above; V2A and other multimodal pipelines can opt into
    # indexed ``image_encoder``, ``image_encoder_2``, ... components.
    image_encoder_configs: tuple[EncoderConfig, ...] | None = None
    image_encoder_precisions: tuple[str, ...] | None = None

    # Text encoder configuration
    DEFAULT_TEXT_ENCODER_PRECISIONS = ("fp32",)
    text_encoder_configs: tuple[EncoderConfig, ...] = field(default_factory=lambda: (EncoderConfig(),))
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("fp32",))
    preprocess_text_funcs: tuple[Callable[[str], str], ...] = field(default_factory=lambda: (preprocess_text,))
    postprocess_text_funcs: tuple[Callable[[BaseEncoderOutput], torch.tensor], ...] = field(
        default_factory=lambda: (postprocess_text,)
    )

    def check_pipeline_config(self) -> None:
        if self.vae_sp and not self.vae_tiling:
            raise ValueError(
                "Currently enabling vae_sp requires enabling vae_tiling, please set --vae-tiling to True."
            )

        if len(self.text_encoder_configs) != len(self.text_encoder_precisions):
            raise ValueError(
                f"Length of text encoder configs ({len(self.text_encoder_configs)}) must be equal to length of text encoder precisions ({len(self.text_encoder_precisions)})"
            )

        if len(self.text_encoder_configs) != len(self.preprocess_text_funcs):
            raise ValueError(
                f"Length of text encoder configs ({len(self.text_encoder_configs)}) must be equal to length of text preprocessing functions ({len(self.preprocess_text_funcs)})"
            )

        if len(self.preprocess_text_funcs) != len(self.postprocess_text_funcs):
            raise ValueError(
                f"Length of text postprocess functions ({len(self.postprocess_text_funcs)}) must be equal to length of text preprocessing functions ({len(self.preprocess_text_funcs)})"
            )
