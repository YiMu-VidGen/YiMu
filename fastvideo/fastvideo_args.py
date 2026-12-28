# SPDX-License-Identifier: Apache-2.0
"""Options shared by the local H3 components."""
from dataclasses import dataclass
from fastvideo.configs.pipelines.minimax_h3 import MiniMaxH3PipelineConfig


@dataclass
class FastVideoArgs:
    pipeline_config: MiniMaxH3PipelineConfig
    world_size: int
    text_encoder_cpu_offload: bool = False
    vae_cpu_offload: bool = False
    _pre_fsdp_model_transform: object = None
