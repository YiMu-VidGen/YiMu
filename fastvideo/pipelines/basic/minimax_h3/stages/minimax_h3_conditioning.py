# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import torch
from torch.distributed.tensor import DTensor

from fastvideo.distributed import get_local_torch_device
from fastvideo.models.encoders.minimax_h3_qwen3_vl import MiniMaxH3Qwen3VLConditioner
from fastvideo.profiler import nvtx_range
from fastvideo.pipelines.basic.minimax_h3.packing import (
    MINIMAX_H3_IMAGE_PAD_TOKEN,
    MINIMAX_H3_TEXT_TAG,
    MINIMAX_H3_VIDEO_TAG,
    MINIMAX_H3_VISION_END_TOKEN,
    MINIMAX_H3_VISION_START_TOKEN,
)


def _token_ids(tokenized: Any) -> list[int]:
    input_ids = tokenized["input_ids"] if isinstance(tokenized, dict) else tokenized.input_ids
    if isinstance(input_ids, torch.Tensor):
        input_ids = input_ids.tolist()
    if input_ids and isinstance(input_ids[0], list):
        if len(input_ids) != 1:
            raise ValueError("MiniMax H3 tokenization must produce exactly one sequence.")
        input_ids = input_ids[0]
    return [int(token_id) for token_id in input_ids]


def build_ref2va_presentation(tokenizer, prompt, count):
    """Tokenize ordered reference labels, vision blocks, then the prompt."""

    def text(value: str) -> tuple[list[int], list[int]]:
        ids = _token_ids(tokenizer(value, add_special_tokens=False))
        return ids, [MINIMAX_H3_TEXT_TAG] * len(ids)

    def vision(pad_token: str, count: int) -> tuple[list[int], list[int]]:
        ids = (
            [int(tokenizer.convert_tokens_to_ids(MINIMAX_H3_VISION_START_TOKEN))]
            + [int(tokenizer.convert_tokens_to_ids(pad_token))] * count
            + [int(tokenizer.convert_tokens_to_ids(MINIMAX_H3_VISION_END_TOKEN))]
        )
        return ids, [MINIMAX_H3_VIDEO_TAG] * len(ids)

    token_ids: list[int] = []
    token_tags: list[int] = []

    def emit(segment: tuple[list[int], list[int]]) -> None:
        token_ids.extend(segment[0])
        token_tags.extend(segment[1])

    emit(text("<Picture 1>: "))
    emit(vision(MINIMAX_H3_IMAGE_PAD_TOKEN, count))
    emit(text(prompt))
    return token_ids, token_tags


class MiniMaxH3ConditioningStage:
    """Encode the prompt and ordered visual presentation with Qwen3-VL."""

    def __init__(
        self,
        conditioner: MiniMaxH3Qwen3VLConditioner,
        tokenizer: Any,
        processor: Any,
    ) -> None:
        super().__init__()
        self.conditioner = conditioner
        self.tokenizer = tokenizer
        self.processor = processor

    def _encode_tokens(
        self,
        token_ids: list[int],
        token_tags: list[int],
        device: torch.device,
        **vision_inputs: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids = torch.tensor(token_ids, dtype=torch.long, device=device)
        dtype = self.conditioner.dtype
        prompt_embeds = self.conditioner(
            input_ids,
            **{
                name: None
                if value is None
                else value.to(
                    device=device,
                    dtype=dtype if name in {"pixel_values", "pixel_values_videos"} else None,
                )
                for name, value in vision_inputs.items()
            },
        )
        if prompt_embeds.ndim != 2 or prompt_embeds.shape[0] != len(token_ids):
            raise ValueError(
                f"MiniMax-H3 slim text encoder returned unexpected shape={tuple(prompt_embeds.shape)}"
            )
        return (
            prompt_embeds.unsqueeze(0).to(device=device, dtype=dtype),
            torch.tensor(token_tags, dtype=torch.long),
        )

    @torch.no_grad()
    def forward(self, caption, reference, fastvideo_args):
        device = get_local_torch_device()
        first_param = next(self.conditioner.parameters(), None)
        moved_for_forward = (
            fastvideo_args.text_encoder_cpu_offload
            and first_param is not None
            and not isinstance(first_param, DTensor)
        )
        if moved_for_forward:
            self.conditioner.to(device)
        try:
            with nvtx_range("minimax_h3.text_encoding"):
                processor = self.processor.image_processor
                vision = processor(images=[reference.image], return_tensors="pt")
                grid = vision["image_grid_thw"]
                count = int(grid[0].prod().item()) // int(processor.merge_size) ** 2
                ids, tags = build_ref2va_presentation(self.tokenizer, caption, count)
                return self._encode_tokens(
                    ids, tags, device, pixel_values=vision["pixel_values"], image_grid_thw=grid
                )
        finally:
            if moved_for_forward:
                self.conditioner.to("cpu")
