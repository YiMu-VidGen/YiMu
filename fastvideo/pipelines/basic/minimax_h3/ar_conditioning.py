# SPDX-License-Identifier: Apache-2.0
"""Joint image/caption Qwen conditioning for AR inference."""

from __future__ import annotations

import torch

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.pipelines.basic.minimax_h3.packing import MINIMAX_H3_TEXT_TAG, MINIMAX_H3_VIDEO_TAG
from fastvideo.pipelines.basic.minimax_h3.reference import MiniMaxH3PreparedReference
from fastvideo.pipelines.basic.minimax_h3.stages.minimax_h3_conditioning import (
    MiniMaxH3ConditioningStage,
)


@torch.no_grad()
def encode_ar_image_caption(
    stage: MiniMaxH3ConditioningStage,
    caption: str,
    ref_image: MiniMaxH3PreparedReference,
    fastvideo_args: FastVideoArgs,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return RT and RI slices from one joint ``[image prefix, caption]`` forward.

    Each caption can attend to the image without seeing other chunks' text.
    The image prefix cannot attend to the caption, so its output can be shared
    by all chunks. Split only after Qwen has jointly encoded the presentation;
    the DiT's separate RT/RI segments do not imply separate Qwen inputs.
    """
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("AR conditioning requires a non-empty reference caption")
    if ref_image.media_type != "image" or ref_image.image is None:
        raise ValueError("AR conditioning requires one prepared reference image")
    embeds, tags = stage.forward(caption, ref_image, fastvideo_args)
    embedding = embeds.squeeze(0).detach().float().cpu().contiguous()
    tags = tags.detach().to(device="cpu", dtype=torch.long).contiguous()
    if embedding.ndim != 2 or embedding.shape[0] == 0 or embedding.shape[1] != 5120:
        raise ValueError("AR joint Qwen embeddings must have non-empty shape [tokens, 5120]")
    if tags.shape != embedding.shape[:1] or not bool(
        ((tags == MINIMAX_H3_VIDEO_TAG) | (tags == MINIMAX_H3_TEXT_TAG)).all()
    ):
        raise ValueError("AR joint Qwen token tags must align and contain only vision=0 and text=1")
    if not bool(torch.isfinite(embedding).all()):
        raise ValueError("AR joint Qwen embeddings must be finite")
    vision_rows = torch.nonzero(tags == MINIMAX_H3_VIDEO_TAG, as_tuple=True)[0]
    if vision_rows.numel() == 0:
        raise ValueError("AR joint Qwen presentation contains no vision tokens")
    # In the single-image Ref2VA presentation, the final vision-tagged row
    # is vision_end; all following rows belong to the caption. Keep the
    # text-tagged '<Picture 1>: ' label in RI, not RT.
    prefix_length = int(vision_rows[-1]) + 1
    if prefix_length == embedding.shape[0]:
        raise ValueError("AR joint Qwen presentation contains no caption tokens")
    return (
        embedding[prefix_length:].clone(),
        tags[prefix_length:].clone(),
        embedding[:prefix_length].clone(),
        tags[:prefix_length].clone(),
    )


__all__ = ["encode_ar_image_caption"]
