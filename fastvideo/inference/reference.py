# SPDX-License-Identifier: Apache-2.0
"""Encode raw image/audio VAE anchors for H3 inference."""

from __future__ import annotations

import gc
from io import BytesIO
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
from PIL import Image
import torch

from fastvideo.distributed import get_local_torch_device
from fastvideo.models.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
from fastvideo.pipelines.basic.minimax_h3.packing import (
    MINIMAX_H3_FPS,
    MINIMAX_H3_MAX_DURATION,
    MINIMAX_H3_KEYFRAME_ENCODE_SEED,
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    keyframe_condition_noise,
    patchify_video_latents,
)
from fastvideo.pipelines.basic.minimax_h3.reference import (
    MiniMaxH3PreparedReference,
    MiniMaxH3Reference,
    prepare_reference,
)
from fastvideo.utils import verify_model_config_and_directory

if TYPE_CHECKING:
    from fastvideo.fastvideo_args import FastVideoArgs
    from fastvideo.inference.conditioning import MiniMaxH3ARComponentCache
    from fastvideo.inference.loader import InferenceConfig


def _prepare_image(image_bytes: bytes) -> MiniMaxH3PreparedReference:
    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ValueError("H3 reference image must be a non-empty bytes snapshot")
    with Image.open(BytesIO(image_bytes)) as source:
        image = source.copy()
    # Native image preparation handles EXIF/RGB and the 2048-short-edge canvas.
    # Its image branch does not use num_frames or target_sample_rate.
    return prepare_reference(MiniMaxH3Reference(source=image, media_type="image"), 1, 32000)


@torch.no_grad()
def _encode_image_anchor(
    reference: MiniMaxH3PreparedReference,
    model_path: Path,
    model_index: dict[str, Any],
    args: FastVideoArgs,
    seed: int,
    component_cache: MiniMaxH3ARComponentCache | None = None,
) -> tuple[torch.Tensor, tuple[int, int, int]]:
    from fastvideo.inference.conditioning import _get_component, _release_component_memory

    vae = pixels = posterior = sampled = latents = clean_anchor = noise = None
    try:
        device = get_local_torch_device()
        vae = _get_component("vae", model_path, model_index, args, component_cache)
        vae.to(device)
        patch_size = tuple(args.pipeline_config.dit_config.arch_config.patch_size)
        if patch_size != (1, 2, 2) or int(vae.latent_channels) != 24:
            raise ValueError("H3 image anchors require H3's 24 channels and patch_size=(1, 2, 2)")
        if reference.image is None:
            raise ValueError("Prepared H3 reference is missing image pixels")
        pixels = torch.from_numpy(np.asarray(reference.image).copy()).permute(2, 0, 1)[None, :, None]
        pixels = pixels.to(device=device, dtype=torch.float32).div_(255.0)
        posterior = vae.encode_keyframe(vae.normalize_pixels(pixels)).latent_dist
        sampled = posterior.sample(generator=torch.Generator("cpu").manual_seed(seed))
        # Preserve the native Ref2VA fp16 round trip before normalization.
        latents = vae.normalize_latents(sampled.to(torch.float16).float()).detach().float().cpu()
        if latents.ndim != 5 or tuple(latents.shape[:3]) != (1, 24, 1):
            raise ValueError(f"H3 image VAE must return [1, 24, 1, H, W], got {tuple(latents.shape)}")
        geometry = (int(latents.shape[2]), int(latents.shape[3]), int(latents.shape[4]))
        if any(value <= 0 or value % 2 for value in geometry[1:]):
            raise ValueError("H3 image latent height and width must be positive and even")
        clean_anchor = patchify_video_latents(latents, patch_size).to(device=device, dtype=torch.float32)
        # Posterior and augmentation use independent identically seeded CPU RNGs,
        # matching preprocessing and keeping all ranks' image conditions aligned.
        noise = keyframe_condition_noise(
            (geometry,),
            patch_size,
            24,
            generator=torch.Generator("cpu").manual_seed(seed),
            device=device,
            dtype=torch.float32,
        )
        anchor = (
            MiniMaxH3Scheduler(shift=12.0)
            .scale_noise(
                clean_anchor,
                MINIMAX_H3_KEYFRAME_NOISE_AUG,
                noise,
            )
            .detach()
            .float()
            .cpu()
            .contiguous()
        )
        if anchor.shape[1] != 96 or not bool(torch.isfinite(anchor).all()):
            raise ValueError("H3 image anchor must contain finite [patches, 96] rows")
        return anchor, geometry
    finally:
        if component_cache is not None:
            component_cache.offload("vae")
        noise = clean_anchor = latents = sampled = posterior = pixels = vae = None
        _release_component_memory()


def encode_image(
    image_bytes: bytes,
    model_path: str,
    settings: InferenceConfig,
    *,
    seed: int = MINIMAX_H3_KEYFRAME_ENCODE_SEED,
    component_cache: MiniMaxH3ARComponentCache | None = None,
) -> dict[str, torch.Tensor | int]:
    """Encode identical raw-image bytes on every rank and return its CPU anchor.

    Video VAE encoding uses each rank's local device and the same CPU seeds.
    The VAE is released (or cached on CPU) before the caller jointly encodes
    this image with its captions through Qwen. The caller owns the bytes
    snapshot, so changing a source file cannot split ranks mid-call.
    """
    from fastvideo.inference.conditioning import _component_args

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("H3 image encoding seed must be an integer")
    reference = _prepare_image(image_bytes)
    root = Path(model_path).expanduser().resolve()
    args = _component_args(settings, str(root), rank_zero_only=False)
    model_index = verify_model_config_and_directory(str(root), required_component_dirs=["vae"])
    anchor, geometry = _encode_image_anchor(reference, root, model_index, args, seed, component_cache)
    return {
        "ref_image_visual_anchor": anchor,
        "ref_image_num_latent_frames": geometry[0],
        "ref_image_latent_height": geometry[1],
        "ref_image_latent_width": geometry[2],
    }


def _prepare_audio(audio_bytes: bytes) -> MiniMaxH3PreparedReference:
    """Decode one immutable audio snapshot with the native 15-second reference cap."""
    from fastvideo.pipelines.basic.minimax_h3.reference import _decode_audio_stream, _import_av

    if not isinstance(audio_bytes, bytes) or not audio_bytes:
        raise ValueError("H3 reference audio must be a non-empty bytes snapshot")
    av_module = _import_av()
    with av_module.open(BytesIO(audio_bytes)) as container:
        if not container.streams.audio:
            raise ValueError("AR reference audio contains no audio stream")
        waveform, sample_rate = _decode_audio_stream(av_module, container, container.streams.audio[0])
    return prepare_reference(
        MiniMaxH3Reference(source=waveform, media_type="audio", sample_rate=sample_rate),
        num_frames=round(MINIMAX_H3_MAX_DURATION * MINIMAX_H3_FPS),
        target_sample_rate=AUDIO_SAMPLE_RATE,
    )


@torch.no_grad()
def encode_audio(
    audio_bytes: bytes,
    model_path: str,
    settings: InferenceConfig,
    *,
    component_cache: MiniMaxH3ARComponentCache | None = None,
) -> dict[str, torch.Tensor | int]:
    """Encode a clean global RA on each rank without depending on output length."""

    from fastvideo.inference.conditioning import (
        _get_component,
        _release_component_memory,
        _component_args,
    )

    reference = _prepare_audio(audio_bytes)
    root = Path(model_path).expanduser().resolve()
    args = _component_args(settings, str(root), rank_zero_only=False)
    model_index = verify_model_config_and_directory(str(root), required_component_dirs=["audio_vae"])
    audio_vae = None
    try:
        device = get_local_torch_device()
        audio_vae = _get_component("audio_vae", root, model_index, args, component_cache)
        audio_vae.to(device)
        anchor = encode_ref_audio_anchor(
            [reference], root, model_index, args, audio_vae=audio_vae, device=device
        )
        return {"ref_audio_anchor": anchor, "ref_audio_num_latents": reference.num_audio_latents}
    finally:
        if component_cache is not None:
            component_cache.offload("audio_vae")
        audio_vae = None
        _release_component_memory()


__all__ = ["encode_image", "encode_audio"]

AUDIO_SAMPLE_RATE = 32000
MINIMAX_H3_REF2VA_AUDIO_ROW_WIDTH = 32


def encode_ref_audio_anchor(
    references: list[MiniMaxH3PreparedReference],
    model_path: Path,
    model_index: dict[str, Any],
    fastvideo_args: FastVideoArgs,
    *,
    audio_vae: Any | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Encode clean channel-major audio anchors in ordered-reference order."""
    if not any(reference.has_audio for reference in references):
        return torch.empty((0, MINIMAX_H3_REF2VA_AUDIO_ROW_WIDTH), dtype=torch.float32)

    owns_audio_vae = False
    if device is None:
        device = torch.device("cuda:0")
    latent_channels = int(audio_vae.latent_channels)
    if int(audio_vae.sampling_rate) != AUDIO_SAMPLE_RATE:
        raise ValueError(f"Audio VAE sampling rate must be {AUDIO_SAMPLE_RATE}, got {audio_vae.sampling_rate}")
    rows: list[torch.Tensor] = []
    with torch.no_grad():
        for reference in references:
            if not reference.has_audio:
                continue
            if reference.waveform is None:
                raise ValueError("Audio-bearing reference is missing its prepared waveform")
            posterior = audio_vae.encode(
                reference.waveform.to(device=device, dtype=torch.float32)[:, None]
            ).latent_dist
            latents = audio_vae.normalize_latents(posterior.mode().float()).cpu().transpose(1, 2)
            if latents.ndim != 3 or latents.shape[0] != 2 or latents.shape[2] != latent_channels:
                raise ValueError(f"Unexpected reference audio latent shape: {tuple(latents.shape)}")
            reference.num_audio_latents = int(latents.shape[1])
            rows.append(latents.reshape(-1, latent_channels).float().contiguous())
            del posterior, latents
    anchor = torch.cat(rows).float().contiguous()
    if latent_channels != MINIMAX_H3_REF2VA_AUDIO_ROW_WIDTH or anchor.shape[1] != latent_channels:
        raise ValueError(
            f"Ref2VA audio anchor width must be {MINIMAX_H3_REF2VA_AUDIO_ROW_WIDTH}, got {anchor.shape[1]}"
        )
    del rows, audio_vae
    if owns_audio_vae:
        gc.collect()
        torch.cuda.empty_cache()
    print(f"Ref2VA audio anchor shape: {tuple(anchor.shape)}")
    return anchor
