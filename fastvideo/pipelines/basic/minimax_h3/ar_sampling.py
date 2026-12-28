# SPDX-License-Identifier: Apache-2.0
"""Autoregressive sampling with cached audio and video history."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
import time
from typing import Any

import torch

from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.models.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
from fastvideo.pipelines.basic.minimax_h3.ar_kv_cache import (
    MiniMaxH3ARAttentionContext,
    MiniMaxH3ARCache,
    minimax_h3_ar_eager_forward,
)
from fastvideo.pipelines.basic.minimax_h3.ar_packing import (
    MINIMAX_H3_AR_CLEAN_ROLE,
    MINIMAX_H3_AR_NOISY_ROLE,
    MINIMAX_H3_AR_RA_ROLE,
    MINIMAX_H3_AR_RI_ROLE,
    MINIMAX_H3_AR_RT_ROLE,
    MiniMaxH3ARPackedLayout,
    build_ar_inference_packed_sequence,
    build_ar_row_timesteps,
    cumulative_audio_offsets,
    pack_audio_chunks,
    unpack_audio_chunks,
)
from fastvideo.pipelines.basic.minimax_h3.packing import (
    MINIMAX_H3_LATENTS_PER_CHUNK,
    patchify_video_latents,
    unpatchify_video_tokens,
)

logger = init_logger(__name__)

DEFAULT_GRID_SIZE = 48
DEFAULT_STEP_INDICES = (0, 12, 24, 36)


def minimax_h3_timesteps(
    step_indices: tuple[int, ...],
    *,
    grid_size: int = DEFAULT_GRID_SIZE,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute video and audio times on the inference grid."""
    if isinstance(grid_size, bool) or not isinstance(grid_size, int) or grid_size < 1:
        raise ValueError(f"grid_size must be a positive integer, got {grid_size!r}")
    if not step_indices or any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0 or index >= grid_size
        for index in step_indices
    ):
        raise ValueError(f"Sampling step indices must lie in [0, {grid_size}), got {step_indices}")
    video_scheduler = MiniMaxH3Scheduler(shift=12.0)
    audio_scheduler = MiniMaxH3Scheduler(shift=3.0)
    video_scheduler.set_timesteps(grid_size + 1, device=device)
    audio_scheduler.set_timesteps(grid_size + 1, device=device)
    if video_scheduler.timesteps is None or audio_scheduler.timesteps is None:
        raise RuntimeError("MiniMaxH3Scheduler did not build timesteps")
    if video_scheduler.timesteps.numel() != grid_size or audio_scheduler.timesteps.numel() != grid_size:
        raise RuntimeError("Sampling grid does not contain one timestep per update")
    selected = torch.tensor(step_indices, dtype=torch.long, device=video_scheduler.timesteps.device)
    return video_scheduler.timesteps.index_select(0, selected), audio_scheduler.timesteps.index_select(
        0, selected
    )


def _clean_from_velocity(sample: torch.Tensor, velocity: torch.Tensor, timestep: float) -> torch.Tensor:
    """Invert one clean-directed H3 velocity at model time ``1 - sigma``."""
    step = sample.new_tensor(float(timestep), dtype=torch.float32)
    return sample.float() + (1.0 - step) * velocity.float()


def _renoise_to_timestep(clean: torch.Tensor, timestep: float, noise: torch.Tensor) -> torch.Tensor:
    """Apply the H3 forward process ``t * clean + (1 - t) * noise``."""
    step = clean.new_tensor(float(timestep), dtype=torch.float32)
    return step * clean.float() + (1.0 - step) * noise.float()


@dataclass(frozen=True)
class MiniMaxH3ARConditioning:
    """CPU reference-only inputs; one explicit caption defines one output chunk.

    Target video/audio latents are deliberately absent. Keeping all references
    on CPU allows arbitrarily long caption lists without growing GPU history.
    """

    ref_text_embedding: torch.Tensor
    ref_text_offsets: torch.Tensor
    ref_text_token_tags: torch.Tensor
    ref_image_embedding: torch.Tensor
    ref_image_token_tags: torch.Tensor
    ref_image_visual_anchor: torch.Tensor
    ref_audio_anchor: torch.Tensor
    ref_audio_num_latents: int
    ref_image_num_latent_frames: int
    ref_image_latent_height: int
    ref_image_latent_width: int
    latent_height: int
    latent_width: int
    captions: tuple[str, ...]

    def validate(self) -> None:
        if not self.captions or any(
            not isinstance(caption, str) or not caption.strip() for caption in self.captions
        ):
            raise ValueError("H3 requires at least one non-empty caption")
        for name in (
            "ref_text_embedding",
            "ref_text_offsets",
            "ref_text_token_tags",
            "ref_image_embedding",
            "ref_image_token_tags",
            "ref_image_visual_anchor",
            "ref_audio_anchor",
        ):
            tensor = getattr(self, name)
            if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
                raise ValueError(f"{name} must be a CPU tensor")
        for name in ("ref_text_embedding", "ref_image_embedding"):
            embedding = getattr(self, name)
            if embedding.ndim != 2 or embedding.shape[1] != 5120 or embedding.shape[0] == 0:
                raise ValueError(f"{name} must have non-empty shape [R, 5120]")
        for prefix in ("ref_text", "ref_image"):
            tags = getattr(self, f"{prefix}_token_tags")
            if (
                tags.ndim != 1
                or tags.dtype != torch.long
                or tags.numel() != getattr(self, f"{prefix}_embedding").shape[0]
            ):
                raise ValueError(f"{prefix}_token_tags must be a long tensor matching its embedding rows")
        offsets = self.ref_text_offsets
        if offsets.ndim != 1 or offsets.dtype != torch.long or offsets.numel() != len(self.captions) + 1:
            raise ValueError(
                "ref_text_offsets must contain one long boundary per caption plus the final boundary"
            )
        if int(offsets[0]) != 0 or int(offsets[-1]) != self.ref_text_embedding.shape[0]:
            raise ValueError("ref_text_offsets must span every text embedding row")
        if not bool((offsets[1:] > offsets[:-1]).all()):
            raise ValueError("ref_text_offsets must increase strictly")
        for name in (
            "ref_image_num_latent_frames",
            "ref_image_latent_height",
            "ref_image_latent_width",
            "latent_height",
            "latent_width",
            "ref_audio_num_latents",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if any(
            value % 2
            for value in (
                self.ref_image_latent_height,
                self.ref_image_latent_width,
                self.latent_height,
                self.latent_width,
            )
        ):
            raise ValueError(
                "AR image and video latent dimensions must be divisible by the spatial patch size 2"
            )
        anchor_rows = (
            self.ref_image_num_latent_frames
            * (self.ref_image_latent_height // 2)
            * (self.ref_image_latent_width // 2)
        )
        if tuple(self.ref_image_visual_anchor.shape) != (anchor_rows, 96):
            raise ValueError("ref_image_visual_anchor must have shape [image latent patches, 96]")
        if (
            tuple(self.ref_audio_anchor.shape) != (2 * self.ref_audio_num_latents, 32)
            or self.ref_audio_anchor.dtype != torch.float32
            or not bool(self.ref_audio_anchor.isfinite().all())
        ):
            raise ValueError(
                "ref_audio_anchor must be finite float32 channel-major rows [2 * ref_audio_num_latents, 32]"
            )

    def window(self, start: int, end: int) -> MiniMaxH3ARConditioning:
        """Keep only captions belonging to the current history window."""
        first, last = int(self.ref_text_offsets[start]), int(self.ref_text_offsets[end])
        return replace(
            self,
            ref_text_embedding=self.ref_text_embedding[first:last],
            ref_text_offsets=(self.ref_text_offsets[start : end + 1] - first).contiguous(),
            ref_text_token_tags=self.ref_text_token_tags[first:last],
            captions=self.captions[start:end],
        )


def _select_ar_rows(
    layout: MiniMaxH3ARPackedLayout,
    keep: torch.Tensor,
    text_segment_offsets: torch.Tensor,
) -> MiniMaxH3ARPackedLayout:
    """Select physical rows without rebuilding their original RoPE coordinates.

    Qwen image rows belong to the text stream even when their modality tag is
    video. Select by role and remap indices, never by token tag.
    """
    new_indices = keep.long().cumsum(0) - 1

    def remap(indices: torch.Tensor) -> torch.Tensor:
        return new_indices[indices[keep[indices]]].contiguous()

    return replace(
        layout,
        sequence_length=int(keep.sum()),
        position_ids=layout.position_ids[keep].contiguous(),
        token_tags=layout.token_tags[keep].contiguous(),
        row_roles=layout.row_roles[keep].contiguous(),
        row_chunk_ids=layout.row_chunk_ids[keep].contiguous(),
        video_indices=remap(layout.video_indices),
        audio_indices=remap(layout.audio_indices),
        text_indices=remap(layout.text_indices),
        text_segment_offsets=text_segment_offsets,
        num_condition_video_rows=int(keep[layout.video_indices[: layout.num_condition_video_rows]].sum()),
        num_condition_audio_rows=int(keep[layout.audio_indices[: layout.num_condition_audio_rows]].sum()),
    )


def _prefill_ar_references(
    transformer: Any,
    conditioning: MiniMaxH3ARConditioning,
    window_layout: MiniMaxH3ARPackedLayout,
    context: MiniMaxH3ARAttentionContext,
    device: torch.device,
) -> None:
    """Cache each caption once and the shared image/audio references once."""
    conditioning = conditioning.window(window_layout.context_length, window_layout.context_length + 1)
    caption_rows = int(conditioning.ref_text_offsets[-1])
    include_image = not context.cache.image_ready
    keep = (window_layout.row_roles == MINIMAX_H3_AR_RT_ROLE) & (
        window_layout.row_chunk_ids == window_layout.context_length
    )
    offsets = [0, caption_rows]
    text = conditioning.ref_text_embedding
    anchor = conditioning.ref_image_visual_anchor[:0]
    audio_anchor = conditioning.ref_audio_anchor[:0]
    if include_image:
        keep |= (window_layout.row_roles == MINIMAX_H3_AR_RI_ROLE) | (
            window_layout.row_roles == MINIMAX_H3_AR_RA_ROLE
        )
        text = torch.cat((text, conditioning.ref_image_embedding), dim=0)
        anchor = conditioning.ref_image_visual_anchor
        audio_anchor = conditioning.ref_audio_anchor
        offsets.append(int(text.shape[0]))
    layout = _select_ar_rows(window_layout, keep, torch.tensor(offsets, dtype=torch.long))
    row_times, time_indices = build_ar_row_timesteps(
        layout, target_video_timestep=1.0, target_audio_timestep=1.0, fix_t=True
    )
    row_times = row_times.to(device)
    prefill_context = replace(
        context,
        text_rows=caption_rows,
        reference_rows=layout.sequence_length,
        audio_reference_rows=int(audio_anchor.shape[0]),
        prefill_references=True,
        use_cached_references=False,
    )
    with (
        torch.autocast(device.type, dtype=torch.bfloat16),
        set_forward_context(current_timestep=row_times, attn_metadata=None),
    ):
        transformer(
            hidden_states=anchor[None].to(device=device, dtype=torch.bfloat16),
            audio_hidden_states=audio_anchor[None].to(device=device, dtype=torch.bfloat16),
            encoder_hidden_states=text[None].to(device=device, dtype=torch.bfloat16),
            timestep=row_times,
            timestep_indices=time_indices.to(device),
            token_tags=layout.token_tags.to(device),
            position_ids=layout.position_ids.to(device),
            video_indices=layout.video_indices.to(device),
            audio_indices=layout.audio_indices.to(device),
            text_indices=layout.text_indices.to(device),
            text_segment_offsets=layout.text_segment_offsets.to(device),
            ar_cache_context=prefill_context,
        )
    if (
        not context.cache.image_ready
        or not context.cache.audio_ready
        or not context.cache.text_ready_for(context.chunk_index)
    ):
        raise RuntimeError("AR reference prefill did not commit complete per-layer image, audio and caption KV")
    for cache_name in ("_rope_cache", "_text_cache"):
        if hasattr(transformer, cache_name):
            setattr(transformer, cache_name, None)


def _sample_ar_chunk(
    transformer: Any,
    conditioning: MiniMaxH3ARConditioning,
    *,
    context_length: int,
    audio_offsets: torch.Tensor,
    seed: int,
    device: torch.device,
    kv_cache: MiniMaxH3ARCache,
    chunk_index: int,
    commit_cache: bool,
    sampling_times: tuple[tuple[float, float], ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Denoise one joint chunk, optionally committing its final clean layer KV."""
    dtype = torch.bfloat16
    chunk_size = MINIMAX_H3_LATENTS_PER_CHUNK
    patch_size = tuple(transformer.patch_size)
    layout_options: dict[str, Any] = dict(
        ref_text_token_tags=conditioning.ref_text_token_tags,
        ref_text_offsets=conditioning.ref_text_offsets,
        ref_image_token_tags=conditioning.ref_image_token_tags,
        ref_image_num_latent_frames=conditioning.ref_image_num_latent_frames,
        ref_image_latent_height=conditioning.ref_image_latent_height,
        ref_image_latent_width=conditioning.ref_image_latent_width,
        ref_audio_num_latents=conditioning.ref_audio_num_latents,
        num_selected_chunks=context_length + 1,
        context_length=context_length,
        target_length=1,
        chunk_size=chunk_size,
        latent_height=conditioning.latent_height,
        latent_width=conditioning.latent_width,
        audio_offsets=audio_offsets,
        patch_size=patch_size,
    )
    layout = build_ar_inference_packed_sequence(**layout_options)
    audio_length = int(audio_offsets[-1] - audio_offsets[-2])
    target_audio_offsets = torch.tensor([0, audio_length], dtype=torch.long)
    window_layout = layout
    keep = window_layout.row_roles == MINIMAX_H3_AR_NOISY_ROLE
    layout = _select_ar_rows(window_layout, keep, torch.zeros(1, dtype=torch.long))
    cache_context = MiniMaxH3ARAttentionContext(
        cache=kv_cache,
        chunk_index=chunk_index,
        text_rows=0,
        reference_rows=0,
        audio_reference_rows=0,
        text_segment_offsets=None,
        history_position_ids=window_layout.position_ids[window_layout.row_roles == MINIMAX_H3_AR_CLEAN_ROLE].to(
            device
        ),
        use_cached_references=True,
        fix_t=True,
    )
    _prefill_ar_references(transformer, conditioning, window_layout, cache_context, device)
    condition_video_rows = torch.empty((0, 96), device=device, dtype=dtype)
    condition_audio_rows = torch.empty((0, 32), device=device, dtype=dtype)
    text_embeddings = conditioning.ref_text_embedding[:0]
    model_kwargs = {
        "encoder_hidden_states": text_embeddings[None].to(device=device, dtype=dtype),
        "token_tags": layout.token_tags.to(device),
        "position_ids": layout.position_ids.to(device),
        "video_indices": layout.video_indices.to(device),
        "audio_indices": layout.audio_indices.to(device),
        "text_indices": layout.text_indices.to(device),
        "text_segment_offsets": layout.text_segment_offsets.to(device),
    }
    generator = torch.Generator(device=device).manual_seed(seed)
    video = torch.randn(
        (1, 24, chunk_size, conditioning.latent_height, conditioning.latent_width),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    audio = torch.randn((2, 32, audio_length), generator=generator, device=device, dtype=torch.float32)

    def forward_chunk(
        video_input: torch.Tensor,
        audio_input: torch.Tensor,
        video_time: float,
        audio_time: float,
        *,
        commit: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_rows = torch.cat(
            (
                condition_video_rows,
                patchify_video_latents(video_input.to(device=device, dtype=dtype), patch_size),
            ),
            dim=0,
        )
        audio_rows = torch.cat(
            (
                condition_audio_rows,
                pack_audio_chunks(audio_input.to(device=device, dtype=dtype), target_audio_offsets),
            ),
            dim=0,
        )
        if (
            video_rows.shape[0] != layout.video_indices.numel()
            or audio_rows.shape[0] != layout.audio_indices.numel()
        ):
            raise RuntimeError("AR inference modality rows do not match the packed layout")
        row_timesteps, timestep_indices = build_ar_row_timesteps(
            layout,
            target_video_timestep=float(video_time),
            target_audio_timestep=float(audio_time),
            fix_t=True,
        )
        row_timesteps = row_timesteps.to(device)
        cache_kwargs = {"ar_cache_context": replace(cache_context, commit=commit)}
        with (
            torch.autocast(device.type, dtype=dtype),
            set_forward_context(
                current_timestep=row_timesteps,
                attn_metadata=None,
            ),
        ):
            video_velocity, audio_velocity = transformer(
                hidden_states=video_rows[None],
                audio_hidden_states=audio_rows[None],
                timestep=row_timesteps,
                timestep_indices=timestep_indices.to(device),
                **model_kwargs,
                **cache_kwargs,
            )
        return video_velocity, audio_velocity

    def modality_velocity(
        video_input: torch.Tensor,
        audio_input: torch.Tensor,
        video_time: float,
        audio_time: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_velocity, audio_velocity = forward_chunk(video_input, audio_input, video_time, audio_time)
        video_velocity = unpatchify_video_tokens(
            video_velocity[:, -layout.video_rows_per_chunk :],
            chunk_size,
            layout.latent_height,
            layout.latent_width,
            24,
            patch_size,
        ).float()
        audio_velocity = unpack_audio_chunks(audio_velocity[0, -2 * audio_length :], [audio_length]).float()
        return video_velocity, audio_velocity

    denoise_seconds = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        denoise_started = time.perf_counter()
    for index, (video_time, audio_time) in enumerate(sampling_times):
        video_velocity, audio_velocity = modality_velocity(video, audio, video_time, audio_time)
        video_clean = _clean_from_velocity(video, video_velocity, video_time)
        audio_clean = _clean_from_velocity(audio, audio_velocity, audio_time)
        if index + 1 == len(sampling_times):
            video, audio = video_clean, audio_clean
            continue
        next_video_time, next_audio_time = sampling_times[index + 1]
        video = _renoise_to_timestep(
            video_clean,
            next_video_time,
            torch.randn(video.shape, generator=generator, device=device, dtype=torch.float32),
        )
        audio = _renoise_to_timestep(
            audio_clean,
            next_audio_time,
            torch.randn(audio.shape, generator=generator, device=device, dtype=torch.float32),
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        denoise_seconds = time.perf_counter() - denoise_started
    commit_seconds = 0.0
    if commit_cache:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            commit_started = time.perf_counter()
        forward_chunk(video, audio, 1.0, 1.0, commit=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            commit_seconds = time.perf_counter() - commit_started
    if device.type == "cuda" and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
        logger.info(
            "Chunk %d denoise %.3fs commit %.3fs total %.3fs",
            chunk_index,
            denoise_seconds,
            commit_seconds,
            denoise_seconds + commit_seconds,
        )
    return video.detach().to(device="cpu", dtype=torch.float32), audio.detach().to(
        device="cpu", dtype=torch.float32
    )


@torch.no_grad()
def sample_minimax_h3_ar(
    transformer: Any,
    conditioning: MiniMaxH3ARConditioning,
    *,
    max_context_length: int,
    seed: int,
    device: torch.device | str,
    step_indices: tuple[int, ...] = DEFAULT_STEP_INDICES,
    grid_size: int = DEFAULT_GRID_SIZE,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate one audio/video chunk for each caption."""
    conditioning.validate()
    if (
        isinstance(max_context_length, bool)
        or not isinstance(max_context_length, int)
        or max_context_length < 0
    ):
        raise ValueError("max_context_length must be a nonnegative integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    num_chunks = len(conditioning.captions)
    video_steps, audio_steps = minimax_h3_timesteps(
        tuple(step_indices),
        grid_size=grid_size,
        device=device,
    )
    sampling_times = tuple(
        (float(video_time), float(audio_time))
        for video_time, audio_time in zip(video_steps.tolist(), audio_steps.tolist(), strict=True)
    )
    global_audio_offsets = cumulative_audio_offsets(num_chunks)
    video_chunks: list[torch.Tensor] = []
    audio_chunks: list[torch.Tensor] = []
    kv_cache = MiniMaxH3ARCache(max_context_length=max_context_length)
    eager_scope = ExitStack()
    try:
        if isinstance(transformer, torch.nn.Module):
            eager_scope.enter_context(minimax_h3_ar_eager_forward(transformer))
        for chunk in range(num_chunks):
            start = max(0, chunk - max_context_length)
            audio_offsets = (global_audio_offsets[start : chunk + 2] - global_audio_offsets[start]).contiguous()
            commit_cache = max_context_length > 0 and chunk + 1 < num_chunks
            video, audio = _sample_ar_chunk(
                transformer,
                conditioning.window(start, chunk + 1),
                context_length=chunk - start,
                audio_offsets=audio_offsets,
                seed=(seed + chunk) % (2**63),
                device=torch.device(device),
                kv_cache=kv_cache,
                chunk_index=chunk,
                commit_cache=commit_cache,
                sampling_times=sampling_times,
            )
            for cache_name in ("_rope_cache", "_text_cache"):
                if hasattr(transformer, cache_name):
                    setattr(transformer, cache_name, None)
            video_chunks.append(video)
            audio_chunks.append(audio)
            if progress_callback is not None:
                progress_callback(chunk + 1, num_chunks)
    finally:
        kv_cache.clear()
        for cache_name in ("_rope_cache", "_text_cache"):
            if hasattr(transformer, cache_name):
                setattr(transformer, cache_name, None)
        eager_scope.close()
    return torch.cat(video_chunks, dim=2), torch.cat(audio_chunks, dim=-1)
