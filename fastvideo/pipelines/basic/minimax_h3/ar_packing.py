# SPDX-License-Identifier: Apache-2.0
"""Pack references, cached history positions and one current chunk."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from fastvideo.pipelines.basic.minimax_h3.packing import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_AUDIO_TAG,
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    MINIMAX_H3_TEXT_TAG,
    MINIMAX_H3_VIDEO_TAG,
    MiniMaxH3PackedLayout,
    spatial_position_grid,
    temporal_position_grid,
)

MINIMAX_H3_AR_RT_ROLE = 0
MINIMAX_H3_AR_RI_ROLE = 1
MINIMAX_H3_AR_CLEAN_ROLE = 2
MINIMAX_H3_AR_NOISY_ROLE = 3
MINIMAX_H3_AR_RA_ROLE = 4
MINIMAX_H3_AR_GLOBAL_CHUNK = -1


@dataclass(frozen=True)
class MiniMaxH3ARPackedLayout(MiniMaxH3PackedLayout):
    """Token positions and modality slices for the current window."""

    row_roles: torch.Tensor
    row_chunk_ids: torch.Tensor
    text_segment_offsets: torch.Tensor
    audio_chunk_offsets: torch.Tensor
    context_length: int
    target_length: int
    chunk_size: int
    num_selected_chunks: int
    video_rows_per_chunk: int
    ref_audio_num_latents: int


def cumulative_audio_offsets(
    num_chunks: int,
    *,
    frames_per_chunk: int = 17,
    fps: float = 24.0,
    audio_latents_per_second: float = 40.0,
) -> torch.Tensor:
    """Return drift-free timestamp boundaries for audio latent chunks."""
    if num_chunks <= 0:
        raise ValueError(f"num_chunks must be positive, got {num_chunks}")
    if frames_per_chunk <= 0 or fps <= 0 or audio_latents_per_second <= 0:
        raise ValueError("frames_per_chunk, fps, and audio_latents_per_second must be positive")
    boundaries = [
        round(index * frames_per_chunk / fps * audio_latents_per_second) for index in range(num_chunks + 1)
    ]
    if any(right <= left for left, right in zip(boundaries, boundaries[1:], strict=False)):
        raise ValueError(f"Audio chunk boundaries must increase strictly, got {boundaries}")
    return torch.tensor(boundaries, dtype=torch.long)


def _validate_offsets(offsets: torch.Tensor, total_length: int, *, name: str) -> torch.Tensor:
    offsets = torch.as_tensor(offsets, dtype=torch.long, device="cpu").contiguous()
    if offsets.ndim != 1 or offsets.numel() < 2:
        raise ValueError(f"{name} must be a one-dimensional boundary tensor")
    if int(offsets[0]) != 0 or int(offsets[-1]) != total_length:
        raise ValueError(f"{name} must span [0, {total_length}], got {offsets.tolist()}")
    if not bool((offsets[1:] > offsets[:-1]).all()):
        raise ValueError(f"{name} must be strictly increasing")
    return offsets


def pack_audio_chunks(latents: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Pack ``[2, 32, T]`` audio chunk-by-chunk, preserving channel identity.

    Flattening the whole stream first would produce ``left(all T), right(all
    T)``.  AR layout instead requires ``chunk0(left, right), chunk1(left,
    right), ...``.
    """
    if latents.ndim != 3 or tuple(latents.shape[:2]) != (MINIMAX_H3_AUDIO_CHANNELS, 32):
        raise ValueError(f"latents must have shape [2, 32, T], got {tuple(latents.shape)}")
    offsets = _validate_offsets(offsets, int(latents.shape[-1]), name="audio offsets")
    rows = []
    for start, end in zip(offsets[:-1].tolist(), offsets[1:].tolist(), strict=True):
        rows.append(latents[:, :, start:end].permute(0, 2, 1).reshape(-1, latents.shape[1]))
    return torch.cat(rows, dim=0).contiguous()


def unpack_audio_chunks(rows: torch.Tensor, chunk_lengths: torch.Tensor | list[int]) -> torch.Tensor:
    """Invert :func:`pack_audio_chunks` into ``[2, width, sum(T_i)]``."""
    if rows.ndim != 2:
        raise ValueError(f"rows must be two-dimensional, got {tuple(rows.shape)}")
    lengths = torch.as_tensor(chunk_lengths, dtype=torch.long, device="cpu")
    if lengths.ndim != 1 or lengths.numel() == 0 or not bool((lengths > 0).all()):
        raise ValueError("chunk_lengths must contain positive lengths")
    expected_rows = MINIMAX_H3_AUDIO_CHANNELS * int(lengths.sum())
    if rows.shape[0] != expected_rows:
        raise ValueError(f"rows has {rows.shape[0]} rows, expected {expected_rows}")
    chunks = []
    cursor = 0
    for length in lengths.tolist():
        count = MINIMAX_H3_AUDIO_CHANNELS * length
        chunk = rows[cursor : cursor + count].reshape(MINIMAX_H3_AUDIO_CHANNELS, length, rows.shape[1])
        chunks.append(chunk.permute(0, 2, 1))
        cursor += count
    return torch.cat(chunks, dim=-1).contiguous()


def _spatial_grid(height: int, width: int, patch_h: int, patch_w: int) -> tuple[torch.Tensor, torch.Tensor]:
    if height <= 0 or width <= 0 or height % patch_h or width % patch_w:
        raise ValueError(f"Latent canvas {(height, width)} is not divisible by patch {(patch_h, patch_w)}")
    sqrt_area = np.sqrt(height * width)
    height_grid = spatial_position_grid(height, patch_h, sqrt_area)
    width_grid = spatial_position_grid(width, patch_w, sqrt_area)
    grids = torch.meshgrid(height_grid, width_grid, indexing="ij")
    return torch.stack([grid.reshape(-1) for grid in grids], dim=-1), width_grid


def _fill_audio_positions(
    position_ids: torch.Tensor,
    rows: slice,
    latent_start: int,
    latent_end: int,
    rotary_origin: float,
    width_grid: torch.Tensor,
) -> None:
    length = latent_end - latent_start
    time = rotary_origin + torch.arange(latent_start, latent_end, dtype=torch.float64)
    position_ids[rows, 0] = time.repeat(MINIMAX_H3_AUDIO_CHANNELS)
    position_ids[rows, 2] = torch.cat(
        [
            torch.full((length,), float(width_grid[0]), dtype=torch.float64),
            torch.full((length,), float(width_grid[-1]), dtype=torch.float64),
        ]
    )


def build_ar_inference_packed_sequence(
    *,
    ref_text_token_tags: torch.Tensor,
    ref_text_offsets: torch.Tensor,
    ref_image_token_tags: torch.Tensor,
    ref_image_num_latent_frames: int,
    ref_image_latent_height: int,
    ref_image_latent_width: int,
    ref_audio_num_latents: int,
    num_selected_chunks: int,
    context_length: int,
    target_length: int,
    chunk_size: int,
    latent_height: int,
    latent_width: int,
    audio_offsets: torch.Tensor,
    patch_size: tuple[int, int, int],
) -> MiniMaxH3ARPackedLayout:
    if patch_size != (1, 2, 2):
        raise ValueError(f"MiniMax H3 AR requires patch_size=(1, 2, 2), got {patch_size}")
    if target_length != 1:
        raise ValueError(f"MiniMax H3 AR currently requires target_length=1, got {target_length}")
    if num_selected_chunks != context_length + target_length or context_length < 0:
        raise ValueError("num_selected_chunks must equal context_length + target_length")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if (
        isinstance(ref_audio_num_latents, bool)
        or not isinstance(ref_audio_num_latents, int)
        or ref_audio_num_latents <= 0
    ):
        raise ValueError("ref_audio_num_latents must be a positive integer")

    ref_text_token_tags = torch.as_tensor(ref_text_token_tags, dtype=torch.long, device="cpu").contiguous()
    ref_image_token_tags = torch.as_tensor(ref_image_token_tags, dtype=torch.long, device="cpu").contiguous()
    if ref_text_token_tags.ndim != 1 or ref_image_token_tags.ndim != 1:
        raise ValueError("Reference token tags must be one-dimensional")

    def valid_tags(tags: torch.Tensor) -> bool:
        return bool(((tags == MINIMAX_H3_TEXT_TAG) | (tags == MINIMAX_H3_VIDEO_TAG)).all())

    if not valid_tags(ref_text_token_tags) or not valid_tags(ref_image_token_tags):
        raise ValueError("Reference token tags may contain only H3 text=1 and vision=0")
    ref_text_offsets = _validate_offsets(
        ref_text_offsets,
        int(ref_text_token_tags.numel()),
        name="ref_text_offsets",
    )
    if ref_text_offsets.numel() != num_selected_chunks + 1:
        raise ValueError("ref_text_offsets must contain one segment per selected chunk")
    audio_offsets = _validate_offsets(audio_offsets, int(audio_offsets[-1]), name="audio_offsets")
    if audio_offsets.numel() != num_selected_chunks + 1:
        raise ValueError("Audio offsets must contain one segment per selected chunk")

    patch_t, patch_h, patch_w = patch_size
    if chunk_size % patch_t:
        raise ValueError("chunk_size must be divisible by temporal patch size")
    target_grid, target_width_grid = _spatial_grid(latent_height, latent_width, patch_h, patch_w)
    image_grid, _ = _spatial_grid(
        ref_image_latent_height,
        ref_image_latent_width,
        patch_h,
        patch_w,
    )
    if ref_image_num_latent_frames <= 0 or ref_image_num_latent_frames % patch_t:
        raise ValueError("ref_image_num_latent_frames must be positive and patch-divisible")
    video_rows_per_chunk = (chunk_size // patch_t) * int(target_grid.shape[0])
    num_ref_image_visual_rows = (ref_image_num_latent_frames // patch_t) * int(image_grid.shape[0])

    ref_text_lengths = (ref_text_offsets[1:] - ref_text_offsets[:-1]).tolist()
    audio_lengths = (audio_offsets[1:] - audio_offsets[:-1]).tolist()
    rt_rows = sum(ref_text_lengths)
    ri_text_rows = int(ref_image_token_tags.numel())
    a_rows = MINIMAX_H3_AUDIO_CHANNELS * sum(audio_lengths)
    ra_rows = MINIMAX_H3_AUDIO_CHANNELS * ref_audio_num_latents
    v_rows = num_selected_chunks * video_rows_per_chunk
    sequence_length = rt_rows + ri_text_rows + num_ref_image_visual_rows + ra_rows + a_rows + v_rows

    position_ids = torch.zeros(sequence_length, 3, dtype=torch.float64)
    token_tags = torch.empty(sequence_length, dtype=torch.long)
    row_roles = torch.empty(sequence_length, dtype=torch.long)
    row_chunk_ids = torch.full((sequence_length,), MINIMAX_H3_AR_GLOBAL_CHUNK, dtype=torch.long)
    text_indices: list[torch.Tensor] = []
    audio_indices: list[torch.Tensor] = []
    video_indices: list[torch.Tensor] = []
    cursor = 0

    # RT_0 ... RT_n
    tag_cursor = 0
    for chunk_id, length in enumerate(ref_text_lengths):
        rows = torch.arange(cursor, cursor + length)
        text_indices.append(rows)
        position_ids[rows, 0] = torch.arange(length, dtype=torch.float64)
        token_tags[rows] = ref_text_token_tags[tag_cursor : tag_cursor + length]
        row_roles[rows] = MINIMAX_H3_AR_RT_ROLE
        row_chunk_ids[rows] = chunk_id
        cursor += length
        tag_cursor += length

    rotary_origin = float(ri_text_rows)

    # Global RI: Qwen image presentation followed by the fixed VAE visual anchor.
    ri_text_indices = torch.arange(cursor, cursor + ri_text_rows)
    text_indices.append(ri_text_indices)
    position_ids[ri_text_indices, 0] = torch.arange(ri_text_rows, dtype=torch.float64)
    token_tags[ri_text_indices] = ref_image_token_tags
    row_roles[ri_text_indices] = MINIMAX_H3_AR_RI_ROLE
    cursor += ri_text_rows
    ri_video_indices = torch.arange(cursor, cursor + num_ref_image_visual_rows)
    video_indices.append(ri_video_indices)
    token_tags[ri_video_indices] = MINIMAX_H3_VIDEO_TAG
    row_roles[ri_video_indices] = MINIMAX_H3_AR_RI_ROLE
    image_time = temporal_position_grid(ref_image_num_latent_frames, rotary_origin)
    position_ids[ri_video_indices, 0] = image_time.repeat_interleave(image_grid.shape[0])
    position_ids[ri_video_indices, 1:] = image_grid.repeat(ref_image_num_latent_frames // patch_t, 1)
    cursor += num_ref_image_visual_rows

    # Native ordered references place RA after RI. The reference image occupies
    # one time coordinate, then RA advances the shared target A/V origin.
    rotary_origin += 1.0
    ra_slice = slice(cursor, cursor + ra_rows)
    ra_indices = torch.arange(ra_slice.start, ra_slice.stop)
    audio_indices.append(ra_indices)
    token_tags[ra_indices] = MINIMAX_H3_AUDIO_TAG
    row_roles[ra_indices] = MINIMAX_H3_AR_RA_ROLE
    _fill_audio_positions(position_ids, ra_slice, 0, ref_audio_num_latents, rotary_origin, target_width_grid)
    cursor += ra_rows
    rotary_origin += float(ref_audio_num_latents)

    video_time = temporal_position_grid(num_selected_chunks * chunk_size, rotary_origin)
    audio_boundaries = list(zip(audio_offsets[:-1].tolist(), audio_offsets[1:].tolist(), strict=True))
    for chunk_id, (latent_start, latent_end) in enumerate(audio_boundaries):
        role = MINIMAX_H3_AR_CLEAN_ROLE if chunk_id < context_length else MINIMAX_H3_AR_NOISY_ROLE
        count = MINIMAX_H3_AUDIO_CHANNELS * (latent_end - latent_start)
        rows_slice = slice(cursor, cursor + count)
        rows = torch.arange(rows_slice.start, rows_slice.stop)
        audio_indices.append(rows)
        token_tags[rows] = MINIMAX_H3_AUDIO_TAG
        row_roles[rows] = role
        row_chunk_ids[rows] = chunk_id
        _fill_audio_positions(
            position_ids, rows_slice, latent_start, latent_end, rotary_origin, target_width_grid
        )
        cursor += count

        rows = torch.arange(cursor, cursor + video_rows_per_chunk)
        video_indices.append(rows)
        token_tags[rows] = MINIMAX_H3_VIDEO_TAG
        row_roles[rows] = role
        row_chunk_ids[rows] = chunk_id
        chunk_time = video_time[chunk_id * chunk_size : (chunk_id + 1) * chunk_size]
        position_ids[rows, 0] = chunk_time.repeat_interleave(target_grid.shape[0])
        position_ids[rows, 1:] = target_grid.repeat(chunk_size // patch_t, 1)
        cursor += video_rows_per_chunk
    if cursor != sequence_length:
        raise RuntimeError(f"AR packing wrote {cursor} rows, expected {sequence_length}")

    packed_text_indices = torch.cat(text_indices)
    packed_audio_indices = torch.cat(audio_indices)
    packed_video_indices = torch.cat(video_indices)
    # Segment offsets remain physical embedding boundaries, not RoPE positions.
    text_segment_offsets = torch.cat((ref_text_offsets, ref_text_offsets[-1:] + ri_text_rows))
    return MiniMaxH3ARPackedLayout(
        sequence_length=sequence_length,
        position_ids=position_ids,
        token_tags=token_tags,
        video_indices=packed_video_indices,
        audio_indices=packed_audio_indices,
        text_indices=packed_text_indices,
        num_condition_video_rows=num_ref_image_visual_rows + context_length * video_rows_per_chunk,
        num_condition_audio_rows=ra_rows + MINIMAX_H3_AUDIO_CHANNELS * int(audio_offsets[-2]),
        num_video_latent_frames=chunk_size * num_selected_chunks,
        latent_height=latent_height,
        latent_width=latent_width,
        num_audio_latents=sum(audio_lengths),
        row_roles=row_roles,
        row_chunk_ids=row_chunk_ids,
        text_segment_offsets=text_segment_offsets,
        audio_chunk_offsets=audio_offsets,
        context_length=context_length,
        target_length=target_length,
        chunk_size=chunk_size,
        num_selected_chunks=num_selected_chunks,
        video_rows_per_chunk=video_rows_per_chunk,
        ref_audio_num_latents=ref_audio_num_latents,
    )


def build_ar_row_timesteps(
    layout: MiniMaxH3ARPackedLayout,
    *,
    target_video_timestep: float,
    target_audio_timestep: float,
    fix_t: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign reference and noisy A/V times for the selected runtime policy.

    Fixed references use Qwen time 1.0 and VAE anchor time 0.999. Otherwise
    Qwen rows follow video time and the anchor uses max(video time, 0.999).
    Clean A/V history always uses 1.0, independently of the reference policy.
    """
    if not isinstance(fix_t, bool):
        raise ValueError(f"fix_t must be a boolean, got {fix_t!r}")
    row_timesteps = torch.ones(layout.sequence_length, dtype=torch.float32)
    roles = layout.row_roles
    noisy_rows = roles == MINIMAX_H3_AR_NOISY_ROLE
    target_video_rows = noisy_rows & (layout.token_tags == MINIMAX_H3_VIDEO_TAG)
    target_audio_rows = noisy_rows & (layout.token_tags == MINIMAX_H3_AUDIO_TAG)
    image_rows = roles == MINIMAX_H3_AR_RI_ROLE
    text_stream_rows = torch.zeros_like(image_rows)
    text_stream_rows[layout.text_indices] = True
    image_visual_rows = image_rows & ~text_stream_rows
    row_timesteps[target_video_rows] = float(target_video_timestep)
    row_timesteps[target_audio_rows] = float(target_audio_timestep)
    if not fix_t:
        row_timesteps[layout.text_indices] = float(target_video_timestep)
    anchor_timestep = (
        MINIMAX_H3_KEYFRAME_NOISE_AUG
        if fix_t
        else max(float(target_video_timestep), MINIMAX_H3_KEYFRAME_NOISE_AUG)
    )
    row_timesteps[image_visual_rows] = anchor_timestep
    return torch.unique(row_timesteps, sorted=True, return_inverse=True)
