# SPDX-License-Identifier: Apache-2.0
"""Independent reference loading and serial media decoding for H3 inference."""

from __future__ import annotations

import gc
import hashlib
from io import BytesIO
import math
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from fastvideo.distributed import get_local_torch_device
from fastvideo.logger import init_logger
from fastvideo.models.loader.component_loader import PipelineComponentLoader
from fastvideo.pipelines.basic.minimax_h3.ar_conditioning import encode_ar_image_caption
from fastvideo.pipelines.basic.minimax_h3.ar_manifest import load_minimax_h3_ref2va_ar_captions
from fastvideo.pipelines.basic.minimax_h3.ar_sampling import MiniMaxH3ARConditioning
from fastvideo.pipelines.basic.minimax_h3.packing import (
    MINIMAX_H3_AUDIO_LATENTS_PER_SECOND,
    MINIMAX_H3_FPS,
    MINIMAX_H3_FRAMES_PER_CHUNK,
    MINIMAX_H3_KEYFRAME_ENCODE_SEED,
    MINIMAX_H3_LATENTS_PER_CHUNK,
)
from fastvideo.pipelines.basic.minimax_h3.stages.minimax_h3_conditioning import (
    MiniMaxH3ConditioningStage,
)
from fastvideo.inference.loader import make_inference_args
from fastvideo.inference.reference import (
    _prepare_image,
    encode_audio,
    encode_image,
)
from fastvideo.utils import verify_model_config_and_directory

if TYPE_CHECKING:
    from fastvideo.fastvideo_args import FastVideoArgs
    from fastvideo.inference.loader import InferenceConfig

logger = init_logger(__name__)
_CONDITIONING_VERSION = "ref2va"


PROMPT_FILENAME = "ref_text.json"


def _validate_references(conditioning: MiniMaxH3ARConditioning) -> None:
    """Validate reference embeddings before sampling."""
    conditioning.validate()
    for name in ("ref_text_embedding", "ref_image_embedding", "ref_image_visual_anchor", "ref_audio_anchor"):
        value = getattr(conditioning, name)
        if value.dtype != torch.float32 or not bool(torch.isfinite(value).all()):
            raise ValueError(f"H3 {name} must contain finite float32 values")
    if not bool((conditioning.ref_text_token_tags == 1).all()):
        raise ValueError("H3 RT token tags must contain only text=1")
    tags = conditioning.ref_image_token_tags
    if not bool(((tags == 0) | (tags == 1)).all()) or not bool((tags == 0).any()):
        raise ValueError("H3 RI token tags must contain vision=0 and optionally text=1")
    if conditioning.ref_image_num_latent_frames != 1:
        raise ValueError("H3 requires one image latent frame")


def _component_args(settings: InferenceConfig, model_path: str, *, rank_zero_only: bool) -> FastVideoArgs:
    args = make_inference_args(settings, model_path=model_path, single=rank_zero_only)
    args.text_encoder_cpu_offload = not rank_zero_only
    args.vae_cpu_offload = False
    return args


def _load_component(name: str, model_path: Path, model_index: dict[str, Any], args: FastVideoArgs) -> Any:
    metadata = model_index.get(name)
    if not isinstance(metadata, list | tuple) or len(metadata) < 2:
        raise ValueError(f"MiniMax H3 checkpoint is missing component {name!r}")
    return PipelineComponentLoader.load_module(
        module_name=name,
        component_model_path=str(model_path / name),
        transformers_or_diffusers=metadata[0],
        fastvideo_args=args,
    )


def _release_component_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class MiniMaxH3ARComponentCache:
    """Own frozen components for consecutive cases in one inference process.

    All ranks must prepare/use Qwen together because its loader creates FSDP
    groups. All ranks use the audio VAE to encode the global reference. Ordinary VAEs stay on
    CPU between uses; Qwen retains the loader's existing FSDP CPU offload.
    """

    _COMPONENTS = ("vae", "tokenizer", "processor", "text_encoder", "audio_vae")

    def __init__(self, model_path: str, settings: InferenceConfig) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        self.model_index = verify_model_config_and_directory(
            str(self.model_path), required_component_dirs=self._COMPONENTS
        )
        self._args = _component_args(settings, str(self.model_path), rank_zero_only=False)
        # These components are regular modules, with parallel encode/decode
        # disabled. Loading on CPU also avoids transient GPU memory pressure.
        self._args.vae_cpu_offload = True
        self._components: dict[str, Any] = {}
        self.load_counts: dict[str, int] = {}
        self._closed = False

    def validate_model_path(self, model_path: str | Path) -> None:
        if self._closed:
            raise RuntimeError("The H3 AR component cache has been closed")
        if Path(model_path).expanduser().resolve() != self.model_path:
            raise ValueError("An H3 AR component cache cannot be reused for another model path")

    def get(self, name: str) -> Any:
        self.validate_model_path(self.model_path)
        if name not in self._COMPONENTS:
            raise ValueError(f"Unsupported H3 AR cached component: {name!r}")
        if name not in self._components:
            component = _load_component(name, self.model_path, self.model_index, self._args)
            self._components[name] = component
            self.load_counts[name] = self.load_counts.get(name, 0) + 1
            logger.info("H3 AR component loaded: %s (load_count=%d)", name, self.load_counts[name])
        return self._components[name]

    def prepare(self, *, include_audio_vae: bool = False) -> None:
        """Load once before the case loop; call on every rank simultaneously."""
        for name in self._COMPONENTS:
            if name != "audio_vae" or include_audio_vae:
                self.get(name)
        logger.info("H3 AR components ready; load_counts=%s", self.load_counts)

    def offload(self, name: str) -> None:
        """Return an ordinary VAE to CPU without moving FSDP-wrapped Qwen."""
        if name in ("vae", "audio_vae") and name in self._components:
            self._components[name].to(torch.device("cpu"))

    def close(self) -> None:
        if not self._closed:
            self._components.clear()
            self._closed = True
            _release_component_memory()
            logger.info("H3 AR component cache closed; load_counts=%s", self.load_counts)


def _get_component(
    name: str,
    model_path: Path,
    model_index: dict[str, Any],
    args: FastVideoArgs,
    component_cache: MiniMaxH3ARComponentCache | None,
) -> Any:
    if component_cache is None:
        return _load_component(name, model_path, model_index, args)
    component_cache.validate_model_path(model_path)
    return component_cache.get(name)


@torch.no_grad()
def _encode_new_captions(
    captions: tuple[str, ...],
    model_path: str,
    settings: InferenceConfig,
    *,
    image_bytes: bytes,
    component_cache: MiniMaxH3ARComponentCache | None = None,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, torch.Tensor]]:
    """Jointly encode each caption with the same image on every rank.

    All ranks participate because Qwen CPU offload creates FSDP groups. The
    image prefix is shared; each caption sees only that prefix and
    its own tokens.
    """
    if not captions:
        raise ValueError("H3 joint Qwen encoding requires at least one caption")
    reference = _prepare_image(image_bytes)
    args = _component_args(settings, model_path, rank_zero_only=False)
    root = Path(model_path).expanduser().resolve()
    model_index = verify_model_config_and_directory(
        str(root), required_component_dirs=["tokenizer", "processor", "text_encoder"]
    )
    tokenizer = processor = conditioner = stage = None
    result: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    image_result: dict[str, torch.Tensor] = {}
    try:
        tokenizer = _get_component("tokenizer", root, model_index, args, component_cache)
        processor = _get_component("processor", root, model_index, args, component_cache)
        conditioner = _get_component("text_encoder", root, model_index, args, component_cache)
        stage = MiniMaxH3ConditioningStage(
            conditioner=conditioner, tokenizer=tokenizer, processor=processor
        )
        for caption in captions:
            embedding, tags, image_embedding, image_tags = encode_ar_image_caption(
                stage, caption, reference, args
            )
            result[caption] = (embedding, tags)
            if not image_result:
                image_result = {
                    "ref_image_embedding": image_embedding,
                    "ref_image_token_tags": image_tags,
                }
        return result, image_result
    finally:
        stage = conditioner = processor = tokenizer = None
        _release_component_memory()


def _read_inputs(
    image_path: Path,
    text_path: Path,
    world_group: Any | None,
    *,
    audio_path: Path,
    captions_override: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """All ranks use the same bytes even if the user edits files mid-validation."""
    envelope: dict[str, Any] | None = None
    if world_group is None or world_group.rank == 0:
        try:
            captions = (
                load_minimax_h3_ref2va_ar_captions(text_path)
                if captions_override is None
                else tuple(captions_override)
            )
            if not captions or any(not isinstance(text, str) or not text.strip() for text in captions):
                raise ValueError("H3 requires non-empty captions")
            image_bytes = image_path.read_bytes()
            audio_bytes = audio_path.read_bytes()
            if not audio_bytes:
                raise ValueError("AR reference audio must be non-empty")
            # Check the image before any rank enters the Qwen FSDP collectives.
            with Image.open(BytesIO(image_bytes)) as image:
                image.load()
            envelope = {
                "error": None,
                "captions": captions,
                "image_bytes": image_bytes,
                "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
                "audio_bytes": audio_bytes,
                "audio_sha256": hashlib.sha256(audio_bytes).hexdigest(),
            }
        except Exception as error:
            envelope = {"error": f"{type(error).__name__}: {error}"}
    if world_group is not None and world_group.world_size > 1:
        envelope = world_group.broadcast_object(envelope, src=0)
    if envelope is None:
        raise RuntimeError("H3 did not receive its raw input snapshot")
    if envelope["error"] is not None:
        raise ValueError(f"Cannot read H3 image/text/audio: {envelope['error']}")
    return envelope


def _consistent_cache(cache: dict[str, Any], world_group: Any | None) -> dict[str, Any]:
    """A cache miss on any rank makes every rank take the same encoding path."""
    if world_group is None or world_group.world_size == 1:
        return cache
    state = (
        cache.get("conditioning_version"),
        cache.get("model_key"),
        cache.get("image_key"),
        cache.get("image") is not None,
        cache.get("audio_key"),
        cache.get("audio") is not None,
        tuple(cache.get("text", {})),
    )
    states: list[Any] = [None] * world_group.world_size
    torch.distributed.all_gather_object(states, state, group=world_group.cpu_group)
    return cache if all(value == state for value in states) else {}


def encode_references(
    data_dir: str | Path,
    text_path: str | Path | None,
    model_path: str,
    settings: InferenceConfig,
    *,
    image_path: str | Path | None = None,
    audio_path: str | Path | None = None,
    cache: dict[str, Any] | None = None,
    world_group: Any | None = None,
    captions_override: tuple[str, ...] | None = None,
    component_cache: MiniMaxH3ARComponentCache | None = None,
) -> MiniMaxH3ARConditioning:
    """Encode editable raw references, with optional process-local reuse only.

    No on-disk conditioning cache is read or written. Frozen encoder weights
    are assumed immutable during a run. Only a successfully constructed set
    of conditions is committed to ``cache``; file or encoding failures cannot
    silently fall back to a previous image or partially updated captions.
    """
    if component_cache is not None:
        component_cache.validate_model_path(model_path)
    root = Path(data_dir).expanduser().resolve()
    requested_path = Path(text_path).expanduser() if text_path is not None else root / PROMPT_FILENAME
    reference_path = Path(image_path).expanduser() if image_path is not None else root / "ref_image.png"
    reference_audio_path = Path(audio_path).expanduser() if audio_path is not None else root / "ref_audio.wav"
    snapshot = _read_inputs(
        reference_path,
        requested_path,
        world_group,
        audio_path=reference_audio_path,
        captions_override=captions_override,
    )
    requested = snapshot["captions"]
    height, width = settings.height, settings.width
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0 or value % 32
        for value in (height, width)
    ):
        raise ValueError("H3 output height/width must be positive multiples of 32")
    # H3 uses spatial VAE stride 16 followed by 2x2 DiT patches.
    latent_height, latent_width = height // 16, width // 16
    previous = _consistent_cache(cache if cache is not None else {}, world_group)
    model_key = str(Path(model_path).expanduser().resolve())
    if previous.get("conditioning_version") != _CONDITIONING_VERSION or previous.get("model_key") != model_key:
        previous = {}
    image_key = (snapshot["image_sha256"], MINIMAX_H3_KEYFRAME_ENCODE_SEED)
    audio_key = snapshot["audio_sha256"]
    audio_reference = previous.get("audio") if previous.get("audio_key") == audio_key else None
    if previous.get("image_key") != image_key:
        # Every RT is image-conditioned, so a changed image also invalidates
        # all captions even when their strings are identical.
        previous = {}
    if audio_reference is None:
        logger.info("Encoding updated H3 reference audio")
        audio_reference = encode_audio(
            snapshot["audio_bytes"], model_path, settings, component_cache=component_cache
        )
    image_reference = previous.get("image")
    if image_reference is None:
        logger.info("Encoding updated H3 reference image")
        image_reference = encode_image(
            snapshot["image_bytes"],
            model_path,
            settings,
            seed=MINIMAX_H3_KEYFRAME_ENCODE_SEED,
            component_cache=component_cache,
        )
    cached: dict[str, tuple[torch.Tensor, torch.Tensor]] = dict(previous.get("text", {}))
    missing = tuple(dict.fromkeys(caption for caption in requested if caption not in cached))
    if missing:
        logger.info("Jointly encoding %d H3 captions with the reference image", len(missing))
        new_text, image_qwen = _encode_new_captions(
            missing, model_path, settings, image_bytes=snapshot["image_bytes"], component_cache=component_cache
        )
        cached.update(new_text)
        image_reference = {**image_reference, **image_qwen}
    selected_text = [cached[caption][0] for caption in requested]
    selected_tags = [cached[caption][1] for caption in requested]
    requested_offsets = [0]
    for segment in selected_text:
        requested_offsets.append(requested_offsets[-1] + int(segment.shape[0]))
    conditioning = MiniMaxH3ARConditioning(
        ref_text_embedding=torch.cat(selected_text).contiguous(),
        ref_text_offsets=torch.tensor(requested_offsets, dtype=torch.long),
        ref_text_token_tags=torch.cat(selected_tags).contiguous(),
        **image_reference,
        **audio_reference,
        latent_height=latent_height,
        latent_width=latent_width,
        captions=requested,
    )
    _validate_references(conditioning)
    if cache is not None:
        cache.clear()
        cache.update(
            {
                "conditioning_version": _CONDITIONING_VERSION,
                "model_key": model_key,
                "image_key": image_key,
                "image": image_reference,
                "audio_key": audio_key,
                "audio": audio_reference,
                # Bound memory by the current requested texts, not all past edits.
                "text": {caption: cached[caption] for caption in dict.fromkeys(requested)},
                "image_sha256": snapshot["image_sha256"],
                "audio_sha256": snapshot["audio_sha256"],
            }
        )
    return conditioning


@torch.no_grad()
def _decode_video(
    video: torch.Tensor,
    model_path: Path,
    model_index: dict[str, Any],
    args: FastVideoArgs,
    device: torch.device,
    component_cache: MiniMaxH3ARComponentCache | None = None,
) -> list[np.ndarray]:
    vae = latents = None
    try:
        vae = _get_component("vae", model_path, model_index, args, component_cache)
        vae.to(device)
        latents = vae.denormalize_latents(video.to(device=device, dtype=torch.float32))
        output_shape = vae.decoded_pixel_shape(latents.shape)
        expected_frames = video.shape[2] // MINIMAX_H3_LATENTS_PER_CHUNK * MINIMAX_H3_FRAMES_PER_CHUNK
        if output_shape[0] != 1 or output_shape[1] != 3 or output_shape[2] != expected_frames:
            raise ValueError(
                f"H3 AR video decode must produce [1, 3, {expected_frames}, H, W], got {output_shape}"
            )
        output = torch.empty(output_shape, device="cpu", dtype=torch.float32)
        # Decode the full stream so H3 can blend overlapping chunk boundaries.
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            vae.decode_to_pixels(latents, output)
        pixels = output[0].permute(1, 2, 3, 0).clamp_(0, 1).mul_(255).round_().to(torch.uint8).numpy()
        return [np.ascontiguousarray(frame) for frame in pixels]
    finally:
        if component_cache is not None:
            component_cache.offload("vae")
        latents = vae = None
        _release_component_memory()


@torch.no_grad()
def _decode_audio(
    audio: torch.Tensor,
    model_path: Path,
    model_index: dict[str, Any],
    args: FastVideoArgs,
    device: torch.device,
    num_frames: int,
    component_cache: MiniMaxH3ARComponentCache | None = None,
) -> tuple[torch.Tensor, int]:
    vae = latents = decoded = None
    try:
        vae = _get_component("audio_vae", model_path, model_index, args, component_cache)
        vae.to(device)
        sample_rate = int(vae.sampling_rate)
        if sample_rate != 32000:
            raise ValueError(f"H3 AR audio decode requires a 32000 Hz VAE, got {sample_rate}")
        latents = vae.denormalize_latents(audio.to(device=device, dtype=torch.float32))
        with torch.autocast(device_type=device.type, enabled=False):
            decoded = vae.decode(latents).sample
        if decoded.ndim != 3 or decoded.shape[0] != 2 or decoded.shape[1] != 1:
            raise ValueError(f"H3 AR stereo audio must decode as [2, 1, samples], got {tuple(decoded.shape)}")
        waveform = decoded[:, 0].detach().float().transpose(0, 1).contiguous().cpu()
        expected_samples = math.ceil(num_frames * sample_rate / MINIMAX_H3_FPS)
        if waveform.shape[0] < expected_samples:
            waveform = F.pad(waveform, (0, 0, 0, expected_samples - waveform.shape[0]))
        return waveform[:expected_samples].contiguous(), sample_rate
    finally:
        if component_cache is not None:
            component_cache.offload("audio_vae")
        decoded = latents = vae = None
        _release_component_memory()


def decode_latents(
    video: torch.Tensor,
    audio: torch.Tensor,
    model_path: str,
    settings: InferenceConfig,
    *,
    component_cache: MiniMaxH3ARComponentCache | None = None,
) -> tuple[list[np.ndarray], torch.Tensor, int]:
    """Decode serially on the caller's local device; call only on global rank zero."""
    if video.device.type != "cpu" or audio.device.type != "cpu":
        raise ValueError("H3 decoding expects CPU video and audio latents")
    if (
        video.ndim != 5
        or tuple(video.shape[:2]) != (1, 24)
        or video.shape[2] <= 0
        or video.shape[2] % MINIMAX_H3_LATENTS_PER_CHUNK
    ):
        raise ValueError("H3 video must have shape [1, 24, 5 * chunks, H, W]")
    num_frames = video.shape[2] // MINIMAX_H3_LATENTS_PER_CHUNK * MINIMAX_H3_FRAMES_PER_CHUNK
    audio_tokens = round(num_frames / MINIMAX_H3_FPS * MINIMAX_H3_AUDIO_LATENTS_PER_SECOND)
    if audio.ndim != 3 or tuple(audio.shape) != (2, 32, audio_tokens):
        raise ValueError(f"H3 audio must retain the cumulative chunk boundaries: [2, 32, {audio_tokens}]")
    root = Path(model_path).expanduser().resolve()
    args = _component_args(settings, str(root), rank_zero_only=True)
    model_index = verify_model_config_and_directory(str(root), required_component_dirs=["vae", "audio_vae"])
    device = get_local_torch_device()
    frames = _decode_video(video, root, model_index, args, device, component_cache)
    waveform, sample_rate = _decode_audio(audio, root, model_index, args, device, num_frames, component_cache)
    return frames, waveform, sample_rate


__all__ = ["MiniMaxH3ARComponentCache", "encode_references", "decode_latents"]
