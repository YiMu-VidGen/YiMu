# SPDX-License-Identifier: Apache-2.0
"""Per-generation, head-sharded KV state for streaming H3 joint AV inference.

With fixed reference timesteps, cache the shared image/audio once per generation
and the current caption once per chunk. Dynamic references are recomputed
inline at every step. Only a clean chunk commit appends AV state. A sliding
window removes old AV entries without recomputing retained hidden states.
Reference keys include RoPE; AV keys do not, allowing the caller to apply
the current window's positions to historical keys.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import FunctionType, MethodType

import torch
import torch.nn.functional as F

from fastvideo.distributed.communication_op import sequence_model_parallel_all_to_all_4D
from fastvideo.distributed.parallel_state import model_parallel_is_initialized

RotaryEmbedding = tuple[torch.Tensor, torch.Tensor]


@contextmanager
def minimax_h3_ar_eager_forward(module: torch.nn.Module) -> Iterator[None]:
    """Suspend compile wrappers during cache mutation, retaining module hooks.

    Handles both ``Module.compile`` and assigned ``torch.compile(forward)``
    wrappers, including a full ``OptimizedModule`` when the caller passes it.
    Restoring in reverse order also makes nested sampler/block scopes safe.
    """
    saved = []
    missing = object()
    try:
        for child in module.modules():
            compiled_call = getattr(child, "_compiled_call_impl", None)
            if compiled_call is not None:
                saved.append((child, "_compiled_call_impl", compiled_call))
                child._compiled_call_impl = None
            forward = child.forward
            original = getattr(forward, "_torchdynamo_orig_callable", None)
            if original is not None:
                saved.append((child, "forward", child.__dict__.get("forward", missing)))
                # Class-level decorators (e.g. LoRA's @torch.compile) expose
                # an unbound original function. Instance assignment does not
                # apply the descriptor protocol, so retain the method's self.
                # Assigned compiled forwards can already hold a bound method;
                # those must not be bound a second time.
                if isinstance(forward, MethodType) and isinstance(original, FunctionType):
                    original = MethodType(original, forward.__self__)
                child.forward = original
        yield
    finally:
        for child, name, value in reversed(saved):
            if value is missing:
                delattr(child, name)
            else:
                setattr(child, name, value)


@dataclass(frozen=True)
class MiniMaxH3ARKVChunk:
    """One clean AV chunk, in physical audio-left/audio-right/video order."""

    chunk_index: int
    key: torch.Tensor
    value: torch.Tensor


@dataclass(frozen=True)
class MiniMaxH3ARReferenceKV:
    """One isolated reference group, including its fixed rotary positions."""

    key: torch.Tensor
    value: torch.Tensor


class MiniMaxH3ARCache:
    """One generation's bounded KV history; never part of a model state dict."""

    def __init__(self, max_context_length: int) -> None:
        if (isinstance(max_context_length, bool) or not isinstance(max_context_length, int) or max_context_length < 0):
            raise ValueError("max_context_length must be a nonnegative integer")
        self.max_context_length = max_context_length
        self._layers: dict[int, tuple[MiniMaxH3ARKVChunk, ...]] = {}
        self._image_layers: dict[int, MiniMaxH3ARReferenceKV] = {}
        self._audio_layers: dict[int, MiniMaxH3ARReferenceKV] = {}
        self._text_layers: dict[int, MiniMaxH3ARReferenceKV] = {}
        self._image_rows = 0
        self._audio_rows = 0
        self._text_rows = 0
        self._text_chunk_index: int | None = None
        self._reference_hidden_dtype: torch.dtype | None = None
        self._chunk_rows: tuple[tuple[int, int], ...] = ()
        self._num_layers: int | None = None

    @property
    def chunk_indices(self) -> tuple[int, ...]:
        return tuple(index for index, _ in self._chunk_rows)

    @property
    def history_rows(self) -> int:
        return sum(rows for _, rows in self._chunk_rows)

    def layer_entries(self, layer_index: int) -> tuple[MiniMaxH3ARKVChunk, ...]:
        return self._layers.get(layer_index, ())

    @property
    def image_ready(self) -> bool:
        return bool(self._image_layers)

    @property
    def image_rows(self) -> int:
        return self._image_rows

    @property
    def audio_ready(self) -> bool:
        return bool(self._audio_layers)

    @property
    def audio_rows(self) -> int:
        return self._audio_rows

    @property
    def text_rows(self) -> int:
        return self._text_rows

    @property
    def text_chunk_index(self) -> int | None:
        return self._text_chunk_index

    @property
    def reference_hidden_dtype(self) -> torch.dtype | None:
        return self._reference_hidden_dtype

    def text_ready_for(self, chunk_index: int) -> bool:
        return bool(self._text_layers) and self._text_chunk_index == chunk_index

    def image_entry(self, layer_index: int) -> MiniMaxH3ARReferenceKV | None:
        return self._image_layers.get(layer_index)

    def audio_entry(self, layer_index: int) -> MiniMaxH3ARReferenceKV | None:
        return self._audio_layers.get(layer_index)

    def text_entry(self, layer_index: int) -> MiniMaxH3ARReferenceKV | None:
        return self._text_layers.get(layer_index)

    def clear(self) -> None:
        self._layers.clear()
        self._image_layers.clear()
        self._audio_layers.clear()
        self._text_layers.clear()
        self._image_rows = 0
        self._audio_rows = 0
        self._text_rows = 0
        self._text_chunk_index = None
        self._reference_hidden_dtype = None
        self._chunk_rows = ()
        self._num_layers = None

    def _commit_references(self, context: MiniMaxH3ARAttentionContext) -> None:
        if len(context._pending_text) != context._num_layers:
            raise RuntimeError("Reference prefill must contain caption KV for every transformer layer")
        text_layers = {index: context._pending_text[index] for index in range(context._num_layers)}
        image_rows = context.reference_rows - context.text_rows - context.audio_reference_rows
        image_layers = self._image_layers
        audio_layers = self._audio_layers
        if image_rows:
            if self.image_ready:
                raise RuntimeError("Reference prefill cannot overwrite shared image KV")
            if len(context._pending_image) != context._num_layers:
                raise RuntimeError("Reference prefill must contain image KV for every transformer layer")
            image_layers = {index: context._pending_image[index] for index in range(context._num_layers)}
            if context.audio_reference_rows:
                if self.audio_ready or len(context._pending_audio) != context._num_layers:
                    raise RuntimeError("Reference prefill must contain new audio KV for every transformer layer")
                audio_layers = {index: context._pending_audio[index] for index in range(context._num_layers)}
        elif not self.image_ready:
            raise RuntimeError("Caption-only prefill requires existing shared image KV")
        hidden_dtype = context.reference_hidden_dtype
        if (hidden_dtype is not None and self._reference_hidden_dtype is not None
                and hidden_dtype != self._reference_hidden_dtype):
            raise ValueError("Reference prefill hidden dtype must remain constant within one generation")
        # All groups publish only when every layer and the complete forward
        # succeed. Later captions replace RT while shared RI/RA retain identity.
        self._text_layers = text_layers
        self._text_rows = context.text_rows
        self._text_chunk_index = context.chunk_index
        self._image_layers = image_layers
        self._audio_layers = audio_layers
        if image_rows:
            self._image_rows = image_rows
            self._audio_rows = context.audio_reference_rows
        if hidden_dtype is not None:
            self._reference_hidden_dtype = hidden_dtype
        self._num_layers = context._num_layers

    def _commit(self, context: MiniMaxH3ARAttentionContext) -> None:
        if not self.max_context_length:
            raise ValueError("Cannot commit to an AR cache with zero context length")
        if len(context._pending) != context._num_layers:
            raise RuntimeError("AR cache commit must contain exactly one KV entry for every transformer layer")
        updated = {}
        for layer_index in range(context._num_layers):
            entry = context._pending[layer_index]
            updated[layer_index] = (*self.layer_entries(layer_index), entry)[-self.max_context_length:]
        first = context._pending[0]
        chunk_rows = (*self._chunk_rows, (context.chunk_index, first.key.shape[1]))[-self.max_context_length:]
        # Publish only after every layer and the complete model forward succeed.
        self._layers = updated
        self._chunk_rows = chunk_rows
        self._num_layers = context._num_layers


@dataclass
class MiniMaxH3ARAttentionContext:
    """Fixed-reference prefill/generation, or dynamic inline references.

    ``history_position_ids`` contains AV-only positions for the retained
    chunks in cache order. The model stages layer writes locally and calls
    ``finish`` only after its forward succeeds, so failed forwards cannot
    leave partially committed history or references. First prefill is RT | RI | RA;
    subsequent prefills contain only the new RT. Cached-reference forwards
    contain AV only, with ``text_rows = reference_rows = 0``. Inline mode uses
    RT_window | RI | RA | AV; optional ``text_segment_offsets`` delimit its RT
    groups and AV reads only the final caption segment.
    """

    cache: MiniMaxH3ARCache
    chunk_index: int
    text_rows: int
    reference_rows: int
    history_position_ids: torch.Tensor
    audio_reference_rows: int = 0
    commit: bool = False
    text_segment_offsets: tuple[int, ...] | None = None
    prefill_references: bool = False
    use_cached_references: bool = False
    fix_t: bool = False
    reference_hidden_dtype: torch.dtype | None = field(default=None, init=False, repr=False)
    _pending: dict[int, MiniMaxH3ARKVChunk] = field(default_factory=dict, init=False, repr=False)
    _pending_text: dict[int, MiniMaxH3ARReferenceKV] = field(default_factory=dict, init=False, repr=False)
    _pending_image: dict[int, MiniMaxH3ARReferenceKV] = field(default_factory=dict, init=False, repr=False)
    _pending_audio: dict[int, MiniMaxH3ARReferenceKV] = field(default_factory=dict, init=False, repr=False)
    _num_layers: int = field(default=0, init=False, repr=False)
    _current_rows: int = field(default=0, init=False, repr=False)

    @property
    def rt_segment_offsets(self) -> tuple[int, ...]:
        if self.text_segment_offsets is not None:
            return self.text_segment_offsets
        return (0, self.text_rows) if self.text_rows else (0, )

    def validate(self, sequence_length: int, num_layers: int) -> None:
        if torch.is_grad_enabled():
            raise RuntimeError("AR KV cache is inference-only; use torch.no_grad() or torch.inference_mode()")
        if isinstance(self.chunk_index, bool) or not isinstance(self.chunk_index, int) or self.chunk_index < 0:
            raise ValueError("AR cache chunk_index must be a nonnegative integer")
        if not isinstance(self.fix_t, bool):
            raise ValueError("AR cache fix_t must be a boolean")
        if (isinstance(self.audio_reference_rows, bool) or not isinstance(self.audio_reference_rows, int)
                or self.audio_reference_rows < 0 or self.audio_reference_rows > self.reference_rows - self.text_rows):
            raise ValueError("AR audio_reference_rows must be a nonnegative count within the reference prefix")
        if not self.fix_t and (self.prefill_references or self.use_cached_references):
            raise ValueError("Reference KV reuse requires fix_t=True")
        if self.prefill_references and self.use_cached_references:
            raise ValueError("Reference prefill and cached-reference generation are mutually exclusive")
        if self.prefill_references:
            if self.commit or not 0 < self.text_rows <= self.reference_rows == sequence_length:
                raise ValueError("Reference prefill requires only nonempty caption/image rows and cannot commit AV")
            if self.cache.text_ready_for(self.chunk_index):
                raise ValueError("Current caption KV is already cached")
            includes_image = self.reference_rows > self.text_rows + self.audio_reference_rows
            if includes_image == self.cache.image_ready:
                raise ValueError("First reference prefill must include RI/RA; subsequent prefills must contain only RT")
            if self.cache.image_ready and self.reference_rows != self.text_rows:
                raise ValueError("Subsequent reference prefill must contain only RT")
        elif self.use_cached_references:
            if self.text_rows or self.reference_rows or sequence_length <= 0:
                raise ValueError("Cached-reference generation must contain AV rows only")
            if not self.cache.image_ready or not self.cache.text_ready_for(self.chunk_index):
                raise ValueError("Cached-reference generation requires shared image and current caption KV")
        elif not 0 < self.text_rows < self.reference_rows - self.audio_reference_rows <= self.reference_rows < sequence_length:
            raise ValueError("AR cache rows must be ordered as nonempty RT, RI, optional RA, and current AV")
        offsets = self.rt_segment_offsets
        if (not isinstance(offsets, tuple) or not offsets or offsets[0] != 0 or offsets[-1] != self.text_rows
                or any(isinstance(value, bool) or not isinstance(value, int) for value in offsets)
                or any(end <= start for start, end in zip(offsets, offsets[1:], strict=False))):
            raise ValueError("AR caption offsets must be increasing integer boundaries from zero to text_rows")
        if self.prefill_references and offsets != (0, self.text_rows):
            raise ValueError("Reference prefill must contain exactly the current caption")
        if num_layers <= 0:
            raise ValueError("AR cache requires at least one transformer layer")
        expected_indices = tuple(range(max(0, self.chunk_index - self.cache.max_context_length), self.chunk_index))
        if self.cache.chunk_indices != expected_indices:
            raise ValueError(f"AR cache history {self.cache.chunk_indices} does not match chunk {self.chunk_index}; "
                             f"expected {expected_indices}")
        if self.cache._num_layers is not None and self.cache._num_layers != num_layers:
            raise ValueError("AR cache cannot be reused with a different number of transformer layers")
        if self.history_position_ids.shape != (self.cache.history_rows, 3):
            raise ValueError("AR history_position_ids must match the retained AV KV rows and have three coordinates")
        if self.commit and not self.cache.max_context_length:
            raise ValueError("Cannot commit to an AR cache with zero context length")
        self._num_layers = num_layers
        self._current_rows = sequence_length - self.reference_rows
        self._pending.clear()
        self._pending_text.clear()
        self._pending_image.clear()
        self._pending_audio.clear()
        self.reference_hidden_dtype = None

    def stage_references(self, layer_index: int, key: torch.Tensor, value: torch.Tensor) -> None:
        if not self.prefill_references:
            raise RuntimeError("Reference KV may only be written during prefill")
        if layer_index in self._pending_text or not 0 <= layer_index < self._num_layers:
            raise RuntimeError("Reference prefill received a duplicate or invalid transformer layer")
        if key.shape != value.shape or key.ndim != 4 or key.shape[1] != self.reference_rows:
            raise ValueError("Reference prefill must contain matching unpadded 4D reference keys and values")
        self._pending_text[layer_index] = MiniMaxH3ARReferenceKV(
            key[:, :self.text_rows].detach().clone(),
            value[:, :self.text_rows].detach().clone(),
        )
        image_end = self.reference_rows - self.audio_reference_rows
        if image_end > self.text_rows:
            self._pending_image[layer_index] = MiniMaxH3ARReferenceKV(
                key[:, self.text_rows:image_end].detach().clone(),
                value[:, self.text_rows:image_end].detach().clone(),
            )
        if self.audio_reference_rows:
            self._pending_audio[layer_index] = MiniMaxH3ARReferenceKV(
                key[:, image_end:self.reference_rows].detach().clone(),
                value[:, image_end:self.reference_rows].detach().clone(),
            )

    def stage(self, layer_index: int, key: torch.Tensor, value: torch.Tensor) -> None:
        if not self.commit:
            return
        if layer_index in self._pending or not 0 <= layer_index < self._num_layers:
            raise RuntimeError("AR cache received a duplicate or invalid layer commit")
        if key.shape != value.shape or key.ndim != 4 or key.shape[1] != self._current_rows:
            raise ValueError("AR cache commit must contain matching current-only 4D AV keys and values")
        # Clone to avoid retaining the references, Q, and collective padding
        # through a view of the much larger all-to-all allocation.
        self._pending[layer_index] = MiniMaxH3ARKVChunk(
            self.chunk_index,
            key.detach().clone(),
            value.detach().clone(),
        )

    def finish(self) -> None:
        if self.prefill_references:
            self.cache._commit_references(self)
        elif self.commit:
            self.cache._commit(self)
        self._pending.clear()
        self._pending_text.clear()
        self._pending_image.clear()
        self._pending_audio.clear()


def minimax_h3_ar_cached_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    rotary_emb: RotaryEmbedding,
    history_rotary_emb: RotaryEmbedding,
    context: MiniMaxH3ARAttentionContext,
    layer_index: int,
    original_seq_len: int,
    apply_rotary: Callable[[torch.Tensor, RotaryEmbedding], torch.Tensor],
    attention: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Attend current queries to fixed history with FastVideo SP transport.

    ``attention`` is the model's existing exact dense attention backend.
    RI and RA are isolated; every RT reads its own rows and RA. Prefill stores
    their rotated KV and later captions read the already cached audio keys.
    Generation uses one rectangular AV attention reading cached references,
    historical AV, and itself. Inline mode evaluates every reference group.
    """
    if query.ndim != 4 or query.shape != key.shape or query.shape != value.shape:
        raise ValueError("AR attention expects matching local 4D Q/K/V tensors")
    qkv = torch.cat((query, key, value), dim=0)
    distributed = model_parallel_is_initialized()
    if distributed:
        qkv = sequence_model_parallel_all_to_all_4D(qkv, scatter_dim=2, gather_dim=1)
    transport_rows = int(qkv.shape[1])
    if not 0 < original_seq_len <= transport_rows:
        raise ValueError("AR attention original_seq_len exceeds the gathered current sequence")
    query, key, value = qkv[:, :original_seq_len].chunk(3, dim=0)
    prefix_rows = context.reference_rows
    raw_current_key = key[:, prefix_rows:]
    raw_current_value = value[:, prefix_rows:]
    query = apply_rotary(query, rotary_emb)
    key = apply_rotary(key, rotary_emb)

    def validate_entry(entry: MiniMaxH3ARKVChunk | MiniMaxH3ARReferenceKV) -> None:
        if (entry.key.shape[0] != key.shape[0] or entry.key.shape[2:] != key.shape[2:] or entry.key.device != key.device
                or entry.key.dtype != key.dtype or entry.value.shape != entry.key.shape
                or entry.value.dtype != value.dtype or entry.value.device != value.device):
            raise ValueError("AR cache batch, head shard, dtype, and device must match the current forward")

    offsets = context.rt_segment_offsets
    audio_start = prefix_rows - context.audio_reference_rows
    audio_key, audio_value = key[:, audio_start:prefix_rows], value[:, audio_start:prefix_rows]
    if context.prefill_references and context.cache.audio_ready:
        audio_entry = context.cache.audio_entry(layer_index)
        if audio_entry is None or audio_entry.key.shape[1] != context.cache.audio_rows:
            raise RuntimeError("Caption prefill requires complete shared audio KV")
        validate_entry(audio_entry)
        audio_key, audio_value = audio_entry.key, audio_entry.value
    outputs = [
        attention(query[:, start:end], torch.cat((key[:, start:end], audio_key), dim=1),
                  torch.cat((value[:, start:end], audio_value), dim=1))
        for start, end in zip(offsets, offsets[1:], strict=False)
    ]
    rt_end = context.text_rows
    if audio_start > rt_end:
        outputs.append(attention(query[:, rt_end:audio_start], key[:, rt_end:audio_start], value[:,
                                                                                                 rt_end:audio_start]))
    if context.audio_reference_rows:
        outputs.append(attention(query[:, audio_start:prefix_rows], audio_key, audio_value))
    if context.prefill_references:
        context.stage_references(layer_index, key, value)
    else:

        if context.use_cached_references:
            text = context.cache.text_entry(layer_index)
            image = context.cache.image_entry(layer_index)
            if (text is None or image is None or text.key.shape[1] != context.cache.text_rows
                    or image.key.shape[1] != context.cache.image_rows):
                raise RuntimeError("AR layer is missing complete caption/image KV")
            validate_entry(text)
            validate_entry(image)
            av_keys = [text.key, image.key]
            av_values = [text.value, image.value]
            if context.cache.audio_rows:
                audio = context.cache.audio_entry(layer_index)
                if audio is None or audio.key.shape[1] != context.cache.audio_rows:
                    raise RuntimeError("AR layer is missing complete audio KV")
                validate_entry(audio)
                av_keys.append(audio.key)
                av_values.append(audio.value)
        else:
            current_rt_start = offsets[-2]
            av_keys = [key[:, current_rt_start:prefix_rows]]
            av_values = [value[:, current_rt_start:prefix_rows]]
        history = context.cache.layer_entries(layer_index)
        if tuple(entry.chunk_index for entry in history) != context.cache.chunk_indices:
            raise RuntimeError("AR layer KV history does not match the committed chunk order")
        if history:
            for entry in history:
                validate_entry(entry)
            av_keys.append(apply_rotary(torch.cat([entry.key for entry in history], dim=1), history_rotary_emb))
            av_values.append(torch.cat([entry.value for entry in history], dim=1))
        av_keys.append(key[:, prefix_rows:])
        av_values.append(value[:, prefix_rows:])
        outputs.append(attention(query[:, prefix_rows:], torch.cat(av_keys, dim=1), torch.cat(av_values, dim=1)))
        context.stage(layer_index, raw_current_key, raw_current_value)
    output = torch.cat(outputs, dim=1)
    if transport_rows > original_seq_len:
        output = F.pad(output, (0, 0, 0, 0, 0, transport_rows - original_seq_len))
    if distributed:
        output = sequence_model_parallel_all_to_all_4D(output, scatter_dim=1, gather_dim=2)
    return output
