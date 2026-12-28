# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache, wraps
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.nn.attention import flex_attention as _flex_attention_module
except ImportError:
    _flex_attention_module = None

if TYPE_CHECKING:
    from torch.nn.attention.flex_attention import BlockMask
else:
    BlockMask = Any

from fastvideo.attention.backends.abstract import AttentionMetadata
from fastvideo.attention.selector import backend_name_to_enum, get_attn_backend
from fastvideo.distributed.communication_op import (sequence_model_parallel_all_gather,
                                                    sequence_model_parallel_all_to_all_4D)
from fastvideo.distributed.parallel_state import (get_sp_parallel_rank, get_sp_world_size)
from fastvideo.forward_context import ForwardContext, get_forward_context
from fastvideo.platforms import AttentionBackendEnum
from fastvideo.utils import get_compute_dtype
from fastvideo.layers.rotary_embedding import _apply_rotary_emb

FLEX_ATTENTION_BLOCK_SIZE = 128
FlexMaskMod = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@cache
def _get_compiled_flex_attention() -> Callable[..., torch.Tensor] | None:
    """Compile FlexAttention only when an AR forward actually needs it.

    ``fastvideo.attention.layer`` is imported by every model family. Eagerly
    calling :func:`torch.compile` here would load TorchDynamo and its compiler
    dependencies during every ordinary ``import fastvideo``, including paths
    that never use FlexAttention.
    """
    if _flex_attention_module is None:
        return None
    return torch.compile(
        _flex_attention_module.flex_attention,
        dynamic=True,
        mode="max-autotune-no-cudagraphs",
    )


@dataclass
class FlexAttentionMetadata(AttentionMetadata):
    """One reusable FlexAttention mask for a real, unpadded sequence.

    ``block_mask`` covers ``padded_sequence_length`` rows. The corresponding
    ``mask_mod`` applies the caller's semantic mask only inside the first
    ``sequence_length`` rows; transport/kernel padding is isolated on the
    diagonal. ``current_timestep`` is informational and does not replace the
    independent timestep stored by :func:`set_forward_context`.
    """

    current_timestep: int | torch.Tensor | None = None
    block_mask: BlockMask = field(kw_only=True)
    sequence_length: int = field(kw_only=True)
    padded_sequence_length: int = field(kw_only=True)
    mask_mod: FlexMaskMod = field(kw_only=True, repr=False)


@dataclass(frozen=True)
class FlexAttentionBlockMaskRows:
    """Ordered sparse block rows used to construct a :class:`BlockMask`.

    PyTorch's :func:`create_block_mask` first materializes the complete token
    mask. That is convenient for short sequences, but a 420k-token H3 packed
    sequence would require an impossible ``S x S`` intermediate. Structured
    masks can instead provide the ordered block rows directly.

    ``kv_*`` is consumed by the forward pass and ``q_*`` is its sparse
    transpose, consumed by the backward pass. The optional ``full_*`` rows
    identify tiles on which ``mask_mod`` is uniformly true. Tensor shapes
    follow PyTorch's ``BlockMask`` convention::

        num_blocks: [..., number_of_rows]
        indices:    [..., number_of_rows, max_blocks_in_a_row]

    Supplying both orientations is intentional: ``BlockMask.from_kv_blocks``
    otherwise computes the transpose through a dense block adjacency matrix.
    """

    kv_num_blocks: torch.Tensor
    kv_indices: torch.Tensor
    q_num_blocks: torch.Tensor
    q_indices: torch.Tensor
    full_kv_num_blocks: torch.Tensor | None = None
    full_kv_indices: torch.Tensor | None = None
    full_q_num_blocks: torch.Tensor | None = None
    full_q_indices: torch.Tensor | None = None


def _validate_flex_block_rows(
    block_rows: FlexAttentionBlockMaskRows,
    *,
    num_blocks: int,
) -> None:
    partial_tensors = (
        ("kv", block_rows.kv_num_blocks, block_rows.kv_indices),
        ("q", block_rows.q_num_blocks, block_rows.q_indices),
    )
    full_values = (
        block_rows.full_kv_num_blocks,
        block_rows.full_kv_indices,
        block_rows.full_q_num_blocks,
        block_rows.full_q_indices,
    )
    if any(value is None for value in full_values) and not all(value is None for value in full_values):
        raise ValueError("full KV and Q block rows must either all be provided or all be omitted")

    row_tensors = list(partial_tensors)
    if full_values[0] is not None:
        row_tensors.extend((
            ("full_kv", block_rows.full_kv_num_blocks, block_rows.full_kv_indices),
            ("full_q", block_rows.full_q_num_blocks, block_rows.full_q_indices),
        ))

    batch_shape: tuple[int, ...] | None = None
    integer_dtypes = {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }
    for name, num_blocks_in_row, indices in row_tensors:
        assert num_blocks_in_row is not None and indices is not None
        if num_blocks_in_row.dtype not in integer_dtypes or indices.dtype not in integer_dtypes:
            raise TypeError(f"{name} block rows must use integer tensors")
        if num_blocks_in_row.ndim < 1 or indices.ndim != num_blocks_in_row.ndim + 1:
            raise ValueError(f"{name} block rows must have shapes [..., N] and [..., N, max_blocks], "
                             f"got {tuple(num_blocks_in_row.shape)} and {tuple(indices.shape)}")
        if num_blocks_in_row.shape[-1] != num_blocks or indices.shape[-2] != num_blocks:
            raise ValueError(f"{name} block rows must describe {num_blocks} blocks, got "
                             f"{tuple(num_blocks_in_row.shape)} and {tuple(indices.shape)}")
        if num_blocks_in_row.shape != indices.shape[:-1]:
            raise ValueError(f"{name} block count/index prefixes differ: "
                             f"{tuple(num_blocks_in_row.shape)} != {tuple(indices.shape[:-1])}")
        if batch_shape is None:
            batch_shape = tuple(num_blocks_in_row.shape[:-1])
        elif tuple(num_blocks_in_row.shape[:-1]) != batch_shape:
            raise ValueError(f"{name} block rows use a different batch/head prefix")
        max_blocks = int(indices.shape[-1])
        if max_blocks <= 0:
            raise ValueError(f"{name} block indices must reserve at least one column")
        if num_blocks_in_row.numel():
            min_count = int(num_blocks_in_row.min().item())
            max_count = int(num_blocks_in_row.max().item())
            if min_count < 0 or max_count > max_blocks:
                raise ValueError(f"{name} block counts must be in [0, {max_blocks}], got [{min_count}, {max_count}]")
        if indices.numel():
            min_index = int(indices.min().item())
            max_index = int(indices.max().item())
            if min_index < 0 or max_index >= num_blocks:
                raise ValueError(f"{name} block indices must be in [0, {num_blocks}), got [{min_index}, {max_index}]")


def _block_mask_from_rows(
    block_rows: FlexAttentionBlockMaskRows,
    *,
    padded_mask_mod: FlexMaskMod,
    padded_sequence_length: int,
    device: torch.device | str,
) -> BlockMask:
    if _flex_attention_module is None:
        raise ImportError("FlexAttention requires torch.nn.attention.flex_attention (PyTorch 2.5 or newer)")

    num_blocks = padded_sequence_length // FLEX_ATTENTION_BLOCK_SIZE
    _validate_flex_block_rows(block_rows, num_blocks=num_blocks)

    def copy(value: torch.Tensor | None) -> torch.Tensor | None:
        if value is None:
            return None
        return value.to(device=device, dtype=torch.int32).contiguous()

    return _flex_attention_module.BlockMask(
        seq_lengths=(padded_sequence_length, padded_sequence_length),
        kv_num_blocks=copy(block_rows.kv_num_blocks),
        kv_indices=copy(block_rows.kv_indices),
        full_kv_num_blocks=copy(block_rows.full_kv_num_blocks),
        full_kv_indices=copy(block_rows.full_kv_indices),
        q_num_blocks=copy(block_rows.q_num_blocks),
        q_indices=copy(block_rows.q_indices),
        full_q_num_blocks=copy(block_rows.full_q_num_blocks),
        full_q_indices=copy(block_rows.full_q_indices),
        BLOCK_SIZE=(FLEX_ATTENTION_BLOCK_SIZE, FLEX_ATTENTION_BLOCK_SIZE),
        mask_mod=padded_mask_mod,
    )


def build_flex_attention_metadata(
    mask_mod: FlexMaskMod,
    sequence_length: int,
    device: torch.device | str,
    *,
    current_timestep: int | torch.Tensor | None = None,
    compile_mask: bool = True,
    block_rows: FlexAttentionBlockMaskRows | None = None,
) -> FlexAttentionMetadata:
    """Build a 128-row-aligned BlockMask without exposing padding to data.

    The clamped indices are important for semantic mask closures backed by
    length-``sequence_length`` role/chunk tensors: ``create_block_mask`` also
    evaluates the closure for padded rows, which must not index past them.

    When ``block_rows`` is provided, the BlockMask is assembled directly from
    sparse block adjacency rows. This path never materializes a token-level
    mask and is required for long structured sequences such as H3 AR. The
    generic ``create_block_mask`` fallback remains available for short masks.
    """
    if isinstance(sequence_length, bool) or not isinstance(sequence_length, int) or sequence_length <= 0:
        raise ValueError(f"sequence_length must be a positive integer, got {sequence_length!r}")

    padded_sequence_length = (
        (sequence_length + FLEX_ATTENTION_BLOCK_SIZE - 1) // FLEX_ATTENTION_BLOCK_SIZE) * FLEX_ATTENTION_BLOCK_SIZE
    final_real_index = sequence_length - 1

    def padded_mask_mod(
        batch_index: torch.Tensor,
        head_index: torch.Tensor,
        query_index: torch.Tensor,
        key_value_index: torch.Tensor,
    ) -> torch.Tensor:
        query_is_real = query_index < sequence_length
        key_value_is_real = key_value_index < sequence_length
        safe_query_index = query_index.clamp(max=final_real_index)
        safe_key_value_index = key_value_index.clamp(max=final_real_index)
        real_allowed = mask_mod(batch_index, head_index, safe_query_index, safe_key_value_index)
        real_attention = query_is_real & key_value_is_real & real_allowed
        padding_self_attention = (~query_is_real) & (query_index == key_value_index)
        return real_attention | padding_self_attention

    if _flex_attention_module is None:
        raise ImportError("FlexAttention requires torch.nn.attention.flex_attention (PyTorch 2.5 or newer)")

    if block_rows is None:
        block_mask = _flex_attention_module.create_block_mask(
            padded_mask_mod,
            B=None,
            H=None,
            Q_LEN=padded_sequence_length,
            KV_LEN=padded_sequence_length,
            device=device,
            BLOCK_SIZE=FLEX_ATTENTION_BLOCK_SIZE,
            _compile=compile_mask,
        )
    else:
        block_mask = _block_mask_from_rows(
            block_rows,
            padded_mask_mod=padded_mask_mod,
            padded_sequence_length=padded_sequence_length,
            device=device,
        )
    return FlexAttentionMetadata(
        current_timestep=current_timestep,
        block_mask=block_mask,
        sequence_length=sequence_length,
        padded_sequence_length=padded_sequence_length,
        mask_mod=padded_mask_mod,
    )


def _attention_compile_disabled() -> bool:
    """Whether to keep attention ``forward`` out of the torch.compile graph.

    Defaults to ``True`` (the historical behavior: attention runs eager via
    ``torch.compiler.disable``). Set ``FASTVIDEO_DISABLE_ATTENTION_COMPILE=0``
    to let attention instances constructed under that environment be traced.
    """
    val = os.environ.get("FASTVIDEO_DISABLE_ATTENTION_COMPILE")
    if val is None:
        return True
    return val.strip().lower() not in ("0", "false", "no", "off", "")


def _attention_compile_explicitly_disabled() -> bool:
    """Whether the environment explicitly requests the eager boundary.

    Regional compile can override the historical default for one loaded
    transformer, but it must still honor an explicit debugging escape hatch.
    """
    return "FASTVIDEO_DISABLE_ATTENTION_COMPILE" in os.environ and _attention_compile_disabled()


def _maybe_compiler_disable(fn):
    """Defer the eager/traceable choice to each attention instance.

    A class-definition-time choice makes a process-wide default the only
    option. The deferred wrapper keeps ordinary instances on the historical
    eager boundary while allowing the regional loader to opt in only the
    attention modules owned by the transformer it is compiling.
    """
    disabled_fn = torch.compiler.disable(fn)

    @wraps(fn)
    def _dispatch(self, *args, **kwargs):
        if self._compile_forward_enabled:
            return fn(self, *args, **kwargs)
        return disabled_fn(self, *args, **kwargs)

    return _dispatch


class DistributedAttention(nn.Module):
    """Distributed attention layer.
    """

    def __init__(self,
                 num_heads: int,
                 head_size: int,
                 num_kv_heads: int | None = None,
                 softmax_scale: float | None = None,
                 mask_future: bool = False,
                 supported_attention_backends: tuple[AttentionBackendEnum, ...]
                 | None = None,
                 prefix: str = "",
                 **extra_impl_args) -> None:
        super().__init__()
        if softmax_scale is None:
            self.softmax_scale = head_size**-0.5
        else:
            self.softmax_scale = softmax_scale

        if num_kv_heads is None:
            num_kv_heads = num_heads

        dtype = get_compute_dtype()
        attn_backend = get_attn_backend(head_size, dtype, supported_attention_backends=supported_attention_backends)
        impl_cls = attn_backend.get_impl_cls()
        self.attn_impl = impl_cls(num_heads=num_heads,
                                  head_size=head_size,
                                  mask_future=mask_future,
                                  softmax_scale=self.softmax_scale,
                                  num_kv_heads=num_kv_heads,
                                  prefix=f"{prefix}.impl",
                                  **extra_impl_args)
        # Register attn_impl as submodule if it has learnable parameters (e.g., SLA's proj_l)
        # This ensures its parameters are included in state_dict() for saving/loading
        if isinstance(self.attn_impl, nn.Module):
            self.add_module('attn_impl', self.attn_impl)
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.backend = backend_name_to_enum(attn_backend.get_name())
        self.dtype = dtype
        # Preserve the historical compiler-disabled default. The regional
        # inference loader may enable this one instance after validating the
        # transformer's resolved backend; no process-global default changes.
        self._compile_forward_enabled = not _attention_compile_disabled()

    def _set_compile_forward_enabled(self, enabled: bool) -> None:
        self._compile_forward_enabled = enabled

    @_maybe_compiler_disable
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        original_seq_len: int | None = None,
        replicated_q: torch.Tensor | None = None,
        replicated_k: torch.Tensor | None = None,
        replicated_v: torch.Tensor | None = None,
        freqs_cis: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass for distributed attention.
        
        Args:
            q (torch.Tensor): Query tensor [batch_size, seq_len, num_heads, head_dim]
            k (torch.Tensor): Key tensor [batch_size, seq_len, num_heads, head_dim]
            v (torch.Tensor): Value tensor [batch_size, seq_len, num_heads, head_dim]
            original_seq_len (int): Original (unpadded) full sequence length
            replicated_q (Optional[torch.Tensor]): Replicated query tensor, typically for text tokens
            replicated_k (Optional[torch.Tensor]): Replicated key tensor
            replicated_v (Optional[torch.Tensor]): Replicated value tensor
            
        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: A tuple containing:
                - o (torch.Tensor): Output tensor after attention for the main sequence
                - replicated_o (Optional[torch.Tensor]): Output tensor for replicated tokens, if provided
        """
        # Check input shapes
        assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4, "Expected 4D tensors"
        batch_size, _, num_heads, _ = q.shape
        local_rank = get_sp_parallel_rank()
        world_size = get_sp_world_size()

        forward_context: ForwardContext = get_forward_context()
        ctx_attn_metadata = forward_context.attn_metadata

        # Stack QKV
        qkv = torch.cat([q, k, v], dim=0)  # [3*batch, seq_len, num_heads, head_dim]

        # Redistribute heads across sequence dimension
        qkv = sequence_model_parallel_all_to_all_4D(qkv, scatter_dim=2, gather_dim=1)

        # After all-to-all, each rank has the full sequence but only a subset of heads.
        # Trim away SP padding for attention compute, then pad back before returning.
        original_seq_len = original_seq_len or qkv.shape[1]
        pad_seq_len = qkv.shape[1] - original_seq_len
        qkv = qkv[:, :original_seq_len, :, :]

        if freqs_cis is not None:
            cos, sin = freqs_cis
            qkv[:batch_size * 2] = _apply_rotary_emb(qkv[:batch_size * 2], cos, sin, is_neox_style=False)
        # Apply backend-specific preprocess_qkv
        qkv = self.attn_impl.preprocess_qkv(qkv, ctx_attn_metadata)

        # Concatenate with replicated QKV if provided
        if replicated_q is not None:
            assert replicated_k is not None and replicated_v is not None
            replicated_qkv = torch.cat([replicated_q, replicated_k, replicated_v],
                                       dim=0)  # [3, seq_len, num_heads, head_dim]
            heads_per_rank = num_heads // world_size
            replicated_qkv = replicated_qkv[:, :, local_rank * heads_per_rank:(local_rank + 1) * heads_per_rank]
            qkv = torch.cat([qkv, replicated_qkv], dim=1)

        q, k, v = qkv.chunk(3, dim=0)

        output = self.attn_impl.forward(q, k, v, ctx_attn_metadata)

        # Redistribute back if using sequence parallelism
        replicated_output = None
        if replicated_q is not None:
            split_idx = original_seq_len
            replicated_output = output[:, split_idx:]
            output = output[:, :split_idx]
            # TODO: make this asynchronous
            replicated_output = sequence_model_parallel_all_gather(replicated_output.contiguous(), dim=2)
        # Apply backend-specific postprocess_output
        output = self.attn_impl.postprocess_output(output, ctx_attn_metadata)

        output = torch.nn.functional.pad(output, (0, 0, 0, 0, 0, pad_seq_len))

        output = sequence_model_parallel_all_to_all_4D(output, scatter_dim=1, gather_dim=2)

        return output, replicated_output


class DistributedFlexAttention(nn.Module):
    """Parameter-free FlexAttention with FastVideo sequence parallelism.

    The caller supplies an already-sharded ``[B, local_S, H, D]`` sequence.
    As in :class:`DistributedAttention`, the first all-to-all restores the
    complete sequence while sharding heads. FlexAttention's independent
    128-row padding is removed before SP transport padding is restored for the
    reverse collective.
    """

    def __init__(self, head_size: int, softmax_scale: float | None = None) -> None:
        super().__init__()
        if isinstance(head_size, bool) or not isinstance(head_size, int) or head_size <= 0:
            raise ValueError(f"head_size must be a positive integer, got {head_size!r}")
        self.softmax_scale = head_size**-0.5 if softmax_scale is None else float(softmax_scale)
        self._compile_forward_enabled = not _attention_compile_disabled()

    def _set_compile_forward_enabled(self, enabled: bool) -> None:
        self._compile_forward_enabled = enabled

    @_maybe_compiler_disable
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        original_seq_len: int | None = None,
        *,
        attn_metadata: FlexAttentionMetadata | None = None,
    ) -> tuple[torch.Tensor, None]:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError("DistributedFlexAttention expects 4D Q/K/V tensors")
        if q.shape != k.shape or q.shape != v.shape:
            raise ValueError("DistributedFlexAttention requires identical Q/K/V shapes, "
                             f"got {tuple(q.shape)}, {tuple(k.shape)}, and {tuple(v.shape)}")

        if attn_metadata is None:
            candidate = get_forward_context().attn_metadata
            if not isinstance(candidate, FlexAttentionMetadata):
                raise TypeError("DistributedFlexAttention requires FlexAttentionMetadata "
                                "in the forward context")
            attn_metadata = candidate

        qkv = torch.cat((q, k, v), dim=0)
        qkv = sequence_model_parallel_all_to_all_4D(qkv, scatter_dim=2, gather_dim=1)
        transport_sequence_length = int(qkv.shape[1])
        if original_seq_len is None:
            original_seq_len = transport_sequence_length
        if original_seq_len <= 0 or original_seq_len > transport_sequence_length:
            raise ValueError(f"original_seq_len must be in [1, {transport_sequence_length}], got {original_seq_len}")
        if attn_metadata.sequence_length != original_seq_len:
            raise ValueError("FlexAttention metadata sequence length does not match the packed sequence: "
                             f"{attn_metadata.sequence_length} != {original_seq_len}")

        expected_padded_length = (
            (original_seq_len + FLEX_ATTENTION_BLOCK_SIZE - 1) // FLEX_ATTENTION_BLOCK_SIZE) * FLEX_ATTENTION_BLOCK_SIZE
        if attn_metadata.padded_sequence_length != expected_padded_length:
            raise ValueError("FlexAttention metadata has an invalid padded length: "
                             f"expected {expected_padded_length}, got {attn_metadata.padded_sequence_length}")

        qkv = qkv[:, :original_seq_len]
        flex_padding = expected_padded_length - original_seq_len
        if flex_padding:
            qkv = F.pad(qkv, (0, 0, 0, 0, 0, flex_padding))
        q, k, v = qkv.chunk(3, dim=0)
        compiled_flex_attention = _get_compiled_flex_attention()
        if compiled_flex_attention is None:
            raise ImportError("FlexAttention requires torch.nn.attention.flex_attention (PyTorch 2.5 or newer)")

        output = compiled_flex_attention(
            query=q.transpose(1, 2),
            key=k.transpose(1, 2),
            value=v.transpose(1, 2),
            block_mask=attn_metadata.block_mask,
            scale=self.softmax_scale,
        ).transpose(1, 2)
        output = output[:, :original_seq_len].contiguous()

        transport_padding = transport_sequence_length - original_seq_len
        if transport_padding:
            output = F.pad(output, (0, 0, 0, 0, 0, transport_padding))
        output = sequence_model_parallel_all_to_all_4D(output, scatter_dim=1, gather_dim=2)
        return output, None


class DistributedAttention_VSA(DistributedAttention):
    """Distributed attention layer with VSA support.
    """

    @_maybe_compiler_disable
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        original_seq_len: int,
        replicated_q: torch.Tensor | None = None,
        replicated_k: torch.Tensor | None = None,
        replicated_v: torch.Tensor | None = None,
        gate_compress: torch.Tensor | None = None,
        freqs_cis: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass for distributed attention.
        
        Args:
            q (torch.Tensor): Query tensor [batch_size, seq_len, num_heads, head_dim]
            k (torch.Tensor): Key tensor [batch_size, seq_len, num_heads, head_dim]
            v (torch.Tensor): Value tensor [batch_size, seq_len, num_heads, head_dim]
            original_seq_len (int): Original (unpadded) full sequence length
            gate_compress (torch.Tensor): Gate compress tensor [batch_size, seq_len, num_heads, head_dim]
            replicated_q (Optional[torch.Tensor]): Replicated query tensor, typically for text tokens
            replicated_k (Optional[torch.Tensor]): Replicated key tensor
            replicated_v (Optional[torch.Tensor]): Replicated value tensor
            
        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: A tuple containing:
                - o (torch.Tensor): Output tensor after attention for the main sequence
                - replicated_o (Optional[torch.Tensor]): Output tensor for replicated tokens, if provided
        """
        # Check text tokens are not supported for VSA now
        assert replicated_q is None and replicated_k is None and replicated_v is None, "Replicated QKV is not supported for VSA now"
        # Check input shapes
        assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4, "Expected 4D tensors"

        forward_context: ForwardContext = get_forward_context()
        ctx_attn_metadata = forward_context.attn_metadata

        batch_size, seq_len, num_heads, head_dim = q.shape
        # Stack QKV (a caller with a structurally-zero gate passes None and
        # skips the gate's share of the all-to-all/tile traffic)
        stack = [q, k, v] if gate_compress is None else [q, k, v, gate_compress]
        qkvg = torch.cat(stack, dim=0)  # [3or4*batch, seq_len, num_heads, head_dim]

        # Redistribute heads across sequence dimension
        # Before: [3or4*batch, shard_seq_len, num_heads, head_dim]
        # After:  [4*batch, full_seq_len, shard_num_heads, head_dim]
        qkvg = sequence_model_parallel_all_to_all_4D(qkvg, scatter_dim=2, gather_dim=1)

        # After all-to-all, each rank has the full sequence but only a subset of heads
        pad_seq_len = qkvg.shape[1] - original_seq_len
        qkvg = qkvg[:, :original_seq_len, :, :]

        if freqs_cis is not None:
            cos, sin = freqs_cis
            qkvg[:batch_size * 2] = _apply_rotary_emb(qkvg[:batch_size * 2], cos, sin, is_neox_style=False)

        qkvg = self.attn_impl.preprocess_qkv(qkvg, ctx_attn_metadata)

        if gate_compress is None:
            q, k, v = qkvg.chunk(3, dim=0)
        else:
            q, k, v, gate_compress = qkvg.chunk(4, dim=0)
        output = self.attn_impl.forward(q, k, v, gate_compress, ctx_attn_metadata)  # type: ignore[call-arg]

        # Redistribute back if using sequence parallelism
        replicated_output = None

        # Apply backend-specific postprocess_output
        output = self.attn_impl.postprocess_output(output, ctx_attn_metadata)

        output = torch.nn.functional.pad(output, (0, 0, 0, 0, 0, pad_seq_len))

        output = sequence_model_parallel_all_to_all_4D(output, scatter_dim=1, gather_dim=2)
        return output, replicated_output


class LocalAttention(nn.Module):
    """Attention layer.
    """

    def __init__(self,
                 num_heads: int,
                 head_size: int,
                 num_kv_heads: int | None = None,
                 softmax_scale: float | None = None,
                 mask_future: bool = False,
                 supported_attention_backends: tuple[AttentionBackendEnum, ...]
                 | None = None,
                 default_backend: AttentionBackendEnum | None = None,
                 **extra_impl_args) -> None:
        super().__init__()
        if softmax_scale is None:
            self.softmax_scale = head_size**-0.5
        else:
            self.softmax_scale = softmax_scale
        if num_kv_heads is None:
            num_kv_heads = num_heads

        dtype = get_compute_dtype()
        attn_backend = get_attn_backend(head_size,
                                        dtype,
                                        supported_attention_backends=supported_attention_backends,
                                        default_backend=default_backend)
        impl_cls = attn_backend.get_impl_cls()
        self.attn_impl = impl_cls(num_heads=num_heads,
                                  head_size=head_size,
                                  softmax_scale=self.softmax_scale,
                                  num_kv_heads=num_kv_heads,
                                  mask_future=mask_future,
                                  **extra_impl_args)
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.backend = backend_name_to_enum(attn_backend.get_name())
        self.dtype = dtype

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Apply local attention between query, key and value tensors.
        
        Args:
            q (torch.Tensor): Query tensor of shape [batch_size, seq_len, num_heads, head_dim]
            k (torch.Tensor): Key tensor of shape [batch_size, seq_len, num_heads, head_dim] 
            v (torch.Tensor): Value tensor of shape [batch_size, seq_len, num_heads, head_dim]
            
        Returns:
            torch.Tensor: Output tensor after local attention
        """
        # Check input shapes
        assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4, "Expected 4D tensors"

        forward_context: ForwardContext = get_forward_context()
        ctx_attn_metadata = forward_context.attn_metadata

        if freqs_cis is not None:
            cos, sin = freqs_cis
            q = _apply_rotary_emb(q, cos, sin, is_neox_style=False)
            k = _apply_rotary_emb(k, cos, sin, is_neox_style=False)

        output = self.attn_impl.forward(q, k, v, ctx_attn_metadata)
        return output
