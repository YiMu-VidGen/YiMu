# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/forward_context.py

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional


if TYPE_CHECKING:
    from fastvideo.attention import AttentionMetadata


@dataclass
class ForwardContext:
    current_timestep: int
    attn_metadata: "AttentionMetadata"  # set dynamically for each forward pass


_forward_context: Optional["ForwardContext"] = None


def get_forward_context() -> "ForwardContext":
    """Get the current forward context."""
    assert _forward_context is not None, (
        "Forward context is not set. Please use `set_forward_context` to set the forward context."
    )
    return _forward_context


@contextmanager
def set_forward_context(current_timestep, attn_metadata):
    global _forward_context
    previous = _forward_context
    _forward_context = ForwardContext(current_timestep, attn_metadata)
    try:
        yield
    finally:
        _forward_context = previous
