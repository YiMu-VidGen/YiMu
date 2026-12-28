# SPDX-License-Identifier: Apache-2.0
"""Read per-chunk prompts for MiniMax H3."""

import json
from pathlib import Path


def load_minimax_h3_ref2va_ar_captions(path: Path) -> tuple[str, ...]:
    """Load explicit per-source-chunk captions without automatic repetition."""
    path = path.expanduser().resolve()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Reference text file is not valid JSON: {path}") from error
    if not isinstance(document, list) or not document:
        raise ValueError(f"Reference text file {path} must contain a non-empty JSON list")

    captions: list[str] = []
    for index, caption in enumerate(document):
        if not isinstance(caption, str) or not caption.strip():
            raise TypeError(f"Reference text file {path} caption {index} must be a non-empty string")
        captions.append(caption.strip())
    return tuple(captions)
