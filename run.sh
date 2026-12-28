#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd)"
export HF_HUB_OFFLINE=1 FASTVIDEO_ATTENTION_BACKEND=TORCH_SDPA FASTVIDEO_ULYSSES_A2A=off
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
exec python "$root/infer.py" "$@"
