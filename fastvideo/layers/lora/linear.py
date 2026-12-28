# SPDX-License-Identifier: Apache-2.0
# Adapted from SGLang https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/lora/layers.py
"""Frozen low-rank projections for MiniMax H3."""
import json

import torch
from torch import nn
from torch.distributed.tensor import DTensor


def adapter_keys(scene, pika, manifest_path):
    """Match YiMu projections to the Diffusers keys in Pika Ref2VA."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("task"), manifest.get("trunk"), manifest.get("rank"), manifest.get("alpha")) != (
        "ref2va", "transformer_ref", 128, 128
    ):
        raise ValueError("Expected the Pika H3 Flex Ref2VA rank-128 manifest")

    pairs = {}
    for key in pika.keys():
        if not key.endswith(".lora_A.default.weight"):
            continue
        source = key.removesuffix(".lora_A.default.weight")
        name = (source.replace(".attn.to_out.0", ".attn.to_out")
                .replace(".ff.net.0.proj", ".ff.fc_in")
                .replace(".ff.net.2", ".ff.fc_out"))
        pairs[name] = source

    for label, weights, names, suffix, rank in (
        ("YiMu", scene, pairs.keys(), ".weight", 384),
        ("Pika", pika, pairs.values(), ".default.weight", 128),
    ):
        expected = {f"{n}.lora_{side}{suffix}" for n in names for side in "AB"}
        if len(pairs) != 312 or set(weights.keys()) != expected:
            raise ValueError(f"Expected 312 matching Ref2VA LoRA pairs in {label}")
        for n in names:
            a = weights.get_slice(n + ".lora_A" + suffix).get_shape()
            b = weights.get_slice(n + ".lora_B" + suffix).get_shape()
            if len(a) != 2 or len(b) != 2 or a[0] != rank or b[1] != rank:
                raise ValueError(f"Invalid {label} rank or shape for {n}")
    for name, source in pairs.items():
        for side, axis in (("A", 1), ("B", 0)):
            left = scene.get_slice(f"{name}.lora_{side}.weight").get_shape()
            right = pika.get_slice(f"{source}.lora_{side}.default.weight").get_shape()
            if left[axis] != right[axis]:
                raise ValueError(f"Adapter dimensions disagree for {name}")
    return pairs


class AdapterLinear(nn.Module):
    def __init__(self, base_layer: nn.Module, rank: int):
        super().__init__()
        self.base_layer = base_layer
        weight = base_layer.weight
        self.lora_A = nn.Parameter(weight.new_empty(rank, weight.shape[1]), requires_grad=False)
        self.lora_B = nn.Parameter(weight.new_empty(weight.shape[0], rank), requires_grad=False)

    @torch.compile()
    def forward(self, x):
        a, b = self.lora_A, self.lora_B
        if isinstance(b, DTensor):
            a, b = a.to_local(), b.to_local()
        # Both released adapters have alpha / rank = 1.
        delta = x @ a.to(x, non_blocking=True).T @ b.to(x, non_blocking=True).T
        output, bias = self.base_layer(x)
        output = output + delta
        # Pika stores FP32 factors. Its matmuls follow the sampler's autocast policy.
        pika = x.float() @ self.pika_A.T @ self.pika_B.T
        return output + pika.to(output.dtype), bias
