"""MiniMax H3 Ref2VA four-step inference."""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "weights"
BASE = ROOT / "MiniMax-H3"
PIKA = ROOT / "Pika-H3-Flex/ref2va/adapter.safetensors"
SCENE = ROOT / "YiMu-v1/adapter.safetensors"


def check(image_path, audio_path):
    import av
    from PIL import Image
    from safetensors import safe_open
    from fastvideo.layers.lora.linear import adapter_keys

    with Image.open(image_path) as image:
        image.verify()
    with av.open(str(audio_path)) as media:
        frame = next(media.decode(audio=0))
        if not frame.samples or len(frame.layout.channels) not in (1, 2):
            raise ValueError("Expected mono or stereo WAV")
    for name in ("processor", "tokenizer", "text_encoder", "transformer_ref", "vae", "audio_vae"):
        if not (BASE / name).is_dir():
            raise FileNotFoundError(BASE / name)
    with safe_open(BASE / "audio_vae/diffusion_pytorch_model.safetensors", framework="pt") as audio:
        audio.keys()
    json.loads((BASE / "model_index.json").read_text())
    for index in (
        BASE / "text_encoder/model.safetensors.index.json",
        BASE / "transformer_ref/diffusion_pytorch_model.safetensors.index.json",
        BASE / "vae/diffusion_pytorch_model.safetensors.index.json",
    ):
        for name in set(json.loads(index.read_text())["weight_map"].values()):
            with safe_open(index.parent / name, framework="pt") as weights:
                weights.keys()
    with safe_open(SCENE, framework="pt") as scene, safe_open(PIKA, framework="pt") as pika:
        adapter_keys(scene, pika, PIKA.with_name("manifest.json"))


def sources(path):
    path = path.expanduser().resolve()
    if path.is_dir():
        path = path / "ref_text.json"
    if path.suffix != ".json":
        raise ValueError("Expected an input directory or a JSON file")
    if path.name == "ref_text.json":
        return path.with_name("ref_image.png"), path.with_name("ref_audio.wav"), path
    return path.with_suffix(".png"), path.with_suffix(".wav"), path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Reference directory or per-chunk JSON file")
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=Path("output.mp4"),
        help="Output MP4 path (default: output.mp4)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    parser.add_argument(
        "--check", action="store_true", help="Validate prompts, media and weight headers on CPU"
    )
    parser.add_argument("--mode", choices=("advanced",), help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        image_path, audio_path, text_path = sources(args.input)
        if args.check or "LOCAL_RANK" not in os.environ:
            for path in (text_path, image_path, audio_path):
                if not path.is_file():
                    raise FileNotFoundError(path)
            captions = json.loads(text_path.read_text(encoding="utf-8"))
            if (
                not isinstance(captions, list)
                or not captions
                or not all(isinstance(s, str) and s.strip() for s in captions)
            ):
                raise ValueError("Expected a nonempty JSON array of nonempty strings")
            print(f"{len(captions)} chunks, {len(captions) * 17 / 24:.3f} s", flush=True)
            if args.check:
                check(image_path, audio_path)
                print("Input and weight headers OK")
                return
            if args.output.suffix.lower() != ".mp4":
                parser.error("Output filename must end in .mp4")
            import subprocess
            import sys

            raise SystemExit(
                subprocess.call(
                    [
                        sys.executable,
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        "--nproc-per-node=" + os.environ.get("GPUS", "8"),
                        str(Path(__file__).resolve()),
                        str(text_path),
                        str(args.output),
                        "--seed",
                        str(args.seed),
                    ]
                )
            )
    except (OSError, ValueError, StopIteration) as exc:
        parser.error(str(exc) or "No decodable audio")
    folder = image_path.parent
    import torch
    from fastvideo.distributed import (
        maybe_init_distributed_environment_and_model_parallel,
        get_world_group,
        cleanup_dist_env_and_memory,
    )
    from fastvideo.inference.loader import InferenceConfig, load_transformer
    from fastvideo.inference.conditioning import encode_references, decode_latents
    from fastvideo.inference.media import write_mp4
    from fastvideo.pipelines.basic.minimax_h3.ar_sampling import sample_minimax_h3_ar

    size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=size)
    try:
        world = get_world_group()
        cfg = InferenceConfig(world_size=size)
        with torch.no_grad():
            cond = encode_references(
                folder,
                text_path,
                str(BASE),
                cfg,
                image_path=image_path,
                audio_path=audio_path,
                world_group=world,
            )
        torch.cuda.empty_cache()
        model = load_transformer(BASE, PIKA, SCENE, cfg)
        with torch.no_grad():
            video, audio = sample_minimax_h3_ar(
                model,
                cond,
                device=torch.device("cuda", torch.cuda.current_device()),
                seed=args.seed,
                max_context_length=10,
            )
            del model, cond
            import gc

            gc.collect()
            torch.cuda.empty_cache()
            if world.rank == 0:
                frames, waveform, rate = decode_latents(video, audio, str(BASE), cfg)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                write_mp4(str(args.output), frames, fps=24, audio=waveform, audio_sample_rate=rate)
            torch.distributed.barrier()
    finally:
        cleanup_dist_env_and_memory()


if __name__ == "__main__":
    main()
