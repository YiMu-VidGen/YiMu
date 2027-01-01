<div align="center">

<img src="./assets/avatar_mark.png" width="78" alt="YiMu" align="left" />

<h1>YiMu-v1: Direct Your Avatar<br>in Real Time with Versatile Control</h1>

[![Homepage · YiMu v1](https://img.shields.io/badge/Homepage-YiMu%20v1-4266AB)](https://yimu-vidgen.github.io/v1/)
[![Tech Report · arXiv](https://img.shields.io/badge/Tech%20Report-arXiv-B31B1B)](https://arxiv.org/abs/2612.45409 "YiMu technical report on arXiv")
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-YiMu%20v1-FFD21E?logo=huggingface&logoColor=white)](https://huggingface.co/YiMu-VidGen/YiMu-v1)
[![Code license](https://img.shields.io/badge/Code-Apache%202.0-147969)](./LICENSE)

</div>

**YiMu** is a family of models for interactive video generation. The first model in the series, **YiMu v1**, focuses on real-time audiovisual avatar generation. Given a reference image, a voice reference, and a stream of text instructions, YiMu v1 jointly generates synchronized speech and video. Users can select the avatar’s timbre, direct its speech and body movements, specify how it interacts with objects, and edit the scene during generation.

<p align="center">
  <img src="./assets/avatar_teaser.png" width="100%" alt="YiMu v1 demonstrates voice control, audiovisual conversation, live editing, body motion, object interaction, long-horizon generation, and six visual styles." />
</p>

## 🔥 News

- **29 Dec 2026** — Released four-step inference. [Watch the example](./example/ref.mp4) or [run it locally](#quick-example).

<a id="installation"></a>

## 🚀 Installation

Use Python 3.12 on Linux with an NVIDIA driver compatible with CUDA 12.6. The repository includes the FastVideo components needed for inference.

```bash
git clone https://github.com/YiMu-VidGen/YiMu.git
cd YiMu
sudo apt-get update && sudo apt-get install -y python3.12 python3.12-venv
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

For real-time streaming deployment, please refer to [LightX2V](https://github.com/ModelTC/LightX2V).

<a id="checkpoints"></a>

## 🤗 Download Checkpoints

| Checkpoint | Download |
| --- | --- |
| MiniMax-H3 Ref2VA base (Diffusers, `transformer_ref`) | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe) |
| Pika H3 Flex Ref2VA few-step LoRA | [Pika-Labs/Pika-H3-Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex/tree/main/ref2va) |
| YiMu v1 LoRA | [YiMu-VidGen/YiMu-v1](https://huggingface.co/YiMu-VidGen/YiMu-v1/tree/main) |

Allow about **140 GiB** for the three checkpoints.

Place each checkpoint in its own directory under `weights/` at the repository root. For MiniMax-H3, use the top-level Diffusers components listed below.

```text
weights/
├── MiniMax-H3/                  # Ref2VA base
│   ├── model_index.json
│   ├── processor/
│   ├── tokenizer/
│   ├── text_encoder/
│   ├── transformer_ref/
│   ├── vae/
│   └── audio_vae/
├── Pika-H3-Flex/                # Pika few-step LoRA
│   └── ref2va/
│       ├── adapter.safetensors
│       └── manifest.json
└── YiMu-v1/                     # YiMu v1 LoRA
    └── adapter.safetensors
```

<a id="quick-example"></a>

## 🎮 Quick Example

```bash
bash run.sh example/ref.json showcase.mp4 --seed 42
```

The bundled [prompts](./example/ref.json), [image](./example/ref.png) and [voice sample](./example/ref.wav) generate a 60-second video in `showcase.mp4`. No API key is required. [Watch the recorded example](./example/ref.mp4).

<a id="prompts"></a>

## 🎬 Use Your Own Inputs

### 1. Prepare your image and voice sample

Place these two files in `my_video/` under the repository root.

| File | Purpose |
| --- | --- |
| `ref_image.png` | A PNG of the person and scene. The width-to-height ratio must be between 1:4 and 4:1, inclusive. |
| `ref_audio.wav` | A mono or stereo voice sample. YiMu uses up to the first 15 seconds for vocal timbre. |

If you already have `my_video/ref_text.json`, skip to [video generation](#generate-video).

### 2. Create a shot plan

Give your preferred vision model the [System Prompt](./docs/chunkwise-system.txt). Attach `ref_image.png` and describe the shot and duration. Keep the WAV local.

**Example user message**

```text
Duration: 60 seconds
Instruction: Give a friendly, conversational lesson in English on how to
feel more comfortable on camera. Stay seated and look into the lens.

0–10s: Smile, give a small wave, and ask if the viewer ever freezes
when the camera starts recording.
10–25s: Explain how imagining a close friend behind the lens can help.
Give an example of a greeting you would use with that friend.
25–40s: Show how to relax your shoulders. Pause for two seconds so
the viewer can try it with you.
40–55s: Explain how to recover after stumbling over a word. Demonstrate
by pausing, smiling, and calmly starting a sentence again.
55–60s: Ask which tip the viewer will try first, then wait with a smile.
```

Save the response as **`my_video/plan.json`**.

### 3. Generate chunk-wise prompts locally

```bash
python generate_prompt.py my_video --plan my_video/plan.json --duration 60
```

The script saves the prompts to **`my_video/ref_text.json`**.

<a id="generate-video"></a>

### 4. Generate the video

The launcher reads `ref_image.png`, `ref_audio.wav` and `ref_text.json` from the same folder and writes **`output.mp4`** in the current directory.

```bash
bash run.sh my_video output.mp4
```

For more examples, see the [chunk-wise prompt guide](./docs/chunkwise-prompts.md).

## 🤝 Acknowledgements

YiMu v1 builds on [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [Pika H3 Flex](https://github.com/Pika-Labs/Pika-H3-Flex), [FastVideo](https://github.com/hao-ai-lab/FastVideo), and [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL). See [NOTICE](./NOTICE) for source attribution.

<a id="citation"></a>

## 📝 Citation

```bibtex
@misc{wang2026yimudirectavatarreal,
      title={YiMu: Direct Your Avatar in Real Time with Versatile Control},
      author={Yanghao Wang and Hongrui Wang and Dong Liang and Yiling Kuang and Bowen Dong and Rongjin Guo and Leung Ka Chun and Yunqiao Yang and Jiale Yuan and Huankang Guan and Yuyang He and Xinyu Fu and Yang Bo and Tianyu Huang and Kien T. Pham and Chenyang Lei and Suiyun Zhang and Yuhao Liu and Rui Liu and Long Chen},
      year={2026},
      eprint={2612.45409},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.45409},
}
```

## 📄 License

The YiMu inference code is licensed under [Apache 2.0](./LICENSE). Third-party components retain their respective licenses and notices.

The MiniMax H3 base model and both LoRA adapters (Pika H3 Flex Ref2VA and YiMu v1) are subject to the [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/42ed227ee7df40d41602854ae760620d6eb651fe/LICENSE).
