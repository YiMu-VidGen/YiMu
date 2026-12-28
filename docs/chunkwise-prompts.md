# Generate YiMu prompts

## 1. Create a shot plan

Copy the [System Prompt](./chunkwise-system.txt) into your preferred vision model. Attach `ref_image.png` to your message and specify a duration and direction. Keep `ref_audio.wav` local for inference.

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

**Other examples**

| Goal | Example user message |
| --- | --- |
| Exact dialogue | 5 seconds. Say "Take a breath. You’ve got this." Then nod. |
| Let the model write the dialogue | 10 seconds. Introduce yourself in English and ask the viewer a question. |
| Action only | 5 seconds. Look down at your hands, then smile at the camera. Stay silent throughout. |

Save the returned JSON object as **`my_video/plan.json`**. The model describes the person and scene and assigns actions and dialogue to each chunk. Joining the `words` fields in order should reproduce the full `script`. Leave them empty for silent shots.

## 2. Render the prompts locally

Keep `ref_image.png`, `ref_audio.wav` and `plan.json` together in `my_video/`. For the 60-second example, run the following command from the repository root.

```bash
python generate_prompt.py my_video --plan my_video/plan.json --duration 60
```

The script preserves the planned boundaries, adds timestamps, dialogue context and voice references, and saves [`my_video/ref_text.json`](../example/ref.json) offline. Each chunk lasts 17/24 seconds. The optional `--duration` checks the count (85 chunks for 60 seconds). Omit it to use the plan's length.

[Generate the video](../README.md#generate-video)
