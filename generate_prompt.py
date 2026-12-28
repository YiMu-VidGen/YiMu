"""Generate YiMu prompts from a saved plan or a new instruction."""

import argparse
import base64
import json
import math
import os
from pathlib import Path
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from infer import sources


def request_plan(image, instruction, count):
    missing = [name for name in ("CHAT_URL", "VISION_MODEL", "API_KEY") if not os.getenv(name)]
    if missing:
        raise ValueError("Set the following environment variables: " + ", ".join(missing))

    system = Path(__file__).with_name("docs") / "chunkwise-system.txt"
    data = base64.b64encode(image.read_bytes()).decode("ascii")
    message = f"N = {count} chunks ({count * 17 / 24:.3f} seconds).\nDirection: {instruction}"
    payload = {
        "model": os.environ["VISION_MODEL"],
        "messages": [
            {"role": "system", "content": system.read_text(encoding="utf-8")},
            {"role": "user", "content": [
                {"type": "text", "text": message},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
            ]},
        ],
    }
    request = Request(
        os.environ["CHAT_URL"], data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["API_KEY"]},
    )
    with urlopen(request, timeout=300) as response:
        choice = json.load(response)["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("Plan truncated. Shorten the duration or increase the provider's output limit.")
    return parse_plan(choice["message"]["content"])


def parse_plan(content):
    content = content.strip()
    if content.startswith("```"):
        content = content.partition("\n")[2].removesuffix("```")
    return json.loads(content)


def render(plan, instruction, count):
    chunks, script = plan["chunks"], plan["script"]
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("The plan must contain a nonempty chunks array")
    if count is not None and len(chunks) != count:
        raise ValueError(f"Expected exactly {count} chunks. Check the model's response or retry.")
    if not isinstance(script, str) or (script and not script.strip()):
        raise ValueError("Expected dialogue or an empty string for silence")
    quoted = re.findall(r'[“"]([^”"]+)[”"]', instruction)
    if len(quoted) == 1 and re.search(r'(?:说|念|\bsays?|\bread)\s*[：:,]?\s*[“"]', instruction, re.I):
        if script != quoted[0]:
            raise ValueError("The generated dialogue differs from the quoted line")
    if script and re.search(r"全程(?:不说话|无对白|静默)|\bno dialogue throughout\b", instruction, re.I):
        raise ValueError("Unexpected speech in a silent shot")
    words = [c["words"] for c in chunks]
    if "".join(words) != script or any(w and not w.strip() for w in words):
        raise ValueError("Chunk dialogue must reproduce the script, including punctuation and spaces")
    fields = [plan["person"], plan["scene"], *[c["action"] for c in chunks]]
    if script:
        fields.append(plan["language"])
    if any(not isinstance(v, str) or not v.strip() for v in fields):
        raise ValueError("Missing person, scene, action or spoken language")
    if any("<d>" in v or "</d>" in v for v in fields + words):
        raise ValueError("Unexpected dialogue markup")
    person, scene = fields[:2]
    shared = f"""subject_definitions:
<Subject 1> is the person in <Picture 1>. {person}
<Subject 2> is the environment in <Picture 1>. {scene}
<Audio 1> is the voice-timbre reference for <Subject 1> (S1).

summary:
[reference generation + audio reference] <Subject 1> acts in <Subject 2> using <Audio 1> as the voice-timbre reference.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - {person}
<Subject 2> (appears in [Shot 1]): fully_preserved - {scene}
<Audio 1>: reference - preserve the vocal timbre of <Subject 1>."""
    prompts = []
    for i, (chunk, line) in enumerate(zip(chunks, words)):
        minutes, ms = divmod(round(i * 17000 / 24), 60000)
        start = f"{minutes:02d}:{ms // 1000:02d}.{ms % 1000:03d}"
        detail = f"[Shot 1] At {start}, <Subject 1> (S1) {chunk['action']}"
        if line:
            context = "".join(words[max(0, i-1):i+2]).strip()
            detail += (f" <Subject 1> (S1) speaks with the voice timbre referenced from <Audio 1>: "
                       f"{context}(context) <d>[{plan['language']}]{line}</d>(current).")
        else:
            detail += " The subject remains silent with lips closed."
        prompts.append(f"{shared}\n\ndetailed_description:\n{detail}\n\noverall_soundscape:\nN/A\n\nnon_diegetic_music:\nN/A")
    return prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Reference directory or PNG with a matching WAV")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", type=Path, help="Render a saved plan JSON offline")
    source.add_argument("--instruction", help="Ask a vision model to plan the shot")
    parser.add_argument("--duration", type=float, help="Target seconds (optional check with --plan)")
    args = parser.parse_args()
    if args.instruction is not None:
        if not args.instruction.strip():
            parser.error("Provide a nonempty instruction")
        if args.duration is None:
            parser.error("--instruction requires --duration")
    count = None
    if args.duration is not None:
        if not math.isfinite(args.duration * 24) or args.duration <= 0:
            parser.error("Duration must be a positive number of seconds")
        count = max(1, math.floor(args.duration * 24 / 17 + 0.5))
    path = args.input.expanduser()
    if path.is_dir():
        image, wav, output = sources(path)
    elif path.suffix == ".png":
        image, wav, output = sources(path.parent if path.name == "ref_image.png" else path.with_suffix(".json"))
        if image != path.parent.resolve() / path.name:
            parser.error("Use the containing folder for ref_image.png or choose another filename")
    else:
        parser.error("Provide a reference directory or a PNG file")
    for file in (image, wav):
        if not file.is_file():
            parser.error(f"Missing {file}")
    if output.exists():
        parser.error(f"Already exists: {output}. Move it or choose a new folder before generating.")
    try:
        if args.plan is not None:
            plan = parse_plan(args.plan.expanduser().read_text(encoding="utf-8-sig"))
        else:
            print(f"{count} chunks, {count * 17 / 24:.3f} seconds. Sending the image and instruction only.")
            plan = request_plan(image, args.instruction.strip(), count)
        prompts = render(plan, args.instruction or "", count)
    except HTTPError as exc:
        parser.error(f"Chat Completions request failed (HTTP {exc.code})")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except (KeyError, IndexError, TypeError, AttributeError):
        parser.error("Invalid shot plan. Expected a JSON object matching docs/chunkwise-system.txt.")
    with output.open("x", encoding="utf-8") as f:
        json.dump(prompts, f, ensure_ascii=False, indent=2)
    print("Dialogue:", plan["script"] or "(silent)")
    print(f"Saved {len(prompts)} chunks ({len(prompts) * 17 / 24:.3f} seconds) to {output}")


if __name__ == "__main__":
    main()
