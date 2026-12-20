#!/usr/bin/env python3
"""Send frozen smoke, parity, and vision requests to a local llama-server."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def post(port: int, payload: dict[str, object]) -> dict[str, object]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.loads(response.read())


def save(output: Path, name: str, payload: dict[str, object], response: dict[str, object]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{name}.request.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / f"{name}.response.json").write_text(json.dumps(response, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    choice = response["choices"][0]
    message = choice["message"]
    print(json.dumps({
        "name": name,
        "finish_reason": choice.get("finish_reason"),
        "content": message.get("content"),
        "timings": response.get("timings"),
        "usage": response.get("usage"),
    }, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", choices=("plain", "draft"), required=True)
    parser.add_argument("--vision", action="store_true")
    args = parser.parse_args()

    common: dict[str, object] = {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "seed": 20261220,
        "cache_prompt": True,
        "timings_per_token": True,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    smoke = {
        **common,
        "messages": [{"role": "user", "content": "Reply with any short ready message."}],
        "max_tokens": 32,
    }
    save(args.output_dir, f"{args.prefix}-smoke", smoke, post(args.port, smoke))

    parity = json.loads((ROOT / "eval" / "data" / "heldout" / "dflash_parity.json").read_text(encoding="utf-8"))
    coding = {
        **common,
        "messages": [{"role": "user", "content": parity["prompt"]}],
        "max_tokens": parity["max_tokens"],
    }
    save(args.output_dir, f"{args.prefix}-coding", coding, post(args.port, coding))

    if args.vision:
        image_path = ROOT / "eval" / "data" / "heldout" / "images" / "held-00-text.png"
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        vision = {
            **common,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Read the code in this image. Return only the code."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
                ],
            }],
            "max_tokens": 64,
        }
        save(args.output_dir, f"{args.prefix}-vision", vision, post(args.port, vision))


if __name__ == "__main__":
    main()
