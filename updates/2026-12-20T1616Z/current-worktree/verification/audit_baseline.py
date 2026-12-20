#!/usr/bin/env python3
"""Recompute the saved local baseline checks from the frozen inputs."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CODE = "MG15-7429"
EXPECTED_BENCH = [(512, 0), (0, 128), (512, 128)]


class AuditError(Exception):
    """The saved evidence is inconsistent or incomplete."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_entry(manifest: dict, path: str) -> dict:
    matches = [item for item in manifest["files"] if item["path"] == path]
    require(len(matches) == 1, f"manifest entry count for {path} is not one")
    return matches[0]


def load_data(root: Path) -> dict:
    receipts = root / "receipts"
    parity_path = root / "eval/data/heldout/dflash_parity.json"
    parity_bytes = parity_path.read_bytes()
    model_dir = root / "models/gguf-official"
    model_sizes = {
        path.name: path.stat().st_size
        for path in sorted(model_dir.glob("*.gguf"))
    }
    return {
        "manifest": load_json(root / "prereg_muse_glimmer_15_m1max.json"),
        "summary": load_json(receipts / "baseline-summary.json"),
        "bench": load_json(receipts / "baseline-bench.json"),
        "parity_bytes": parity_bytes,
        "parity": json.loads(parity_bytes),
        "plain_request": load_json(receipts / "plain-coding.request.json"),
        "draft_request": load_json(receipts / "draft-coding.request.json"),
        "plain_response": load_json(receipts / "plain-coding.response.json"),
        "draft_response": load_json(receipts / "draft-coding.response.json"),
        "vision_request": load_json(receipts / "plain-vision.request.json"),
        "vision_response": load_json(receipts / "plain-vision.response.json"),
        "model_sizes": model_sizes,
    }


def message_content(response: dict) -> str:
    content = response["choices"][0]["message"].get("content")
    require(isinstance(content, str), "message content is not a string")
    return content


def vision_image_bytes(request: dict) -> bytes:
    parts = request["messages"][0]["content"]
    images = [part for part in parts if part.get("type") == "image_url"]
    require(len(images) == 1, "vision request does not contain one image")
    url = images[0]["image_url"]["url"]
    prefix = "data:image/png;base64,"
    require(url.startswith(prefix), "vision image is not a pinned PNG data URL")
    return base64.b64decode(url[len(prefix):], validate=True)


def evaluate(data: dict) -> dict:
    manifest = data["manifest"]
    summary = data["summary"]
    parity = data["parity"]
    parity_entry = manifest_entry(manifest, "eval/data/heldout/dflash_parity.json")
    require(len(data["parity_bytes"]) == parity_entry["bytes"], "parity file size changed")
    require(sha256(data["parity_bytes"]) == parity_entry["sha256"], "parity file hash changed")
    require(parity == json.loads(data["parity_bytes"]), "parsed parity data changed")
    require(parity["required_prefix_match"] is True, "frozen prefix rule changed")

    plain_request = data["plain_request"]
    draft_request = data["draft_request"]
    require(plain_request == draft_request, "coding arms received different requests")
    expected_messages = [{"role": "user", "content": parity["prompt"]}]
    for request in (plain_request, draft_request):
        require(request["messages"] == expected_messages, "coding prompt changed")
        require(request["max_tokens"] == parity["max_tokens"], "coding token cap changed")
        require(request["temperature"] == parity["temperature"], "coding temperature changed")
        require(request["seed"] == manifest["random_seed"], "coding seed changed")

    plain_response = data["plain_response"]
    draft_response = data["draft_response"]
    plain_text = message_content(plain_response)
    draft_text = message_content(draft_response)
    require(bool(plain_text), "plain coding output is empty")
    exact_match = plain_text == draft_text
    prefix_match = draft_text.startswith(plain_text)
    plain_speed = plain_response["timings"]["predicted_per_second"]
    draft_speed = draft_response["timings"]["predicted_per_second"]
    require(
        isinstance(plain_speed, (int, float))
        and isinstance(draft_speed, (int, float))
        and math.isfinite(plain_speed)
        and math.isfinite(draft_speed)
        and plain_speed > 0
        and draft_speed > 0,
        "coding timings are invalid",
    )
    speedup = draft_speed / plain_speed
    speedup_target_met = speedup >= parity["minimum_speedup"]
    dflash_target_met = prefix_match and speedup_target_met
    require(summary["dflash_greedy_exact_match"] == exact_match, "summary exact-match flag changed")
    require(
        math.isclose(summary["dflash_speedup"], speedup, rel_tol=0.0, abs_tol=1e-12),
        "summary speedup does not match the saved timings",
    )

    vision_request = data["vision_request"]
    vision_response = data["vision_response"]
    image_bytes = vision_image_bytes(vision_request)
    image_entry = manifest_entry(manifest, "eval/data/heldout/images/held-00-text.png")
    require(len(image_bytes) == image_entry["bytes"], "vision image size changed")
    require(sha256(image_bytes) == image_entry["sha256"], "vision image hash changed")
    vision_message = vision_response["choices"][0]["message"]
    vision_content = vision_message.get("content")
    reasoning = vision_message.get("reasoning_content")
    require(isinstance(vision_content, str), "vision content is not a string")
    require(isinstance(reasoning, str), "vision reasoning is not a string")
    vision_content_pass = EXPECTED_CODE in vision_content
    vision_reasoning_observed = EXPECTED_CODE in reasoning
    vision_finish = vision_response["choices"][0]["finish_reason"]
    vision_predicted_n = vision_response["timings"]["predicted_n"]
    vision_truncated = vision_finish == "length" and vision_predicted_n == vision_request["max_tokens"]
    require(
        summary["vision_expected_code_present"] == vision_content_pass,
        "summary vision flag does not match the saved content",
    )

    bench = data["bench"]
    bench_pairs = [(item["n_prompt"], item["n_gen"]) for item in bench]
    require(bench_pairs == EXPECTED_BENCH, "bench entries changed")
    require(
        all(len(item["samples_ts"]) == 3 for item in bench),
        "bench does not contain three samples per entry",
    )
    require(summary["bench"]["repetitions"] == 3, "summary bench repetition count changed")

    expected_server = (ROOT / "llama.cpp/build/bin/llama-server").resolve()
    expected_bench = (ROOT / "llama.cpp/build/bin/llama-bench").resolve()
    require(
        Path(summary["llama_server_path"]).samefile(expected_server),
        "server binary path changed",
    )
    require(
        Path(summary["llama_bench_path"]).samefile(expected_bench),
        "bench binary path changed",
    )
    require("cd2112d" in summary["llama_server_version"], "local server commit is missing")
    require(
        summary["telemetry"] == manifest["publish_gates"]["G6_telemetry_tag"],
        "telemetry label changed",
    )
    require(set(summary["model_files"]) == set(data["model_sizes"]), "model file set changed")
    for name, size in data["model_sizes"].items():
        receipt = summary["model_files"][name]
        require(receipt["bytes"] == size, f"model size changed for {name}")
        require(len(receipt["sha256"]) == 64, f"model hash is malformed for {name}")

    targets_met = dflash_target_met and vision_content_pass
    return {
        "schema": "muse-glimmer-baseline-audit-v1",
        "status": "COMPLETE_TARGETS_MET" if targets_met else "COMPLETE_TARGETS_NOT_MET",
        "evidence_class": "sampled_local_anchor",
        "scope": "one uncontrolled local baseline; final G3 and G5 quant evaluations were not run",
        "coding_exact_match": exact_match,
        "coding_prefix_match": prefix_match,
        "dflash_speedup": speedup,
        "dflash_minimum_speedup": parity["minimum_speedup"],
        "dflash_speedup_target_met": speedup_target_met,
        "dflash_baseline_target_met": dflash_target_met,
        "vision_expected_code_in_content": vision_content_pass,
        "vision_expected_code_in_reasoning": vision_reasoning_observed,
        "vision_finish_reason": vision_finish,
        "vision_predicted_tokens": vision_predicted_n,
        "vision_token_cap": vision_request["max_tokens"],
        "vision_truncated_at_cap": vision_truncated,
        "bench_entries": len(bench),
        "bench_samples_per_entry": 3,
        "model_sha256_recomputed_by_this_audit": False,
        "final_publish_gates": "NOT_RUN",
    }


def negative_controls(data: dict) -> list[dict]:
    controls = []

    def reject(name: str, mutate) -> None:
        altered = copy.deepcopy(data)
        mutate(altered)
        try:
            evaluate(altered)
        except AuditError:
            controls.append({"name": name, "rejected": True})
            return
        raise AuditError(f"negative control was accepted: {name}")

    def change_draft_output(item: dict) -> None:
        item["draft_response"]["choices"][0]["message"]["content"] += "changed"

    def change_speedup_receipt(item: dict) -> None:
        item["summary"]["dflash_speedup"] += 1.0

    def change_vision_receipt(item: dict) -> None:
        item["summary"]["vision_expected_code_present"] = True

    def change_parity_threshold(item: dict) -> None:
        raw = item["parity_bytes"].replace(b'"minimum_speedup": 1.8', b'"minimum_speedup": 1.0')
        require(raw != item["parity_bytes"], "parity control did not mutate the bytes")
        item["parity_bytes"] = raw
        item["parity"] = json.loads(raw)

    def change_vision_image(item: dict) -> None:
        request = item["vision_request"]
        parts = request["messages"][0]["content"]
        image = next(part for part in parts if part.get("type") == "image_url")
        url = image["image_url"]["url"]
        prefix = "data:image/png;base64,"
        raw = bytearray(base64.b64decode(url[len(prefix):], validate=True))
        raw[-1] ^= 1
        image["image_url"]["url"] = prefix + base64.b64encode(raw).decode("ascii")

    def remove_bench_sample(item: dict) -> None:
        item["bench"][0]["samples_ts"].pop()

    def change_binary_path(item: dict) -> None:
        item["summary"]["llama_server_path"] = "/opt/homebrew/bin/llama-server"

    reject("draft_output_changed", change_draft_output)
    reject("speedup_receipt_changed", change_speedup_receipt)
    reject("vision_receipt_changed", change_vision_receipt)
    reject("parity_threshold_changed", change_parity_threshold)
    reject("vision_image_changed", change_vision_image)
    reject("bench_sample_removed", remove_bench_sample)
    reject("binary_path_changed", change_binary_path)
    return controls


def main() -> None:
    data = load_data(ROOT)
    result = evaluate(data)
    result["negative_controls"] = negative_controls(data)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
