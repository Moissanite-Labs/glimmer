"""Measure cap sensitivity on the frozen coding prompt using fresh servers."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from baseline_request import post

CAPS = (0, 15, 8, 6, 4)
MODEL = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
PARITY = json.loads((ROOT / "eval/data/heldout/dflash_parity.json").read_text())


def command(cap, port, n_gpu_layers=0, n_gpu_layers_draft=0):
    folder = ROOT / "models/gguf-official"
    args = ["llama-server", "-m", str(folder / MODEL), "--mmproj",
            str(folder / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"), "--image-max-tokens",
            "4096", "-ngl", str(n_gpu_layers), "-fa", "on", "-c", "32768", "--host",
            "127.0.0.1", "--port", str(port), "--no-webui", "--metrics"]
    if cap:
        args += ["--model-draft", str(folder / ("dflash-" + MODEL)), "--spec-type",
                 "draft-dflash", "--spec-draft-n-max", str(cap), "-ngld", str(n_gpu_layers_draft)]
    return args


@contextmanager
def server(cap, port, log, n_gpu_layers=0, n_gpu_layers_draft=0):
    with log.open("x") as handle:
        proc = subprocess.Popen(command(cap, port, n_gpu_layers, n_gpu_layers_draft), stdout=handle, stderr=subprocess.STDOUT)
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f"server failed, see {log}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if json.load(r).get("status") == "ok":
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("server readiness")
            if cap and f"n_max={cap}," not in log.read_text():
                raise RuntimeError("unconfirmed draft cap")
            yield
        finally:
            proc.terminate()
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def observe(response, cap):
    choice, = response["choices"]
    msg, timing = choice["message"], response["timings"]
    n, rate = timing["predicted_n"], timing["predicted_per_second"]
    drafted, accepted = timing.get("draft_n", 0), timing.get("draft_n_accepted", 0)
    if cap not in CAPS or any(type(v) is not int for v in (n, drafted, accepted)) or drafted < 0:
        raise ValueError("invalid draft counters")
    if (choice["finish_reason"] != "length" or not msg["content"] or n != PARITY["max_tokens"]
            or not math.isfinite(rate) or rate <= 0 or not 0 <= accepted <= min(n, drafted)
            or bool(cap) != bool(drafted) or drafted > cap * n):
        raise ValueError("invalid generation or timing")
    digest = hashlib.sha256(json.dumps(msg, sort_keys=True).encode()).hexdigest()
    return dict(digest=digest, rate=rate, drafted=drafted, accepted=accepted,
                rejected=drafted - accepted)


def decide(runs):
    if set(runs) != set(CAPS) or any(len(rows) != 3 for rows in runs.values()):
        raise ValueError("incomplete sweep")
    if len({row["digest"] for rows in runs.values() for row in rows}) != 1:
        raise ValueError("greedy message mismatch")
    rates = {cap: median(row["rate"] for row in rows) for cap, rows in runs.items()}
    best = max(CAPS, key=rates.get)
    ratio = rates[best] / rates[0]
    if ratio < PARITY["minimum_speedup"]:
        raise ValueError(f"no qualifying cap, best speedup {ratio}")
    return dict(cap=best, speedup=ratio, median_tps=rates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--n-gpu-layers", type=int, default=0, help="Main model GPU layers (default: CPU)")
    parser.add_argument("--n-gpu-layers-draft", type=int, default=0, help="Draft model GPU layers (default: CPU)")
    args = parser.parse_args()
    if min(args.n_gpu_layers, args.n_gpu_layers_draft) < 0:
        parser.error("GPU layer counts must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    payload = json.loads((ROOT / "receipts/plain-coding.request.json").read_text())
    payload.update(cache_prompt=False, temperature=0, max_tokens=PARITY["max_tokens"])
    runs = {}
    for cap in CAPS:
        with server(cap, args.port, args.output / f"server-{cap}.log",
                    args.n_gpu_layers, args.n_gpu_layers_draft):
            post(args.port, payload)
            rows = [observe(post(args.port, payload), cap) for _ in range(3)]
            runs[cap] = rows
            (args.output / f"cap-{cap}.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(decide(runs)))


if __name__ == "__main__":
    main()
