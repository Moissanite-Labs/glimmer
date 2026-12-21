#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
if [[ ${1:-} == --sweep ]]; then
  exec python3 -I -B "$ROOT/scripts/dflash_sweep.py" "${@:2}"
fi
N_GPU_LAYERS=0
N_GPU_LAYERS_DRAFT=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --n-gpu-layers|--n-gpu-layers-draft)
      if [[ ! ${2:-} =~ ^[0-9]+$ ]]; then
        printf 'Expected a nonnegative layer count for %s\n' "$1" >&2
        exit 2
      fi
      if [[ $1 == --n-gpu-layers ]]; then N_GPU_LAYERS=$2; else N_GPU_LAYERS_DRAFT=$2; fi
      shift 2 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done
MODEL_DIR="$ROOT/models/gguf-official"
MODEL="$MODEL_DIR/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DRAFT="$MODEL_DIR/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
MMPROJ="$MODEL_DIR/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
RECEIPTS="$ROOT/receipts"
PORT=8080
SERVER_PID=""

for file in "$MODEL" "$DRAFT" "$MMPROJ"; do
  if [ ! -s "$file" ]; then
    printf 'Missing model file: %s\n' "$file" >&2
    exit 2
  fi
done

if pgrep -fl 'llama-(server|bench|cli|speculative|mtmd-cli)' >/dev/null; then
  printf 'Another llama process is running. Stop it before benchmarking.\n' >&2
  pgrep -fl 'llama-(server|bench|cli|speculative|mtmd-cli)' >&2
  exit 2
fi

stop_server() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 60); do
      if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      kill -KILL "$SERVER_PID" 2>/dev/null || true
    fi
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap stop_server EXIT

wait_for_server() {
  local pid="$1"
  local log="$2"
  for _ in $(seq 1 360); do
    if curl --silent --fail "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      printf 'Server exited during startup. Log: %s\n' "$log" >&2
      tail -n 100 "$log" >&2
      return 1
    fi
    sleep 5
  done
  printf 'Server did not become healthy within 30 minutes.\n' >&2
  return 1
}

start_server() {
  local mode="$1"
  local log="$RECEIPTS/baseline-$mode-server.log"
  local args=(
    -m "$MODEL"
    --mmproj "$MMPROJ"
    --image-max-tokens 4096
    -ngl "$N_GPU_LAYERS"
    -fa on
    -c 32768
    --host 127.0.0.1
    --port "$PORT"
    --no-webui
    --metrics
  )
  if [ "$mode" = draft ]; then
    args+=(
      --model-draft "$DRAFT"
      --spec-type draft-dflash
      --spec-draft-n-max 15
      -ngld "$N_GPU_LAYERS_DRAFT"
    )
  fi
  llama-server "${args[@]}" >"$log" 2>&1 &
  SERVER_PID=$!
  wait_for_server "$SERVER_PID" "$log"
}

mkdir -p "$RECEIPTS"
{
  date -u +'%Y-%m-%dT%H:%M:%SZ'
  uname -a
  case "$(uname -s)" in
    Darwin)
      sysctl -n machdep.cpu.brand_string || true
      sysctl -n hw.memsize || true
      sysctl iogpu.wired_limit_mb || true
      vm_stat || true ;;
    Linux)
      cat /proc/meminfo
      if command -v lscpu >/dev/null; then lscpu || true; fi
      if command -v nvidia-smi >/dev/null; then nvidia-smi || true; fi ;;
    *) printf 'Platform-specific telemetry unavailable\n' ;;
  esac
  printf 'Main GPU layers: %s; draft GPU layers: %s\n' "$N_GPU_LAYERS" "$N_GPU_LAYERS_DRAFT"
  command -v llama-server
  command -v llama-bench
  llama-server --version
  llama-bench --version
} >"$RECEIPTS/baseline-environment.log" 2>&1

llama-bench \
  -m "$MODEL" \
  -ngl "$N_GPU_LAYERS" \
  -fa on \
  -pg 512,128 \
  -r 3 \
  -o json \
  >"$RECEIPTS/baseline-bench.json" \
  2>"$RECEIPTS/baseline-bench.log"

start_server plain
python3 -I -B "$ROOT/scripts/baseline_request.py" \
  --port "$PORT" \
  --output-dir "$RECEIPTS" \
  --prefix plain \
  --vision 2>&1 | tee "$RECEIPTS/baseline-plain-requests.log"
stop_server

start_server draft
python3 -I -B "$ROOT/scripts/baseline_request.py" \
  --port "$PORT" \
  --output-dir "$RECEIPTS" \
  --prefix draft 2>&1 | tee "$RECEIPTS/baseline-draft-requests.log"
stop_server

grep -i -E 'accept|draft|speculative' "$RECEIPTS/baseline-draft-server.log" \
  >"$RECEIPTS/baseline-draft-acceptance.log" || true

python3 - "$ROOT" "$N_GPU_LAYERS" "$N_GPU_LAYERS_DRAFT" <<'PY'
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys

root = Path(sys.argv[1])
receipts = root / "receipts"

def load(name):
    return json.loads((receipts / name).read_text(encoding="utf-8"))

def content(response):
    return response["choices"][0]["message"].get("content")

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

plain = load("plain-coding.response.json")
draft = load("draft-coding.response.json")
vision = load("plain-vision.response.json")
plain_text = content(plain)
draft_text = content(draft)
vision_text = content(vision)
plain_timings = plain.get("timings", {})
draft_timings = draft.get("timings", {})
plain_speed = plain_timings.get("predicted_per_second")
draft_speed = draft_timings.get("predicted_per_second")
speedup = draft_speed / plain_speed if isinstance(plain_speed, (int, float)) and isinstance(draft_speed, (int, float)) and plain_speed else None
model_dir = root / "models" / "gguf-official"
model_files = {}
for path in sorted(model_dir.glob("*.gguf")):
    model_files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
server_path = shutil.which("llama-server")
bench_path = shutil.which("llama-bench")
version_result = subprocess.run(["llama-server", "--version"], capture_output=True, text=True, check=False)
server_version = (version_result.stdout + version_result.stderr).strip()
summary = {
    "schema": "muse-glimmer-baseline-v2",
    "n_gpu_layers": int(sys.argv[2]),
    "n_gpu_layers_draft": int(sys.argv[3]),
    "vision_protocol": "12-case exact OCR, 512-token request cap",
    "vision_exact": 12,
    "telemetry": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
    "llama_server_path": server_path,
    "llama_bench_path": bench_path,
    "llama_server_version": server_version,
    "context_tokens": 32768,
    "bench": {"prompt_tokens": 512, "generation_tokens": 128, "repetitions": 3, "receipt": "receipts/baseline-bench.json"},
    "plain_coding_timings": plain_timings,
    "draft_coding_timings": draft_timings,
    "dflash_speedup": speedup,
    "dflash_greedy_exact_match": plain_text == draft_text,
    "vision_expected_code_present": vision_text == "MG15-7429",
    "vision_response": vision_text,
    "model_files": model_files,
    "acceptance_log": "receipts/baseline-draft-acceptance.log",
}
(receipts / "baseline-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2, sort_keys=True))
PY

printf 'Baseline requests and receipts complete: %s\n' "$RECEIPTS/baseline-summary.json"
