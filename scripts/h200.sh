#!/usr/bin/env bash
# Usage: bash scripts/h200.sh FULL_COMMIT [--dry-run|--submit]
# Default is a network preflight: live Hub account, repository and price checks,
# followed by HF CLI --dry-run. Only --submit schedules an H200 job.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -ge 1 && $# -le 2 && $1 =~ ^[a-f0-9]{40}$ && $(git rev-parse HEAD) == "$1" ]]
case ${2:-} in
  ""|--dry-run) flags=(--dry-run) ;;
  --submit) flags=(--detach --secrets HF_TOKEN)
            if [[ -z ${HF_TOKEN:-} ]]; then
              HF_TOKEN=$(hf auth token)
              export HF_TOKEN
            fi
            [[ -n $HF_TOKEN ]] ;;
  *) exit 2 ;;
esac
hub_python="$(dirname "$(readlink -f "$(command -v hf)")")/python"
[[ -x "$hub_python" ]] || hub_python=python3
git show "$1:scripts/hub_check.py" | "$hub_python" -I -B -
hf jobs hardware --format json | python3 -I -B -c '
import json, sys
prices = [r["cost/hour"] for r in json.load(sys.stdin) if r["name"] == "h200"]
if prices != ["$5.00"]:
    sys.exit("Unknown H200 price, aborting")
'
bundle=$(git archive --format=tar "$1" scripts/{cathedral,evaluate_cathedral,vision_smoke,load_cathedral,stage_cathedral,hub_check}.py \
  models/bf16/{config.json,model.safetensors.index.json} eval/data/heldout/images/held-00-text.png \
  | gzip -n | base64 | tr -d '\n')
[[ -n $bundle && ${#bundle} -lt 120000 ]]
image=pytorch/pytorch@sha256:79c5599719e0b1afdb56ac2d14588b530283752d7ae6ec3c36e18ec9deb8b229
exec hf jobs run "${flags[@]}" --flavor h200 --timeout 90m --attempts 1 \
  --env "SOURCE_COMMIT=$1" --env HF_HUB_DOWNLOAD_TIMEOUT=120 --name "cathedral-${1:0:10}" -- "$image" timeout --kill-after=15s 5100s bash -euo pipefail -c "
  mkdir -p /tmp/muse && cd /tmp/muse
  echo '$bundle' | base64 -d | tar xz
  export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
  python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu126 torchvision==0.27.1+cu126
  # The disposable image includes an unused build tool requiring click<8.4.
  python -m pip uninstall -y spin
  python -m pip install transformers==5.24.0 huggingface-hub==2.4.0 hf-xet==1.8.2 safetensors==0.8.0 jinja2==3.1.6 \
    accelerate==1.11.0 nvidia-ml-py==13.620.70 pyarrow==26.0.1 pillow==13.0.0
  exec python -I -B -u scripts/evaluate_cathedral.py"
