#!/usr/bin/env bash
# Usage: bash scripts/h200.sh FULL_COMMIT [--submit]
# Default to a local HF CLI dry run. No local directories or storage buckets.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -ge 1 && $# -le 2 && $1 =~ ^[a-f0-9]{40}$ && $(git rev-parse HEAD) == "$1" ]]
case ${2:-} in
  "") flags=(--dry-run) ;;
  --submit) flags=(--detach --secrets HF_TOKEN)
            if [[ -z ${HF_TOKEN:-} ]]; then
              HF_TOKEN=$(hf auth token)
              export HF_TOKEN
            fi
            [[ -n $HF_TOKEN ]] ;;
  *) exit 2 ;;
esac
hf jobs hardware --format json | python3 -I -B -c '
import json, sys
prices = [r["cost/hour"] for r in json.load(sys.stdin) if r["name"] == "h200"]
if prices != ["$5.00"]:
    sys.exit("Unknown H200 price, aborting")
'
bundle=$(git archive --format=tar "$1" scripts/{cathedral,evaluate_cathedral,vision_smoke}.py \
  models/bf16/{config.json,model.safetensors.index.json} eval/data/heldout/images/held-00-text.png \
  | gzip -n | base64 | tr -d '\n')
[[ -n $bundle && ${#bundle} -lt 120000 ]]
image=pytorch/pytorch@sha256:b85566342b86d13a67712e9315d40cdc2dad7f8d86df1aff3831f80835edbcca
exec hf jobs run "${flags[@]}" --flavor h200 --timeout 90m --attempts 1 \
  --name "cathedral-${1:0:10}" -- "$image" timeout --kill-after=15s 5100s bash -euo pipefail -c "
  mkdir -p /tmp/muse && cd /tmp/muse
  echo '$bundle' | base64 -d | tar xz
  python -m pip install --disable-pip-version-check --no-cache-dir transformers==5.24.0 \
    accelerate==1.11.0 nvidia-ml-py==13.620.70 pyarrow==26.0.1 pillow==13.0.0
  exec python -I -B -u scripts/evaluate_cathedral.py"
