#!/usr/bin/env bash
set -euo pipefail

ROOT=<PROJECT_ROOT>
REPO=meta-models/Muse-Glimmer-1.5-30B-GGUF
REV=916bf4e6737f6e99751310a7d4c569f21da516aa
DEST="$ROOT/models/gguf-official"

mkdir -p "$DEST"
hf download "$REPO" \
  --revision "$REV" \
  --local-dir "$DEST" \
  --max-workers 8 \
  --format quiet

hf cache verify "$REPO" \
  --revision "$REV" \
  --local-dir "$DEST" \
  --fail-on-missing-files \
  --format json

printf 'repository=%s\nrevision=%s\n' "$REPO" "$REV"
find "$DEST" -maxdepth 1 -type f -print0 | sort -z | xargs -0 stat -f '%N %z bytes'
printf 'GGUF download and verification: PASS\n'
