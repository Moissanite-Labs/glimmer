#!/usr/bin/env bash
set -euo pipefail

ROOT=<PROJECT_ROOT>

download_and_verify() {
  local repo="$1"
  local rev="$2"
  local dest="$3"
  mkdir -p "$dest"
  printf '\n=== Downloading %s at %s ===\n' "$repo" "$rev"
  hf download "$repo" \
    --revision "$rev" \
    --local-dir "$dest" \
    --max-workers 8 \
    --format quiet
  hf cache verify "$repo" \
    --revision "$rev" \
    --local-dir "$dest" \
    --fail-on-missing-files \
    --format json
  printf 'repository=%s\nrevision=%s\n' "$repo" "$rev"
  find "$dest" -maxdepth 1 -type f -print0 | sort -z | xargs -0 stat -f '%N %z bytes'
}

download_and_verify \
  meta-models/Muse-Glimmer-1.5-30B \
  4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa \
  "$ROOT/models/bf16"

download_and_verify \
  meta-models/Muse-Glimmer-1.5-30B-assistant \
  f8417c127ef82fd30337acd210ea2a89c9f9f65c \
  "$ROOT/models/assistant-bf16"

download_and_verify \
  meta-models/Muse-Glimmer-1.5-30B-INT4 \
  a40eef960bfbb0afd41ced4ba1fc168f46d968bf \
  "$ROOT/models/int4"

download_and_verify \
  meta-models/Muse-Glimmer-1.5-30B-INT4-assistant \
  1966a87abdb368b106ae19d1382667ecf6d0b928 \
  "$ROOT/models/assistant-int4"

printf '\nRemaining official downloads and verification: PASS\n'
