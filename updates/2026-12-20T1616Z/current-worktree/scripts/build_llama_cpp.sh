#!/usr/bin/env bash
set -euo pipefail

ROOT=<PROJECT_ROOT>
SRC="$ROOT/llama.cpp"
COMMIT=${1:-cd2112da81ab533ee19315bb1dc94c128f368a44}

if [ ! -d "$SRC/.git" ]; then
  mkdir -p "$SRC"
  git -C "$SRC" init
  git -C "$SRC" remote add origin https://github.com/ggml-org/llama.cpp.git
fi
git -C "$SRC" fetch --depth 1 origin "$COMMIT"
git -C "$SRC" checkout --detach "$COMMIT"

ACTUAL=$(git -C "$SRC" rev-parse HEAD)
if [ "$ACTUAL" != "$COMMIT" ]; then
  printf 'Expected commit %s, got %s\n' "$COMMIT" "$ACTUAL" >&2
  exit 2
fi

grep -R -q 'inkling2' "$SRC/src" "$SRC/include"
grep -R -q 'muse-glimmer-1.5' "$SRC/src" "$SRC/tools/mtmd"

cmake -S "$SRC" -B "$SRC/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build "$SRC/build" --config Release -j 10 --target \
  llama-server llama-bench llama-cli llama-mtmd-cli llama-speculative

{
  printf 'commit=%s\n' "$ACTUAL"
  printf 'server=%s\n' "$SRC/build/bin/llama-server"
  printf 'bench=%s\n' "$SRC/build/bin/llama-bench"
  "$SRC/build/bin/llama-server" --version
  "$SRC/build/bin/llama-bench" --version
} 2>&1 | tee "$ROOT/receipts/llama-cpp-build-version.log"
