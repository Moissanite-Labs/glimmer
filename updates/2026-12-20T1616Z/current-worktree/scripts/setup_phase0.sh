#!/usr/bin/env bash
set -euo pipefail

ROOT=<PROJECT_ROOT>
VENV=<HOME>/.venv-muse-glimmer
MLX_VLM_COMMIT=fe418e09cfbade5e3629ef0c4b3961571c6c8ebf
SILIQUANT_COMMIT=016bb3bc4645019b4ada8e19ed3ce3a0ec8b88ef

mkdir -p "$ROOT"/{models,quant,eval,receipts}
cd "$ROOT"

if [ ! -x "$VENV/bin/python" ]; then
  uv venv "$VENV" --python 3.12
fi

uv pip install --python "$VENV/bin/python" -U \
  pip setuptools wheel \
  mlx safetensors numpy torch transformers huggingface_hub

uv pip install --python "$VENV/bin/python" \
  "git+https://github.com/Neywa-Labs/mlx-vlm.git@$MLX_VLM_COMMIT"

if [ ! -d "$ROOT/siliquant/.git" ]; then
  git clone https://github.com/Moissanite-Labs/siliquant.git "$ROOT/siliquant"
fi
git -C "$ROOT/siliquant" checkout "$SILIQUANT_COMMIT"

uv pip install --python "$VENV/bin/python" \
  --no-build-isolation --no-deps -e "$ROOT/siliquant"

"$VENV/bin/python" -I -B -c \
  'import mlx, mlx_vlm, safetensors, numpy, torch, transformers, huggingface_hub, siliquant; print("imports: PASS"); print("mlx", mlx.__version__ if hasattr(mlx, "__version__") else "unknown"); print("torch", torch.__version__); print("transformers", transformers.__version__); print("huggingface_hub", huggingface_hub.__version__)'

make -C "$ROOT/siliquant" test-3mode

printf 'mlx_vlm_commit=%s\n' "$MLX_VLM_COMMIT"
printf 'siliquant_commit=%s\n' "$(git -C "$ROOT/siliquant" rev-parse HEAD)"
printf 'phase0 environment: PASS\n'
