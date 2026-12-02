#!/usr/bin/env bash
# Resident NF4 QLoRA. Settings come from configs/<study>.yaml.
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ $# -lt 1 ]]; then
  echo "usage: $0 <study>  (must match configs/<study>.yaml)" >&2
  exit 1
fi
export SOUP_STUDY="$1"
if [[ ! -f "configs/${SOUP_STUDY}.yaml" ]]; then
  echo "missing configs/${SOUP_STUDY}.yaml" >&2
  exit 1
fi
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "Set HF_TOKEN in .env (see .env.example)" >&2
  exit 1
fi
# Same caps as src/limit_threads.py. soup train is a separate process, so the
# Python import never reaches it. A pre-set value (or .env) still wins.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
eval "$(uv run python src/load_config.py env resident)"
mkdir -p data "$RESULTS_DIR"

uv run python src/load_config.py ensure-data
uv run python src/load_config.py drop-overlong

echo "== Doctor =="
uv run soup doctor

soup_cfg="$(mktemp)"
trap 'rm -f "$soup_cfg"' EXIT
uv run python src/load_config.py write-soup resident --out "$soup_cfg"

echo "== Resident run (GPU ${CUDA_VISIBLE_DEVICES}) =="
uv run soup train --config "$soup_cfg" --yes ${TRUST_REMOTE_CODE:+--trust-remote-code} \
  2>&1 | tee "$ARM_LOG"

echo "== Resident eval =="
uv run python src/eval_benchmark.py --arm resident

echo "== Resident done =="
