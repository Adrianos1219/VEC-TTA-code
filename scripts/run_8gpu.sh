#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/run_8gpu.sh benchmark_configs/<model>.json [run.py options]" >&2
  exit 2
fi
config=$1
shift
project_root=$(cd "$(dirname "$0")/.." && pwd)
cd "$project_root"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export PYTHONPATH="$project_root${PYTHONPATH:+:$PYTHONPATH}"
gpu_count=$(awk -F, '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")
run_args=(run.py --config "$config")
[[ -n "${SUBSET_LEN:-}" ]] && run_args+=(--n "$SUBSET_LEN")
[[ -n "${VECTTA_OUTPUT_DIR:-}" ]] && run_args+=(--output-dir "$VECTTA_OUTPUT_DIR")
torchrun --nproc-per-node="$gpu_count" --master-port="${MASTER_PORT:-29555}" \
  "${run_args[@]}" "$@"
