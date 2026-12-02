#!/usr/bin/env bash
# Launch a saved skate policy in the validated MuJoCo + viser sim2sim viewer.
#
# Usage:
#   tools/skate_sim2sim.sh                         # latest run, latest ckpt
#   tools/skate_sim2sim.sh 2026-04-26_17-22-19 20000
#   tools/skate_sim2sim.sh logs/rsl_rl/k1_skate/<run> latest
#
# Env:
#   VISER_PORT=8081
#   NUM_ENVS=1

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_BASE="$PROJECT_DIR/logs/rsl_rl/k1_skate"
IMAGE="${IMAGE:-k1-mjlab}"
VISER_PORT="${VISER_PORT:-8081}"
NUM_ENVS="${NUM_ENVS:-1}"

resolve_run() {
  local arg="${1:-latest}"
  if [[ "$arg" == "latest" ]]; then
    ls -1d "$LOG_BASE"/20* 2>/dev/null | sort | tail -1
    return
  fi
  if [[ -d "$arg" ]]; then
    realpath "$arg"
    return
  fi
  if [[ -d "$LOG_BASE/$arg" ]]; then
    realpath "$LOG_BASE/$arg"
    return
  fi
  echo "Run not found: $arg" >&2
  exit 1
}

latest_checkpoint() {
  local run_dir="$1"
  ls -1 "$run_dir"/model_*.pt 2>/dev/null \
    | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' \
    | sort -n | tail -1 | awk '{print $2}'
}

run_arg="${1:-latest}"
ckpt_arg="${2:-latest}"
run_dir="$(resolve_run "$run_arg")"

if [[ "$ckpt_arg" == "latest" ]]; then
  ckpt="$(latest_checkpoint "$run_dir")"
elif [[ "$ckpt_arg" =~ ^[0-9]+$ ]]; then
  ckpt="$run_dir/model_${ckpt_arg}.pt"
else
  ckpt="$run_dir/$ckpt_arg"
fi

if [[ ! -f "$ckpt" ]]; then
  echo "Checkpoint not found: $ckpt" >&2
  exit 1
fi

run_name="$(basename "$run_dir")"
ckpt_name="$(basename "$ckpt")"
container_ckpt="/app/logs/rsl_rl/k1_skate/$run_name/$ckpt_name"

echo "Skate sim2sim viewer"
echo "  run        : $run_name"
echo "  checkpoint : $ckpt_name"
echo "  url        : http://localhost:${VISER_PORT}"
echo

docker stop k1-skate-play >/dev/null 2>&1 || true
docker run --rm --runtime=nvidia --gpus all \
  --name k1-skate-play \
  -p "${VISER_PORT}:8080" \
  -v "$PROJECT_DIR/logs":/app/logs \
  -e WANDB_MODE=disabled \
  "$IMAGE" \
  uv run play Mjlab-Skate-Flat-Booster-K1 \
  --checkpoint-file "$container_ckpt" \
  --viewer viser \
  --num-envs "$NUM_ENVS"
