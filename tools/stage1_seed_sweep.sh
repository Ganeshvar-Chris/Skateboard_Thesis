#!/usr/bin/env bash
# Compare deterministic Stage 1 rollouts and save every raw state trajectory.

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-k1-mjlab}"
CONTAINER_NAME="k1-skate-seed-sweep"
CHECKPOINT_REL="logs/rsl_rl/k1_skate/2026-04-26_17-22-19/model_20000.pt"
OUTPUT_REL="${OUTPUT_REL:-outputs/stage1_seed_sweep}"

if [[ $# -eq 0 ]]; then
  set -- 0 1 2 3 4 42
fi

docker stop "$CONTAINER_NAME" >/dev/null 2>&1 || true

docker run --rm --runtime=nvidia --gpus all \
  --name "$CONTAINER_NAME" \
  -v "$PROJECT_DIR:/workspace" \
  -v k1-skate-trajectory-cache:/tmp/k1-trajectory-cache \
  -w /app \
  -e MUJOCO_GL=egl \
  -e WANDB_MODE=disabled \
  -e XDG_CACHE_HOME=/tmp/k1-trajectory-cache \
  -e SWEEP_OUTPUT_UID="$(id -u)" \
  -e SWEEP_OUTPUT_GID="$(id -g)" \
  -e SWEEP_CHECKPOINT_PATH="/workspace/$CHECKPOINT_REL" \
  -e SWEEP_OUTPUT_PATH="/workspace/$OUTPUT_REL" \
  "$IMAGE" \
  bash -lc '
    status=0
    /app/.venv/bin/python /workspace/tools/sweep_stage1_trajectory_seeds.py \
      --checkpoint "$SWEEP_CHECKPOINT_PATH" \
      --output-root "$SWEEP_OUTPUT_PATH" \
      "$@" || status=$?
    if [[ -d "$SWEEP_OUTPUT_PATH" ]]; then
      chown -R "$SWEEP_OUTPUT_UID:$SWEEP_OUTPUT_GID" "$SWEEP_OUTPUT_PATH"
    fi
    exit "$status"
  ' seed-sweep "$@"
