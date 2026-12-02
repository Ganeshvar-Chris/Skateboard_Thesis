#!/usr/bin/env bash
# Run the selected Stage 1 checkpoint once and render fixed-camera trajectory views.
#
# Default run: 36 seconds with termination checks disabled, a fixed overhead
# camera, and seven contact-qualified timeline snapshots at six-second intervals.
# This creates the cached rollout:
#   tools/stage1_trajectory_figure.sh
#
# Exact same rollout from another angle:
#   tools/stage1_trajectory_figure.sh \
#     --view-name oblique_left --azimuth 135 --elevation -35
#
# Regenerate the physical rollout instead of reusing the cache:
#   tools/stage1_trajectory_figure.sh --force-rollout
#
# Use the task's standard termination conditions instead:
#   tools/stage1_trajectory_figure.sh --no-continue-after-termination

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-k1-mjlab}"
CONTAINER_NAME="k1-skate-trajectory"
CHECKPOINT_REL="logs/rsl_rl/k1_skate/2026-04-26_17-22-19/model_20000.pt"
OUTPUT_REL="${OUTPUT_REL:-outputs/stage1_trajectory}"

docker stop "$CONTAINER_NAME" >/dev/null 2>&1 || true

docker run --rm --runtime=nvidia --gpus all \
  --name "$CONTAINER_NAME" \
  -v "$PROJECT_DIR:/workspace" \
  -v k1-skate-trajectory-cache:/tmp/k1-trajectory-cache \
  -w /app \
  -e MUJOCO_GL=egl \
  -e WANDB_MODE=disabled \
  -e XDG_CACHE_HOME=/tmp/k1-trajectory-cache \
  -e TRAJECTORY_OUTPUT_UID="$(id -u)" \
  -e TRAJECTORY_OUTPUT_GID="$(id -g)" \
  -e TRAJECTORY_CHECKPOINT_PATH="/workspace/$CHECKPOINT_REL" \
  -e TRAJECTORY_OUTPUT_PATH="/workspace/$OUTPUT_REL" \
  "$IMAGE" \
  bash -lc '
    status=0
    /app/.venv/bin/python /workspace/tools/capture_stage1_trajectory.py \
      --checkpoint "$TRAJECTORY_CHECKPOINT_PATH" \
      --output-dir "$TRAJECTORY_OUTPUT_PATH" \
      "$@" || status=$?
    if [[ -d "$TRAJECTORY_OUTPUT_PATH" ]]; then
      chown -R "$TRAJECTORY_OUTPUT_UID:$TRAJECTORY_OUTPUT_GID" \
        "$TRAJECTORY_OUTPUT_PATH"
    fi
    exit "$status"
  ' trajectory-capture "$@"
