#!/usr/bin/env bash
# Launch independent Stage 1 skate replications from the walker warmstart.
#
# This deliberately does NOT warmstart from the selected 20k skate policy.
# Each seed starts a fresh skate run from logs/rsl_rl/k1_skate/walk_warmstart/model_0.pt
# through ./train.sh's normal skate warmstart path.
#
# Usage:
#   tools/launch_stage1_multiseed.sh 0 1 2 3 4
#
# Optional env:
#   MAX_ITERS=20000
#   SKATE_NUM_ENVS=6144

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

if [[ "$#" -eq 0 ]]; then
  echo "Usage: $0 SEED [SEED ...]" >&2
  echo "Example: MAX_ITERS=20000 $0 0 1 2 3 4" >&2
  exit 1
fi

MAX_ITERS="${MAX_ITERS:-20000}"
SKATE_NUM_ENVS="${SKATE_NUM_ENVS:-6144}"

echo "Stage 1 multi-seed replication"
echo "  max iters : $MAX_ITERS"
echo "  num envs  : $SKATE_NUM_ENVS"
echo "  seeds     : $*"
echo

registry="results/stage1_multiseed/runs.csv"
if [[ ! -f "$registry" ]]; then
  printf "seed,run_dir,started_at\n" > "$registry"
fi

for seed in "$@"; do
  echo "═══════════════════════════════════════════════════════════════"
  echo "Starting Stage 1 replication seed=$seed at $(date)"
  echo "═══════════════════════════════════════════════════════════════"

  if docker ps --filter "name=k1-skate-train" --format '{{.Names}}' | grep -q '^k1-skate-train$'; then
    echo "Training container is already running. Stop it before launching the next seed." >&2
    exit 1
  fi

  before_latest="$(ls -1d logs/rsl_rl/k1_skate/20* 2>/dev/null | sort | tail -1 || true)"

  SKATE_SEED="$seed" \
  SKATE_NUM_ENVS="$SKATE_NUM_ENVS" \
  SKATE_BOARD_DISTANCE_WEIGHT=40 \
  SKATE_GROUNDED_BODY_PROGRESS_WEIGHT=15 \
  SKATE_XOR_STANCE_BONUS_WEIGHT=5 \
  SKATE_ANY_FOOT_GROUND_WEIGHT=4 \
  SKATE_BOARD_FOOT_ALIGNMENT_WEIGHT=0 \
  SKATE_OFFBOARD_FOOT_YAW_WEIGHT=0 \
  SKATE_OFFBOARD_FOOT_RECOVERY_WEIGHT=0 \
  SKATE_OFFBOARD_FOOT_FLAT_WEIGHT=0 \
  SKATE_ACTION_RATE_WEIGHT=-0.01 \
  MAX_ITERS="$MAX_ITERS" \
  ./train.sh start

  # Capture the run directory once it appears.
  run_dir=""
  for _ in $(seq 1 120); do
    latest="$(ls -1d logs/rsl_rl/k1_skate/20* 2>/dev/null | sort | tail -1 || true)"
    if [[ -n "$latest" && "$latest" != "$before_latest" ]]; then
      run_dir="$latest"
      break
    fi
    sleep 2
  done

  if [[ -n "$run_dir" ]]; then
    echo "Run directory: $run_dir"
    printf "%s,%s,%s\n" "$seed" "$run_dir" "$(date --iso-8601=seconds)" \
      >> "$registry"
  else
    echo "Warning: could not detect new run directory yet." >&2
  fi

  echo "Waiting for seed=$seed training container to finish..."
  while docker ps --filter "name=k1-skate-train" --format '{{.Names}}' | grep -q '^k1-skate-train$'; do
    sleep 60
  done
  echo "Finished seed=$seed at $(date)"
done

echo "All requested Stage 1 seeds completed."
