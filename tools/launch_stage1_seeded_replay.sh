#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

echo "Stage 1 seeded replay — $(date)"
echo "Goal: reproduce the successful 20k setup with richer diagnostics."
echo "Source: walk_warmstart/model_0.pt (same resume path as 2026-04-26_17-22-19)"
echo "Seed: 42"
echo "Max iterations: 20000"

SKATE_SEED=42 \
SKATE_NUM_ENVS=6144 \
SKATE_BOARD_DISTANCE_WEIGHT=40 \
SKATE_GROUNDED_BODY_PROGRESS_WEIGHT=15 \
SKATE_XOR_STANCE_BONUS_WEIGHT=5 \
SKATE_ANY_FOOT_GROUND_WEIGHT=4 \
SKATE_BOARD_FOOT_ALIGNMENT_WEIGHT=0 \
SKATE_OFFBOARD_FOOT_YAW_WEIGHT=0 \
SKATE_OFFBOARD_FOOT_RECOVERY_WEIGHT=0 \
SKATE_OFFBOARD_FOOT_FLAT_WEIGHT=0 \
SKATE_ACTION_RATE_WEIGHT=-0.01 \
MAX_ITERS=20000 \
./train.sh start
