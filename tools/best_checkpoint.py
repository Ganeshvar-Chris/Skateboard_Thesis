#!/usr/bin/env python3
"""Find the best checkpoint by mean reward from tensorboard logs.

Usage:
    uv run tools/best_checkpoint.py [--experiment k1_skate]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tbparse import SummaryReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="k1_skate")
    args = parser.parse_args()

    base = Path("logs/rsl_rl") / args.experiment
    if not base.exists():
        sys.exit(f"No experiment directory: {base}")

    runs = sorted(base.glob("20*"), key=lambda p: p.name)
    if not runs:
        sys.exit(f"No runs found under {base}")
    run_dir = runs[-1]

    reader = SummaryReader(str(run_dir))
    df = reader.scalars
    reward_df = df[df["tag"] == "Train/mean_reward"].sort_values("step")

    if reward_df.empty:
        sys.exit("No reward data found.")

    best_row = reward_df.loc[reward_df["value"].idxmax()]
    best_step = int(best_row["step"])
    best_reward = best_row["value"]

    # Find closest checkpoint
    checkpoints = sorted(run_dir.glob("model_*.pt"))
    ckpt_steps = {
        int(p.stem.split("_")[1]): p for p in checkpoints
    }

    closest_step = min(ckpt_steps.keys(), key=lambda s: abs(s - best_step))
    best_ckpt = ckpt_steps[closest_step]

    print(f"Run:              {run_dir.name}")
    print(f"Best reward:      {best_reward:.2f} (at iteration {best_step})")
    print(f"Best checkpoint:  {best_ckpt.name} (iteration {closest_step})")
    print(f"Latest checkpoint: {checkpoints[-1].name}")
    print(f"\nPlay command:")
    print(f"  ./train.sh play  # uses latest by default")
    print(f"\nPlay best specifically:")
    container_path = f"/app/logs/rsl_rl/{args.experiment}/{run_dir.name}/{best_ckpt.name}"
    print(f"  docker run --rm --runtime=nvidia --gpus all -p 8081:8080 \\")
    print(f"    -v $(pwd)/logs:/app/logs -e WANDB_MODE=disabled k1-mjlab \\")
    print(f"    uv run play Mjlab-Skate-Flat-Booster-K1 \\")
    print(f"    --checkpoint-file {container_path} \\")
    print(f"    --viewer viser --num-envs 1")


if __name__ == "__main__":
    main()
