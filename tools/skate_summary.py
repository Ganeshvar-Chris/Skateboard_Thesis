#!/usr/bin/env python3
"""Summarize skate-training runs from TensorBoard logs.

Usage:
    uv run --project tools tools/skate_summary.py
    uv run --project tools tools/skate_summary.py logs/rsl_rl/k1_skate/<run>
    uv run --project tools tools/skate_summary.py --compare 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tbparse import SummaryReader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = PROJECT_ROOT / "logs" / "rsl_rl" / "k1_skate"

SUMMARY_TAGS = [
  ("Train/mean_reward", "reward"),
  ("Train/mean_episode_length", "ep_len"),
  ("Episode_Metrics/board_forward_speed_mps", "board_mps"),
  ("Episode_Metrics/grounded_body_progress_mps", "push_mps"),
  ("Episode_Metrics/trunk_forward_velocity_mps", "trunk_mps"),
  ("Episode_Metrics/xor_stance_rate", "xor_rate"),
  ("Episode_Metrics/offboard_foot_near_ground_rate", "off_gnd"),
  ("Episode_Metrics/offboard_foot_height_m", "foot_h"),
  ("Episode_Metrics/offboard_foot_recovery_rate", "recov"),
  ("Episode_Metrics/offboard_foot_swing_clearance_m", "clear_m"),
  ("Episode_Metrics/offboard_foot_trailing_distance_m", "trail_m"),
  ("Episode_Metrics/offboard_foot_lateral_offset_m", "lat_m"),
  ("Episode_Metrics/offboard_foot_flatness_error", "flat_err"),
  ("Episode_Metrics/offboard_foot_yaw_error_abs", "off_yaw"),
  ("Episode_Metrics/offboard_ground_knee_velocity_abs", "knee_vel"),
  ("Episode_Metrics/board_contact_rate", "board_ct"),
  ("Episode_Metrics/ground_contact_rate", "ground_ct"),
  ("Episode_Metrics/robot_board_yaw_diff_abs", "yaw_rad"),
  ("Episode_Metrics/board_lateral_speed_mps", "lat_mps"),
  ("Episode_Metrics/board_yaw_rate_abs", "brd_yaw"),
  ("Episode_Metrics/onboard_foot_yaw_error_abs", "foot_yaw"),
  ("Episode_Termination/time_out", "to"),
  ("Episode_Termination/board_out_of_bounds", "oob"),
  ("Episode_Termination/board_foot_displaced", "foot_d"),
  ("Episode_Termination/robot_board_yaw_misaligned", "yaw_term"),
  ("Episode_Termination/both_feet_on_board", "both"),
]


def latest_runs(base: Path, count: int) -> list[Path]:
  return sorted(
    [p for p in base.iterdir() if p.is_dir() and p.name[:2] == "20"],
    reverse=True,
  )[:count]


def resolve_run(path_arg: str | None) -> Path:
  if path_arg is None:
    runs = latest_runs(DEFAULT_BASE, 1)
    if not runs:
      raise SystemExit(f"No runs found under {DEFAULT_BASE}")
    return runs[0]
  path = Path(path_arg)
  if path.exists():
    return path
  candidate = DEFAULT_BASE / path_arg
  if candidate.exists():
    return candidate
  raise SystemExit(f"Run not found: {path_arg}")


def load_df(run_dir: Path):
  return SummaryReader(run_dir, pivot=False).scalars


def latest_value(df, tag: str):
  sub = df[df["tag"] == tag].sort_values("step")
  if sub.empty:
    return None, None
  row = sub.iloc[-1]
  return int(row["step"]), float(row["value"])


def fmt_value(label: str, value: float | None) -> str:
  if value is None:
    return "-"
  if label in {"reward", "ep_len", "to", "oob", "foot_d", "yaw_term", "both"}:
    return f"{value:.2f}"
  if label.endswith("_rate") or label.endswith("_ct") or label in {"off_gnd", "recov"}:
    return f"{value * 100:.1f}%"
  return f"{value:.3f}"


def print_run(run_dir: Path) -> None:
  df = load_df(run_dir)
  reward_step, _ = latest_value(df, "Train/mean_reward")
  print(run_dir.name)
  if reward_step is not None:
    print(f"step: {reward_step}")
  for tag, label in SUMMARY_TAGS:
    _, value = latest_value(df, tag)
    print(f"{label:>9}: {fmt_value(label, value)}")
  print()
  print("Tuning knobs:")
  print("  SKATE_NUM_ENVS")
  print("  SKATE_SEED")
  print("  SKATE_BOARD_DISTANCE_WEIGHT")
  print("  SKATE_GROUNDED_BODY_PROGRESS_WEIGHT")
  print("  SKATE_XOR_STANCE_BONUS_WEIGHT")
  print("  SKATE_ANY_FOOT_GROUND_WEIGHT")
  print("  SKATE_BOARD_FOOT_ALIGNMENT_WEIGHT")
  print("  SKATE_OFFBOARD_FOOT_YAW_WEIGHT")
  print("  SKATE_ACTION_RATE_WEIGHT")
  print("  SKATE_OFFBOARD_FOOT_RECOVERY_WEIGHT")
  print("  SKATE_OFFBOARD_FOOT_FLAT_WEIGHT")


def print_compare(base: Path, count: int) -> None:
  runs = latest_runs(base, count)
  if not runs:
    raise SystemExit(f"No runs found under {base}")
  columns = [
    ("Train/mean_reward", "reward"),
    ("Train/mean_episode_length", "ep_len"),
    ("Episode_Metrics/board_forward_speed_mps", "board_mps"),
    ("Episode_Metrics/grounded_body_progress_mps", "push_mps"),
    ("Episode_Metrics/xor_stance_rate", "xor_rate"),
    ("Episode_Metrics/robot_board_yaw_diff_abs", "yaw_rad"),
  ]
  header = ["run", "step"] + [label for _, label in columns]
  print(" | ".join(f"{h:>10}" for h in header))
  print("-" * (13 * len(header)))
  for run_dir in runs:
    df = load_df(run_dir)
    row = [run_dir.name, str(latest_value(df, "Train/mean_reward")[0] or "-")]
    for tag, label in columns:
      _, value = latest_value(df, tag)
      row.append(fmt_value(label, value))
    print(" | ".join(f"{cell:>10}" for cell in row))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run", nargs="?", help="Run directory or run name.")
  parser.add_argument("--compare", type=int, default=0, help="Compare latest N runs.")
  args = parser.parse_args()

  if args.compare > 0:
    print_compare(DEFAULT_BASE, args.compare)
    return
  print_run(resolve_run(args.run))


if __name__ == "__main__":
  main()
