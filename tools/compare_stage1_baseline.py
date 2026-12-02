#!/usr/bin/env python3
"""Compare a Stage 1 skate run against the selected original 20k baseline.

The point of this tool is not to pick winners from noisy early training. It is
to make the curriculum shape visible: board-foot displacement should dominate
early, board out-of-bounds should rise only after the policy starts moving, and
skate metrics should approach the original curve over training.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from tbparse import SummaryReader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_BASE = PROJECT_ROOT / "logs" / "rsl_rl" / "k1_skate"
DEFAULT_BASELINE = RUN_BASE / "2026-04-26_17-22-19"
# The repository ships the baseline's checkpoints but not its (large) TensorBoard
# event file; its full scalar history is exported here instead.
BASELINE_SCALARS_CSV = (
  PROJECT_ROOT / "results" / "scalars" / "stage1_selected_2026-04-26_17-22-19.csv.gz"
)


@dataclass(frozen=True)
class Metric:
  tag: str
  label: str
  kind: str = "float"


METRICS = [
  Metric("Train/mean_reward", "reward"),
  Metric("Train/mean_episode_length", "ep_len"),
  Metric("Episode_Metrics/board_forward_speed_mps", "board_mps"),
  Metric("Episode_Metrics/grounded_body_progress_mps", "push_mps"),
  Metric("Episode_Metrics/trunk_forward_velocity_mps", "trunk_mps"),
  Metric("Episode_Metrics/xor_stance_rate", "xor_rate", "pct"),
  Metric("Episode_Metrics/offboard_foot_near_ground_rate", "off_gnd", "pct"),
  Metric("Episode_Metrics/offboard_foot_height_m", "foot_h"),
  Metric("Episode_Metrics/offboard_foot_yaw_error_abs", "off_yaw"),
  Metric("Episode_Metrics/offboard_ground_knee_velocity_abs", "knee_vel"),
  Metric("Episode_Metrics/board_contact_rate", "board_ct", "pct"),
  Metric("Episode_Metrics/ground_contact_rate", "ground_ct", "pct"),
  Metric("Episode_Metrics/robot_board_yaw_diff_abs", "yaw_rad"),
  Metric("Episode_Metrics/onboard_foot_yaw_error_abs", "foot_yaw"),
  Metric("Episode_Termination/board_out_of_bounds", "oob"),
  Metric("Episode_Termination/board_foot_displaced", "foot_d"),
  Metric("Episode_Termination/robot_board_yaw_misaligned", "yaw_term"),
  Metric("Episode_Termination/both_feet_on_board", "both"),
  Metric("Episode_Termination/trunk_too_low", "trunk_low"),
  Metric("Episode_Termination/spinning_out", "spin"),
]


def latest_run() -> Path:
  runs = sorted(p for p in RUN_BASE.glob("20*") if p.is_dir())
  if not runs:
    raise SystemExit(f"No runs found under {RUN_BASE}")
  return runs[-1]


def resolve_run(arg: str | None) -> Path:
  if arg is None:
    return latest_run()
  path = Path(arg)
  if path.exists():
    return path
  candidate = RUN_BASE / arg
  if candidate.exists():
    return candidate
  raise SystemExit(f"Run not found: {arg}")


def load_scalars(run_dir: Path) -> pd.DataFrame:
  """Load scalars from a TensorBoard run dir or an exported step,tag,value CSV."""
  if run_dir.is_file():
    return pd.read_csv(run_dir)
  if run_dir == DEFAULT_BASELINE and not any(run_dir.glob("events.out.tfevents.*")):
    return pd.read_csv(BASELINE_SCALARS_CSV)
  return SummaryReader(str(run_dir), pivot=False).scalars


def step_for(df: pd.DataFrame) -> int:
  sub = df[df["tag"] == "Train/mean_reward"].sort_values("step")
  if sub.empty:
    raise SystemExit("Run has no Train/mean_reward scalar yet.")
  return int(sub.iloc[-1]["step"])


def value_at_or_before(df: pd.DataFrame, tag: str, step: int) -> tuple[int | None, float | None]:
  sub = df[(df["tag"] == tag) & (df["step"] <= step)].sort_values("step")
  if sub.empty:
    return None, None
  row = sub.iloc[-1]
  return int(row["step"]), float(row["value"])


def fmt(metric: Metric, value: float | None) -> str:
  if value is None:
    return "-"
  if metric.kind == "pct":
    return f"{value * 100:6.1f}%"
  if metric.label in {"reward", "ep_len", "oob", "foot_d", "yaw_term", "both", "trunk_low", "spin"}:
    return f"{value:7.2f}"
  return f"{value:7.3f}"


def verdict(rows: list[dict[str, object]], current_step: int) -> str:
  by_label = {str(row["metric"]): row for row in rows}

  def val(label: str, side: str) -> float | None:
    row = by_label.get(label)
    if row is None:
      return None
    value = row.get(side)
    return None if value is None else float(value)

  foot_d = val("foot_d", "current")
  oob = val("oob", "current")
  board = val("board_mps", "current")
  trunk = val("trunk_mps", "current")
  xor = val("xor_rate", "current")

  notes: list[str] = []
  if current_step < 1000:
    if foot_d is not None and oob is not None and foot_d > max(20.0, 5.0 * max(oob, 1e-6)):
      notes.append("early curriculum looks right: board-foot displacement dominates before OOB")
    else:
      notes.append("watch closely: early OOB is not clearly below board-foot displacement")
  if board is not None and trunk is not None:
    if board > 0.2 and trunk < 0.1:
      notes.append("board speed is likely early noisy board motion, not yet full-body skating")
    elif board > 0.2 and trunk > 0.15:
      notes.append("body and board are moving together, which is the desired skating signal")
  if xor is not None and xor > 0.7:
    notes.append("XOR push stance is active enough for the propulsion rewards to matter")
  return "; ".join(notes) if notes else "no automatic warning triggered"


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run", nargs="?", help="Run dir/name to compare; defaults to latest.")
  parser.add_argument("--baseline", default=str(DEFAULT_BASELINE), help="Baseline run dir/name.")
  parser.add_argument("--csv", type=Path, help="Optional path to save the comparison table.")
  args = parser.parse_args()

  run_dir = resolve_run(args.run)
  baseline_dir = resolve_run(args.baseline)
  current_df = load_scalars(run_dir)
  baseline_df = load_scalars(baseline_dir)
  current_step = step_for(current_df)

  rows: list[dict[str, object]] = []
  for metric in METRICS:
    _, cur = value_at_or_before(current_df, metric.tag, current_step)
    base_step, base = value_at_or_before(baseline_df, metric.tag, current_step)
    delta = None if cur is None or base is None else cur - base
    rows.append(
      {
        "metric": metric.label,
        "current_step": current_step,
        "baseline_step": base_step,
        "current": cur,
        "baseline": base,
        "delta": delta,
      }
    )

  if args.csv:
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.csv, index=False)

  print(f"current : {run_dir.name} @ step {current_step}")
  print(f"baseline: {baseline_dir.name} @ nearest <= current step")
  print()
  print(f"{'metric':>11} | {'current':>12} | {'baseline':>12} | {'delta':>12}")
  print("-" * 56)
  for metric, row in zip(METRICS, rows, strict=True):
    delta = row["delta"]
    delta_s = "-" if delta is None else fmt(metric, float(delta))
    print(
      f"{metric.label:>11} | "
      f"{fmt(metric, row['current']) :>12} | "
      f"{fmt(metric, row['baseline']) :>12} | "
      f"{delta_s:>12}"
    )
  print()
  print("read:", verdict(rows, current_step))


if __name__ == "__main__":
  main()
