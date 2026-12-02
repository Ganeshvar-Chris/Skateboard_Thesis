#!/usr/bin/env python3
"""Export thesis-friendly skate experiment tables and plots.

The input is a small CSV registry that names the important experiment
branches. The script reads TensorBoard scalars for those runs, then exports:

* latest metric summary per branch
* latest termination breakdown per branch
* long-form time series for selected tags
* comparison plots suitable as thesis draft figures
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from tbparse import SummaryReader

matplotlib.use("Agg")


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = PROJECT_ROOT / "results" / "experiment_registry.csv"
DEFAULT_OUT = PROJECT_ROOT / "outputs" / "skate_report"


METRIC_TAGS = {
  "reward": "Train/mean_reward",
  "ep_len": "Train/mean_episode_length",
  "board_mps": "Episode_Metrics/board_forward_speed_mps",
  "push_mps": "Episode_Metrics/grounded_body_progress_mps",
  "trunk_mps": "Episode_Metrics/trunk_forward_velocity_mps",
  "xor_rate": "Episode_Metrics/xor_stance_rate",
  "off_gnd": "Episode_Metrics/offboard_foot_near_ground_rate",
  "foot_h": "Episode_Metrics/offboard_foot_height_m",
  "recovery_rate": "Episode_Metrics/offboard_foot_recovery_rate",
  "swing_clearance": "Episode_Metrics/offboard_foot_swing_clearance_m",
  "trailing_dist": "Episode_Metrics/offboard_foot_trailing_distance_m",
  "lateral_offset": "Episode_Metrics/offboard_foot_lateral_offset_m",
  "flat_err": "Episode_Metrics/offboard_foot_flatness_error",
  "off_yaw": "Episode_Metrics/offboard_foot_yaw_error_abs",
  "knee_vel": "Episode_Metrics/offboard_ground_knee_velocity_abs",
  "board_ct": "Episode_Metrics/board_contact_rate",
  "ground_ct": "Episode_Metrics/ground_contact_rate",
  "yaw_rad": "Episode_Metrics/robot_board_yaw_diff_abs",
  "board_lat_mps": "Episode_Metrics/board_lateral_speed_mps",
  "board_yaw_rate": "Episode_Metrics/board_yaw_rate_abs",
  "foot_yaw": "Episode_Metrics/onboard_foot_yaw_error_abs",
}

TERMINATION_TAGS = {
  "time_out": "Episode_Termination/time_out",
  "fell_over": "Episode_Termination/fell_over",
  "far_from_board": "Episode_Termination/robot_far_from_board",
  "board_oob": "Episode_Termination/board_out_of_bounds",
  "trunk_low": "Episode_Termination/trunk_too_low",
  "board_inverted": "Episode_Termination/board_inverted",
  "spinning": "Episode_Termination/spinning_out",
  "foot_displaced": "Episode_Termination/board_foot_displaced",
  "yaw_misaligned": "Episode_Termination/robot_board_yaw_misaligned",
  "both_feet_board": "Episode_Termination/both_feet_on_board",
}


@dataclass
class RunEntry:
  label: str
  stage: str
  run_dir: Path
  source_checkpoint: str
  policy_checkpoint: str
  intervention: str
  status: str
  visual_verdict: str


def read_registry(path: Path) -> list[RunEntry]:
  entries: list[RunEntry] = []
  with path.open(newline="") as f:
    for row in csv.DictReader(f):
      entries.append(
        RunEntry(
          label=row["label"],
          stage=row["stage"],
          run_dir=(PROJECT_ROOT / row["run_dir"]).resolve(),
          source_checkpoint=row.get("source_checkpoint", ""),
          policy_checkpoint=row.get("policy_checkpoint", ""),
          intervention=row.get("intervention", ""),
          status=row.get("status", ""),
          visual_verdict=row.get("visual_verdict", ""),
        )
      )
  return entries


def load_scalars(run_dir: Path) -> pd.DataFrame:
  return SummaryReader(run_dir, pivot=False).scalars


def latest_value(df: pd.DataFrame, tag: str) -> tuple[int | None, float | None]:
  sub = df[df["tag"] == tag].sort_values("step")
  if sub.empty:
    return None, None
  row = sub.iloc[-1]
  return int(row["step"]), float(row["value"])


def build_tables(entries: list[RunEntry]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
  latest_rows: list[dict[str, object]] = []
  termination_rows: list[dict[str, object]] = []
  timeseries_rows: list[dict[str, object]] = []
  all_tags = {**METRIC_TAGS, **TERMINATION_TAGS}

  for entry in entries:
    if not entry.run_dir.exists():
      print(f"warning: missing run dir: {entry.run_dir}")
      continue
    df = load_scalars(entry.run_dir)

    latest: dict[str, object] = {
      "label": entry.label,
      "stage": entry.stage,
      "run_dir": str(entry.run_dir.relative_to(PROJECT_ROOT)),
      "status": entry.status,
      "policy_checkpoint": entry.policy_checkpoint,
      "intervention": entry.intervention,
      "visual_verdict": entry.visual_verdict,
    }
    step = None
    for name, tag in METRIC_TAGS.items():
      tag_step, value = latest_value(df, tag)
      if step is None and tag_step is not None:
        step = tag_step
      latest[name] = value
    latest["step"] = step
    latest_rows.append(latest)

    term_row: dict[str, object] = {
      "label": entry.label,
      "stage": entry.stage,
      "run_dir": str(entry.run_dir.relative_to(PROJECT_ROOT)),
      "status": entry.status,
    }
    for name, tag in TERMINATION_TAGS.items():
      _, value = latest_value(df, tag)
      term_row[name] = value
    termination_rows.append(term_row)

    for name, tag in all_tags.items():
      sub = df[df["tag"] == tag].sort_values("step")
      for _, row in sub.iterrows():
        timeseries_rows.append(
          {
            "label": entry.label,
            "stage": entry.stage,
            "status": entry.status,
            "metric": name,
            "tag": tag,
            "step": int(row["step"]),
            "value": float(row["value"]),
          }
        )

  return (
    pd.DataFrame(latest_rows),
    pd.DataFrame(termination_rows),
    pd.DataFrame(timeseries_rows),
  )


def save_csvs(latest: pd.DataFrame, terminations: pd.DataFrame, timeseries: pd.DataFrame, out: Path) -> None:
  out.mkdir(parents=True, exist_ok=True)
  latest.to_csv(out / "branch_latest_metrics.csv", index=False)
  terminations.to_csv(out / "branch_termination_breakdown.csv", index=False)
  timeseries.to_csv(out / "branch_timeseries.csv", index=False)


def save_all_scalars(entries: list[RunEntry], out: Path) -> None:
  """Export every TensorBoard scalar for later ad-hoc thesis plots."""
  rows: list[pd.DataFrame] = []
  for entry in entries:
    if not entry.run_dir.exists():
      continue
    df = load_scalars(entry.run_dir)
    if df.empty:
      continue
    df = df.copy()
    df.insert(0, "label", entry.label)
    df.insert(1, "stage", entry.stage)
    df.insert(2, "status", entry.status)
    rows.append(df)
  if not rows:
    return
  pd.concat(rows, ignore_index=True).to_csv(out / "branch_all_scalars.csv", index=False)


def plot_latest_metrics(latest: pd.DataFrame, out: Path) -> None:
  plot_cols = [
    "board_mps",
    "push_mps",
    "board_lat_mps",
    "foot_h",
    "recovery_rate",
    "swing_clearance",
    "trailing_dist",
    "lateral_offset",
    "flat_err",
    "off_yaw",
    "knee_vel",
    "foot_yaw",
    "yaw_rad",
  ]
  available = [c for c in plot_cols if c in latest.columns and latest[c].notna().any()]
  if not available:
    return
  fig, axes = plt.subplots(len(available), 1, figsize=(8.0, 1.8 * len(available)), sharex=True)
  if len(available) == 1:
    axes = [axes]
  labels = latest["label"].tolist()
  for ax, col in zip(axes, available, strict=False):
    ax.bar(labels, latest[col].fillna(0.0))
    ax.set_ylabel(col)
    ax.grid(axis="y", alpha=0.25)
  axes[-1].tick_params(axis="x", rotation=35)
  fig.suptitle("Latest Branch Metrics")
  fig.tight_layout()
  fig.savefig(out / "latest_branch_metrics.png", dpi=300)
  fig.savefig(out / "latest_branch_metrics.pdf")
  plt.close(fig)


def plot_terminations(terminations: pd.DataFrame, out: Path) -> None:
  cols = [c for c in TERMINATION_TAGS if c in terminations.columns and terminations[c].notna().any()]
  if not cols:
    return
  fig, ax = plt.subplots(figsize=(9.5, 4.5))
  bottom = pd.Series([0.0] * len(terminations))
  x = terminations["label"].tolist()
  for col in cols:
    vals = terminations[col].fillna(0.0)
    ax.bar(x, vals, bottom=bottom, label=col)
    bottom = bottom + vals
  ax.set_ylabel("Termination count / iteration")
  ax.set_title("Latest Termination Breakdown")
  ax.tick_params(axis="x", rotation=35)
  ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
  ax.grid(axis="y", alpha=0.25)
  fig.tight_layout()
  fig.savefig(out / "termination_breakdown.png", dpi=300)
  fig.savefig(out / "termination_breakdown.pdf")
  plt.close(fig)


def plot_timeseries(timeseries: pd.DataFrame, out: Path) -> None:
  selected = [
    "board_mps",
    "board_lat_mps",
    "recovery_rate",
    "trailing_dist",
    "lateral_offset",
    "off_yaw",
    "knee_vel",
    "board_oob",
    "foot_displaced",
    "yaw_misaligned",
  ]
  sub = timeseries[timeseries["metric"].isin(selected)]
  if sub.empty:
    return
  for metric in selected:
    metric_df = sub[sub["metric"] == metric]
    if metric_df.empty:
      continue
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for label, group in metric_df.groupby("label"):
      ax.plot(group["step"], group["value"], label=label)
    ax.set_xlabel("Training step")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} over training")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"timeseries_{metric}.png", dpi=300)
    fig.savefig(out / f"timeseries_{metric}.pdf")
    plt.close(fig)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
  parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
  args = parser.parse_args()

  entries = read_registry(args.registry)
  latest, terminations, timeseries = build_tables(entries)
  save_csvs(latest, terminations, timeseries, args.out)
  save_all_scalars(entries, args.out)
  plot_latest_metrics(latest, args.out)
  plot_terminations(terminations, args.out)
  plot_timeseries(timeseries, args.out)
  print(f"Wrote report to {args.out}")


if __name__ == "__main__":
  main()
