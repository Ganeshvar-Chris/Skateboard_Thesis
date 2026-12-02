#!/usr/bin/env python3
"""Re-render the wide multi-panel thesis figures as compact multi-row grids.

The original ``plot_stage1_multiseed.py`` lays the skate-metrics (4 panels) and
termination (5 panels) figures out as a single row, which makes each panel small
and short when the PDF is placed at ``\\textwidth`` in the thesis. This script
re-reads the already-exported per-figure mean/std CSVs (long format:
``plot,tag,label,step,mean,std,ci95,n``) and re-plots them as 2-row grids so the
panels are large and legible. Styling, colours, and the 501-window smoothing are
kept identical to the originals. Outputs ``*_grid.{pdf,png}`` next to the
originals; the originals are left untouched.

Run:
    MPLCONFIGDIR=/tmp/mpl-cache UV_CACHE_DIR=/tmp/uv-cache \
      uv run --project tools tools/replot_thesis_grids.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SEL = Path(
    "results/stage1_multiseed"
)

STYLE = {
    "figure.dpi": 180,
    "savefig.dpi": 360,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 11.5,
    "axes.titlesize": 13.5,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#D7DEE8",
    "grid.alpha": 0.7,
    "grid.linewidth": 0.6,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#CBD5E1",
}

SMOOTH_WINDOW = 501

METRIC_SPECS = [
    ("Episode_Metrics/board_forward_speed_mps", "Board speed", "#0891B2", "m/s"),
    ("Episode_Metrics/grounded_body_progress_mps", "Push progress", "#A855F7", "m/s"),
    ("Episode_Metrics/trunk_forward_velocity_mps", "Trunk speed", "#16A34A", "m/s"),
    ("Episode_Metrics/xor_stance_rate", "XOR stance", "#334155", "rate"),
]

TERM_SPECS = [
    ("Episode_Termination/board_out_of_bounds", "Board OOB", "#D1495B", "terminations / iter"),
    ("Episode_Termination/board_foot_displaced", "Board foot displaced", "#FF6B35", "terminations / iter"),
    ("Episode_Termination/robot_board_yaw_misaligned", "Yaw misaligned", "#B847CA", "terminations / iter"),
    ("Episode_Termination/both_feet_on_board", "Both feet on board", "#3D4D5C", "terminations / iter"),
    ("Episode_Termination/time_out", "Time-out", "#1AAE9F", "terminations / iter"),
]


def smooth(values: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    if len(values) < 3:
        return values
    window = min(window, len(values))
    if window % 2 == 0:
        window -= 1
    return (
        pd.Series(values)
        .rolling(window=window, center=True, min_periods=max(1, window // 6))
        .mean()
        .bfill()
        .ffill()
        .to_numpy(dtype=float)
    )


def set_pretty_ylim(ax, arrays, *, high_pct=99.0, annotate_clip=False) -> None:
    vals = [a[np.isfinite(a)] for a in arrays if len(a)]
    if not vals:
        return
    joined = np.concatenate(vals)
    if len(joined) == 0:
        return
    lo = min(0.0, float(np.nanpercentile(joined, 1.0)))
    hi = float(np.nanpercentile(joined, high_pct))
    if hi <= lo:
        hi = lo + 1.0
    pad = 0.10 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    if annotate_clip and np.nanmax(joined) > hi:
        ax.text(
            0.99, 0.98, f"view clipped at p{high_pct:g}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9.5, color="#64748B",
        )


def plot_grid(csv_name, specs, ncols, title, out_name, is_term) -> None:
    df = pd.read_csv(SEL / f"{csv_name}.gz")
    plt.rcParams.update(STYLE)
    sns.set_theme(context="paper", style="ticks", rc=STYLE)
    nrows = int(np.ceil(len(specs) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.7 * ncols, 4.5 * nrows), constrained_layout=True
    )
    axes = np.atleast_1d(axes).ravel()
    for ax, (tag, label, color, ylabel) in zip(axes, specs):
        sub = df[df["tag"] == tag].sort_values("step")
        x = sub["step"].to_numpy(dtype=float)
        mean = smooth(sub["mean"].to_numpy(dtype=float))
        std = smooth(sub["std"].to_numpy(dtype=float))
        lower, upper = mean - std, mean + std
        ax.plot(x, mean, color=color, linewidth=2.4, label="mean")
        ax.fill_between(x, lower, upper, color=color, alpha=0.24, linewidth=0, label="$\\pm$1 std")
        ax.set_title(label)
        ax.set_xlabel("Training iteration")
        ax.set_ylabel(ylabel)
        set_pretty_ylim(ax, [lower, upper], high_pct=98.5 if is_term else 99.0, annotate_clip=is_term)
        ax.legend(loc="best")
    for ax in axes[len(specs):]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=16.5, fontweight="semibold", x=0.01, ha="left")
    for ext in ("pdf", "png"):
        fig.savefig(SEL / f"{out_name}.{ext}")
    plt.close(fig)
    print(f"wrote {out_name}.pdf / .png")


def main() -> None:
    plot_grid(
        "02_skate_metrics_mean_std.csv", METRIC_SPECS, 2,
        "Stage 1 Multi-Seed Skate Metrics", "02_skate_metrics_grid", is_term=False,
    )
    plot_grid(
        "03_terminations_mean_std.csv", TERM_SPECS, 3,
        "Stage 1 Multi-Seed Termination Causes", "03_terminations_grid", is_term=True,
    )


if __name__ == "__main__":
    main()
