#!/usr/bin/env python3
"""Plot Stage 1 multi-seed replication curves.

The outputs are intended for thesis figures:

* mean ± standard deviation curves,
* individual seed traces so seed-to-seed differences are visible,
* final endpoint comparisons,
* a compact variability summary.

Example:
    uv run --project tools tools/plot_stage1_multiseed.py \
      logs/rsl_rl/k1_skate/2026-05-10_* \
      --out "outputs/stage1_multiseed"
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tbparse import SummaryReader


STYLE = {
    "figure.dpi": 180,
    "savefig.dpi": 360,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.titlesize": 12.5,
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

PALETTE = {
    "reward": "#3454D1",
    "episode": "#F97316",
    "board": "#0891B2",
    "push": "#A855F7",
    "trunk": "#16A34A",
    "xor": "#334155",
    "term": "#E11D48",
}

SEED_COLORS = ["#2563EB", "#F97316", "#059669", "#9333EA", "#DC2626"]
MEAN_COLOR = "#111827"
MEAN_STD_SMOOTH_WINDOW = 501


@dataclass(frozen=True)
class SeriesSpec:
    tag: str
    label: str
    color: str
    ylabel: str


PROGRESS = [
    SeriesSpec("Train/mean_reward", "Reward", PALETTE["reward"], "Mean episode reward"),
    SeriesSpec("Train/mean_episode_length", "Episode length", PALETTE["episode"], "Steps"),
]

SKATE_METRICS = [
    SeriesSpec("Episode_Metrics/board_forward_speed_mps", "Board speed", PALETTE["board"], "m/s"),
    SeriesSpec("Episode_Metrics/grounded_body_progress_mps", "Push progress", PALETTE["push"], "m/s"),
    SeriesSpec("Episode_Metrics/trunk_forward_velocity_mps", "Trunk speed", PALETTE["trunk"], "m/s"),
    SeriesSpec("Episode_Metrics/xor_stance_rate", "XOR stance", PALETTE["xor"], "rate"),
]

TERMINATIONS = [
    SeriesSpec("Episode_Termination/board_out_of_bounds", "Board OOB", "#D1495B", "terminations / iter"),
    SeriesSpec("Episode_Termination/board_foot_displaced", "Board foot displaced", "#FF6B35", "terminations / iter"),
    SeriesSpec("Episode_Termination/robot_board_yaw_misaligned", "Yaw misaligned", "#B847CA", "terminations / iter"),
    SeriesSpec("Episode_Termination/both_feet_on_board", "Both feet on board", "#3D4D5C", "terminations / iter"),
    SeriesSpec("Episode_Termination/time_out", "Time-out", "#1AAE9F", "terminations / iter"),
]

ENDPOINT_SPECS = [
    SeriesSpec("Train/mean_reward", "Reward", PALETTE["reward"], "reward"),
    SeriesSpec("Train/mean_episode_length", "Episode length", PALETTE["episode"], "steps"),
    SeriesSpec("Episode_Metrics/board_forward_speed_mps", "Board speed", PALETTE["board"], "m/s"),
    SeriesSpec("Episode_Metrics/grounded_body_progress_mps", "Push progress", PALETTE["push"], "m/s"),
    SeriesSpec("Episode_Metrics/trunk_forward_velocity_mps", "Trunk speed", PALETTE["trunk"], "m/s"),
    SeriesSpec("Episode_Metrics/xor_stance_rate", "XOR stance", PALETTE["xor"], "rate"),
]


def t_crit_95(n: int) -> float:
    """Two-sided 95% Student-t critical value for small seed counts."""

    # Hard-code common df values to avoid a scipy dependency in the plotting
    # tool. For n=3 seeds, df=2 -> 4.303, which intentionally makes the
    # interval visibly conservative.
    by_df = {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
        10: 2.228,
        15: 2.131,
        20: 2.086,
        30: 2.042,
    }
    if n <= 1:
        return 0.0
    df = n - 1
    if df in by_df:
        return by_df[df]
    if df < 15:
        return by_df[10]
    if df < 20:
        return by_df[15]
    if df < 30:
        return by_df[20]
    return 1.96


def read_run(run_dir: Path) -> pd.DataFrame:
    """Load scalars from a TensorBoard run dir or an exported step,tag,value CSV.

    CSV exports (``results/scalars/*.csv.gz``) let the figures be regenerated
    without the raw TensorBoard event files.
    """
    if run_dir.is_file():
        df = pd.read_csv(run_dir)
        df["run"] = run_dir.name.split(".csv")[0]
    else:
        reader = SummaryReader(str(run_dir), pivot=False)
        df = reader.scalars.copy()
        df["run"] = run_dir.name
    return df[["run", "step", "tag", "value"]]


def get_tag(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    out = df[df["tag"] == tag][["run", "step", "value"]].copy()
    return out.sort_values(["run", "step"])


def run_labels(df: pd.DataFrame) -> dict[str, str]:
    return {run: f"seed {idx}" for idx, run in enumerate(sorted(df["run"].unique()))}


def smooth(values: np.ndarray, window: int = 101) -> np.ndarray:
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


def aligned_mean_std(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    sub = get_tag(df, tag)
    if sub.empty:
        return pd.DataFrame(columns=["step", "mean", "std", "n"])

    # Use the union of all logged steps and interpolate each run onto it.
    steps = np.array(sorted(sub["step"].unique()), dtype=float)
    aligned = []
    for run, r_df in sub.groupby("run"):
        r_steps = r_df["step"].to_numpy(dtype=float)
        r_values = r_df["value"].to_numpy(dtype=float)
        if len(r_steps) == 1:
            vals = np.full_like(steps, r_values[0], dtype=float)
        else:
            vals = np.interp(steps, r_steps, r_values, left=np.nan, right=np.nan)
        aligned.append(pd.DataFrame({"run": run, "step": steps, "value": vals}))
    joined = pd.concat(aligned, ignore_index=True)
    grouped = joined.groupby("step")["value"]
    out = pd.DataFrame(
        {
            "step": grouped.mean().index.to_numpy(dtype=float),
            "mean": grouped.mean().to_numpy(dtype=float),
            "std": grouped.std(ddof=1).fillna(0.0).to_numpy(dtype=float),
            "n": grouped.count().to_numpy(dtype=int),
        }
    )
    out["sem"] = out["std"] / np.sqrt(out["n"].clip(lower=1))
    out["ci95"] = [t_crit_95(int(n)) * sem for n, sem in zip(out["n"], out["sem"])]
    return out


def set_pretty_ylim(
    ax,
    arrays: list[np.ndarray],
    floor_zero: bool = True,
    *,
    low_pct: float = 1.0,
    high_pct: float = 99.0,
    annotate_clip: bool = False,
) -> None:
    vals = [a[np.isfinite(a)] for a in arrays if len(a)]
    if not vals:
        return
    joined = np.concatenate(vals)
    if len(joined) == 0:
        return
    lo = float(np.nanpercentile(joined, low_pct))
    hi = float(np.nanpercentile(joined, high_pct))
    if floor_zero:
        lo = min(0.0, lo)
    if hi <= lo:
        hi = lo + 1.0
    pad = 0.10 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    if annotate_clip and np.nanmax(joined) > hi:
        ax.text(
            0.99,
            0.98,
            f"view clipped at p{high_pct:g}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            color="#64748B",
        )


def plot_specs(df: pd.DataFrame, specs: list[SeriesSpec], title: str, out: Path, name: str) -> None:
    plt.rcParams.update(STYLE)
    sns.set_theme(context="paper", style="ticks", rc=STYLE)
    sns.set_palette("deep")
    fig, axes = plt.subplots(1, len(specs), figsize=(5.1 * len(specs), 4.1), constrained_layout=True)
    if len(specs) == 1:
        axes = [axes]
    export_rows = []
    for ax, spec in zip(axes, specs):
        stats = aligned_mean_std(df, spec.tag)
        if stats.empty:
            ax.set_title(spec.label)
            ax.text(0.5, 0.5, "not logged", transform=ax.transAxes, ha="center", va="center")
            continue
        x = stats["step"].to_numpy()
        mean_raw = stats["mean"].to_numpy()
        std_raw = stats["std"].to_numpy()
        mean = smooth(mean_raw, window=MEAN_STD_SMOOTH_WINDOW)
        std = smooth(std_raw, window=MEAN_STD_SMOOTH_WINDOW)
        lower = mean - std
        upper = mean + std
        ax.plot(x, mean, color=spec.color, linewidth=2.15, label="mean")
        ax.fill_between(x, lower, upper, color=spec.color, alpha=0.24, linewidth=0, label="±1 std")
        ax.set_title(spec.label)
        ax.set_xlabel("Training iteration")
        ax.set_ylabel(spec.ylabel)
        set_pretty_ylim(
            ax,
            [lower, upper],
            high_pct=98.5 if "Termination" in spec.tag else 99.0,
            annotate_clip="Termination" in spec.tag,
        )
        ax.legend(loc="best")
        for _, row in stats.iterrows():
            export_rows.append(
                {
                    "plot": name,
                    "tag": spec.tag,
                    "label": spec.label,
                    "step": row["step"],
                    "mean": row["mean"],
                    "std": row["std"],
                    "ci95": row["ci95"],
                    "n": row["n"],
                }
            )
    fig.suptitle(title, fontsize=15, fontweight="semibold", x=0.01, ha="left")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    if export_rows:
        pd.DataFrame(export_rows).to_csv(out / f"{name}.csv", index=False)


def plot_seed_traces(df: pd.DataFrame, specs: list[SeriesSpec], title: str, out: Path, name: str) -> None:
    """Plot each seed explicitly, with a thick black mean curve.

    This is the main answer to "do the seeds differ?". We smooth individual
    traces only for visual readability; exported CSVs retain raw scalar values.
    """

    plt.rcParams.update(STYLE)
    sns.set_theme(context="paper", style="ticks", rc=STYLE)
    labels = run_labels(df)
    runs = sorted(df["run"].unique())
    ncols = 2
    nrows = int(np.ceil(len(specs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.8, 3.85 * nrows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()

    for ax, spec in zip(axes, specs):
        sub = get_tag(df, spec.tag)
        if sub.empty:
            ax.set_title(spec.label)
            ax.text(0.5, 0.5, "not logged", transform=ax.transAxes, ha="center", va="center")
            continue

        plotted_arrays: list[np.ndarray] = []
        for idx, run in enumerate(runs):
            r_df = sub[sub["run"] == run]
            if r_df.empty:
                continue
            x = r_df["step"].to_numpy(dtype=float)
            y = r_df["value"].to_numpy(dtype=float)
            y_s = smooth(y)
            plotted_arrays.append(y_s)
            color = SEED_COLORS[idx % len(SEED_COLORS)]
            ax.plot(x, y_s, color=color, linewidth=1.35, alpha=0.82, label=labels[run])
            ax.scatter(x[-1], y_s[-1], color=color, s=26, zorder=4, edgecolor="white", linewidth=0.6)

        stats = aligned_mean_std(df, spec.tag)
        if not stats.empty:
            x = stats["step"].to_numpy(dtype=float)
            mean = smooth(stats["mean"].to_numpy(dtype=float))
            ax.plot(
                x,
                mean,
                color=MEAN_COLOR,
                linewidth=2.0,
                alpha=0.58,
                label="mean",
                zorder=4,
            )
            plotted_arrays.append(mean)

        ax.set_title(spec.label)
        ax.set_xlabel("Training iteration")
        ax.set_ylabel(spec.ylabel)
        ax.legend(loc="best", ncol=2, fontsize=8.8)
        set_pretty_ylim(
            ax,
            plotted_arrays,
            high_pct=98.5 if "Termination" in spec.tag else 99.0,
            annotate_clip="Termination" in spec.tag,
        )

    for ax in axes[len(specs) :]:
        ax.axis("off")

    fig.suptitle(title, fontsize=15, fontweight="semibold", x=0.01, ha="left")
    fig.text(
        0.01,
        0.965,
        "Colored curves show individual seeds; black curve shows the seed mean. Traces use a centered 101-iteration rolling mean for readability.",
        fontsize=8.6,
        color="#64748B",
        ha="left",
        va="top",
    )
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def plot_endpoint_comparison(df: pd.DataFrame, out: Path) -> None:
    plt.rcParams.update(STYLE)
    sns.set_theme(context="paper", style="ticks", rc=STYLE)
    labels = run_labels(df)
    rows = []
    for run, r_df in df.groupby("run"):
        for spec in ENDPOINT_SPECS + TERMINATIONS:
            sub = r_df[r_df["tag"] == spec.tag].sort_values("step")
            if sub.empty:
                continue
            rows.append(
                {
                    "run": run,
                    "seed": labels[run],
                    "tag": spec.tag,
                    "label": spec.label,
                    "value": float(sub.iloc[-1]["value"]),
                    "ylabel": spec.ylabel,
                    "color": spec.color,
                }
            )
    endpoint = pd.DataFrame(rows)
    endpoint.to_csv(out / "04_final_seed_endpoint_values.csv", index=False)
    if endpoint.empty:
        return

    specs = ENDPOINT_SPECS + TERMINATIONS
    ncols = 3
    nrows = int(np.ceil(len(specs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 3.15 * nrows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, spec in zip(axes, specs):
        sub = endpoint[endpoint["tag"] == spec.tag].copy()
        if sub.empty:
            ax.axis("off")
            continue
        sub = sub.sort_values("seed")
        x = np.arange(len(sub))
        colors = [SEED_COLORS[i % len(SEED_COLORS)] for i in range(len(sub))]
        ax.scatter(x, sub["value"], s=72, color=colors, edgecolor="white", linewidth=0.8, zorder=3)
        mean = float(sub["value"].mean())
        ax.axhline(mean, color=MEAN_COLOR, linewidth=1.4, alpha=0.7, label="mean")
        for xi, value in zip(x, sub["value"]):
            ax.vlines(xi, mean, value, color="#94A3B8", linewidth=1.1, alpha=0.8)
        ax.set_xticks(x, sub["seed"], rotation=0)
        ax.set_title(spec.label)
        ax.set_ylabel(spec.ylabel)
        set_pretty_ylim(ax, [sub["value"].to_numpy(dtype=float)], high_pct=100, low_pct=0)
    for ax in axes[len(specs) :]:
        ax.axis("off")
    fig.suptitle("Final Checkpoint Seed-to-Seed Differences", fontsize=16, fontweight="semibold", x=0.01, ha="left")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"04_final_seed_endpoint_comparison.{ext}")
    plt.close(fig)


def final_metric_table(df: pd.DataFrame, specs: list[SeriesSpec]) -> pd.DataFrame:
    rows = []
    labels = run_labels(df)
    for run, r_df in df.groupby("run"):
        for spec in specs:
            sub = r_df[r_df["tag"] == spec.tag].sort_values("step")
            if sub.empty:
                continue
            rows.append(
                {
                    "run": run,
                    "seed": labels[run],
                    "tag": spec.tag,
                    "label": spec.label,
                    "ylabel": spec.ylabel,
                    "value": float(sub.iloc[-1]["value"]),
                    "step": int(sub.iloc[-1]["step"]),
                    "color": spec.color,
                }
            )
    return pd.DataFrame(rows)


def reference_final_values(reference_df: pd.DataFrame | None, specs: list[SeriesSpec]) -> dict[str, float]:
    if reference_df is None or reference_df.empty:
        return {}
    out: dict[str, float] = {}
    for spec in specs:
        sub = reference_df[reference_df["tag"] == spec.tag].sort_values("step")
        if not sub.empty:
            out[spec.tag] = float(sub.iloc[-1]["value"])
    return out


def plot_specs_ci(df: pd.DataFrame, specs: list[SeriesSpec], title: str, out: Path, name: str) -> None:
    """Mean curve with 95% confidence interval over seeds.

    This is not a replacement for seed traces. With n=3, the t-interval is
    intentionally wide; the point is to show uncertainty honestly.
    """

    plt.rcParams.update(STYLE)
    sns.set_theme(context="paper", style="ticks", rc=STYLE)
    fig, axes = plt.subplots(1, len(specs), figsize=(5.1 * len(specs), 4.1), constrained_layout=True)
    if len(specs) == 1:
        axes = [axes]
    export_rows = []
    for ax, spec in zip(axes, specs):
        stats = aligned_mean_std(df, spec.tag)
        if stats.empty:
            ax.set_title(spec.label)
            ax.text(0.5, 0.5, "not logged", transform=ax.transAxes, ha="center", va="center")
            continue
        x = stats["step"].to_numpy(dtype=float)
        mean_raw = stats["mean"].to_numpy(dtype=float)
        ci_raw = stats["ci95"].to_numpy(dtype=float)
        mean = smooth(mean_raw, window=MEAN_STD_SMOOTH_WINDOW)
        ci = smooth(ci_raw, window=MEAN_STD_SMOOTH_WINDOW)
        lower = mean - ci
        upper = mean + ci
        ax.plot(x, mean, color=spec.color, linewidth=2.15, label="mean")
        ax.fill_between(x, lower, upper, color=spec.color, alpha=0.22, linewidth=0, label="95% CI")
        ax.set_title(spec.label)
        ax.set_xlabel("Training iteration")
        ax.set_ylabel(spec.ylabel)
        ax.legend(loc="best")
        set_pretty_ylim(
            ax,
            [lower, upper],
            high_pct=98.5 if "Termination" in spec.tag else 99.0,
            annotate_clip="Termination" in spec.tag,
        )
        for _, row in stats.iterrows():
            export_rows.append(
                {
                    "plot": name,
                    "tag": spec.tag,
                    "label": spec.label,
                    "step": row["step"],
                    "mean": row["mean"],
                    "std": row["std"],
                    "sem": row["sem"],
                    "ci95": row["ci95"],
                    "n": row["n"],
                }
            )
    fig.suptitle(title, fontsize=15, fontweight="semibold", x=0.01, ha="left")
    fig.text(
        0.01,
        0.965,
        "95% confidence intervals use Student-t over seeds. With n=3, these are descriptive uncertainty bands, not high-power significance tests.",
        fontsize=8.6,
        color="#64748B",
        ha="left",
        va="top",
    )
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    if export_rows:
        pd.DataFrame(export_rows).to_csv(out / f"{name}.csv", index=False)


def plot_final_ci_vs_reference(
    df: pd.DataFrame,
    out: Path,
    reference_df: pd.DataFrame | None = None,
) -> None:
    specs = ENDPOINT_SPECS + TERMINATIONS
    final = final_metric_table(df, specs)
    if final.empty:
        return
    ref_values = reference_final_values(reference_df, specs)
    rows = []
    for spec in specs:
        sub = final[final["tag"] == spec.tag]
        if sub.empty:
            continue
        values = sub["value"].to_numpy(dtype=float)
        n = len(values)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if n > 1 else 0.0
        sem = std / float(np.sqrt(max(n, 1)))
        ci95 = t_crit_95(n) * sem
        rows.append(
            {
                "tag": spec.tag,
                "label": spec.label,
                "ylabel": spec.ylabel,
                "mean": mean,
                "std": std,
                "sem": sem,
                "ci95": ci95,
                "ci95_low": mean - ci95,
                "ci95_high": mean + ci95,
                "n": n,
                "reference": ref_values.get(spec.tag, np.nan),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "09_final_metric_95ci_summary.csv", index=False)

    ncols = 3
    nrows = int(np.ceil(len(specs) / ncols))
    plt.rcParams.update(STYLE)
    sns.set_theme(context="paper", style="ticks", rc=STYLE)
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.8, 3.15 * nrows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, spec in zip(axes, specs):
        sub = final[final["tag"] == spec.tag].sort_values("seed")
        stat = summary[summary["tag"] == spec.tag]
        if sub.empty or stat.empty:
            ax.axis("off")
            continue
        stat_row = stat.iloc[0]
        x_seed = np.linspace(-0.18, 0.18, len(sub))
        colors = [SEED_COLORS[i % len(SEED_COLORS)] for i in range(len(sub))]
        ax.scatter(x_seed, sub["value"], s=54, color=colors, edgecolor="white", linewidth=0.8, zorder=4, label="seeds")
        ax.errorbar(
            [0.0],
            [stat_row["mean"]],
            yerr=[[stat_row["ci95"]], [stat_row["ci95"]]],
            fmt="D",
            markersize=6.5,
            color=MEAN_COLOR,
            ecolor=MEAN_COLOR,
            elinewidth=1.8,
            capsize=5,
            label="mean ± 95% CI",
            zorder=5,
        )
        if np.isfinite(stat_row["reference"]):
            ax.axhline(
                stat_row["reference"],
                color="#64748B",
                linewidth=1.5,
                linestyle=(0, (4, 3)),
                label="original 20k",
            )
        ax.set_xlim(-0.35, 0.35)
        ax.set_xticks([0], ["3 seeds"])
        ax.set_title(spec.label)
        ax.set_ylabel(spec.ylabel)
        arrays = [sub["value"].to_numpy(dtype=float), np.array([stat_row["ci95_low"], stat_row["ci95_high"]])]
        if np.isfinite(stat_row["reference"]):
            arrays.append(np.array([stat_row["reference"]], dtype=float))
        set_pretty_ylim(ax, arrays, high_pct=100, low_pct=0)
    for ax in axes[len(specs) :]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.995, 0.995), fontsize=8.8)
    fig.suptitle("Final Metrics with 95% Confidence Intervals", fontsize=16, fontweight="semibold", x=0.01, ha="left")
    fig.text(
        0.01,
        0.965,
        "Exploratory inference only: n=3 seeds, Student-t intervals. A dashed line marks the original selected 20k run where available.",
        fontsize=8.6,
        color="#64748B",
        ha="left",
        va="top",
    )
    for ext in ("png", "pdf"):
        fig.savefig(out / f"09_final_metric_95ci_vs_original.{ext}")
    plt.close(fig)

    if ref_values:
        effect_rows = []
        for _, row in summary.iterrows():
            ref = row["reference"]
            if not np.isfinite(ref) or abs(ref) < 1e-9:
                continue
            effect_rows.append(
                {
                    "label": row["label"],
                    "tag": row["tag"],
                    "relative_effect": (row["mean"] - ref) / abs(ref),
                    "relative_ci_low": (row["ci95_low"] - ref) / abs(ref),
                    "relative_ci_high": (row["ci95_high"] - ref) / abs(ref),
                    "mean": row["mean"],
                    "reference": ref,
                }
            )
        effect = pd.DataFrame(effect_rows)
        effect.to_csv(out / "10_effect_size_vs_original.csv", index=False)
        if not effect.empty:
            plot_df = effect.sort_values("relative_effect")
            fig, ax = plt.subplots(figsize=(10.8, 6.2), constrained_layout=True)
            y = np.arange(len(plot_df))
            x = plot_df["relative_effect"].to_numpy(dtype=float)
            lo = plot_df["relative_ci_low"].to_numpy(dtype=float)
            hi = plot_df["relative_ci_high"].to_numpy(dtype=float)
            xerr = np.vstack([x - lo, hi - x])
            colors = ["#DC2626" if v < 0 else "#059669" for v in x]
            ax.errorbar(x, y, xerr=xerr, fmt="none", ecolor="#94A3B8", elinewidth=1.5, capsize=3, zorder=1)
            ax.scatter(x, y, s=62, color=colors, edgecolor="white", linewidth=0.8, zorder=3)
            ax.axvline(0, color=MEAN_COLOR, linewidth=1.2)
            ax.set_yticks(y, plot_df["label"])
            ax.set_xlabel("Relative difference of 3-seed mean vs original selected 20k run")
            ax.set_title("Effect Size vs Original Baseline")
            ax.xaxis.set_major_formatter(lambda val, _: f"{val * 100:.0f}%")
            ax.text(
                0.99,
                0.02,
                "Intervals are propagated from the 3-seed 95% CI; the original baseline is a single run, not a population estimate.",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.6,
                color="#64748B",
            )
            for ext in ("png", "pdf"):
                fig.savefig(out / f"10_effect_size_vs_original.{ext}")
            plt.close(fig)


def plot_seed_delta_vs_seed0(df: pd.DataFrame, out: Path) -> None:
    """Compare replication seeds against seed 0 within the controlled run set."""

    specs = ENDPOINT_SPECS + TERMINATIONS
    final = final_metric_table(df, specs)
    if final.empty:
        return

    rows = []
    for spec in specs:
        sub = final[final["tag"] == spec.tag].copy()
        if sub.empty:
            continue
        seed0 = sub[sub["seed"] == "seed 0"]
        if seed0.empty:
            continue
        baseline = float(seed0.iloc[0]["value"])
        for _, row in sub.iterrows():
            if row["seed"] == "seed 0":
                continue
            value = float(row["value"])
            rows.append(
                {
                    "seed": row["seed"],
                    "tag": spec.tag,
                    "label": spec.label,
                    "ylabel": spec.ylabel,
                    "seed0_value": baseline,
                    "value": value,
                    "absolute_delta": value - baseline,
                    "relative_delta": np.nan if abs(baseline) < 1e-9 else (value - baseline) / abs(baseline),
                }
            )
    delta = pd.DataFrame(rows)
    delta.to_csv(out / "14_seed_delta_vs_seed0.csv", index=False)
    if delta.empty:
        return

    plt.rcParams.update(STYLE)
    sns.set_theme(context="paper", style="ticks", rc=STYLE)

    ordered = [s.label for s in ENDPOINT_SPECS] + [s.label for s in TERMINATIONS]
    plot_df = delta[delta["label"].isin(ordered)].copy()
    plot_df["label"] = pd.Categorical(plot_df["label"], categories=ordered[::-1], ordered=True)
    plot_df = plot_df.sort_values(["label", "seed"])

    fig, ax = plt.subplots(figsize=(11.8, 7.0), constrained_layout=True)
    y_base = np.arange(len(ordered[::-1]))
    label_to_y = {label: idx for idx, label in enumerate(ordered[::-1])}
    offsets = {"seed 1": -0.13, "seed 2": 0.13}
    colors = {"seed 1": SEED_COLORS[1], "seed 2": SEED_COLORS[2]}
    for seed, s_df in plot_df.groupby("seed"):
        y = np.array([label_to_y[str(label)] + offsets.get(seed, 0.0) for label in s_df["label"]])
        x = s_df["relative_delta"].to_numpy(dtype=float) * 100.0
        ax.scatter(x, y, s=68, color=colors.get(seed, "#64748B"), edgecolor="white", linewidth=0.8, label=seed, zorder=3)
        for xi, yi in zip(x, y):
            ax.hlines(yi, 0, xi, color="#CBD5E1", linewidth=1.2, zorder=1)
    ax.axvline(0, color=MEAN_COLOR, linewidth=1.3)
    ax.set_yticks(y_base, ordered[::-1])
    ax.set_xlabel("Final value difference relative to seed 0 (%)")
    ax.set_title("Controlled Replication Differences vs Seed 0")
    ax.legend(loc="lower right")
    ax.xaxis.set_major_formatter(lambda val, _: f"{val:.0f}%")
    ax.text(
        0.01,
        1.015,
        "Seed 0 is the controlled in-experiment reference. This avoids comparing against the historical 20k run with uncertain source-state provenance.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.6,
        color="#64748B",
    )
    for ext in ("png", "pdf"):
        fig.savefig(out / f"14_seed_delta_vs_seed0_relative.{ext}")
    plt.close(fig)

    # Absolute deltas, grouped by metric, are useful for reporting exact units.
    ncols = 3
    nrows = int(np.ceil(len(specs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.8, 3.0 * nrows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, spec in zip(axes, specs):
        sub = delta[delta["tag"] == spec.tag].sort_values("seed")
        if sub.empty:
            ax.axis("off")
            continue
        x = np.arange(len(sub))
        vals = sub["absolute_delta"].to_numpy(dtype=float)
        colors_local = [colors.get(seed, "#64748B") for seed in sub["seed"]]
        ax.bar(x, vals, color=colors_local, edgecolor="white", linewidth=0.8)
        ax.axhline(0, color=MEAN_COLOR, linewidth=1.1)
        ax.set_xticks(x, sub["seed"])
        ax.set_title(spec.label)
        ax.set_ylabel(f"Δ {spec.ylabel}")
        set_pretty_ylim(ax, [vals], floor_zero=False, high_pct=100, low_pct=0)
    for ax in axes[len(specs) :]:
        ax.axis("off")
    fig.suptitle("Absolute Final Metric Differences vs Seed 0", fontsize=16, fontweight="semibold", x=0.01, ha="left")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"15_seed_delta_vs_seed0_absolute.{ext}")
    plt.close(fig)


def plot_variability_summary(df: pd.DataFrame, out: Path) -> None:
    rows = []
    specs = PROGRESS + SKATE_METRICS + TERMINATIONS
    for spec in specs:
        stats = aligned_mean_std(df, spec.tag)
        if stats.empty:
            continue
        # Ignore the first 10% so early random-policy spikes do not dominate
        # the summary; this measures stability after learning has started.
        cutoff = np.nanpercentile(stats["step"], 10)
        late = stats[stats["step"] >= cutoff].copy()
        late["cv"] = late["std"] / late["mean"].abs().replace(0, np.nan)
        rows.append(
            {
                "label": spec.label,
                "tag": spec.tag,
                "mean_std": float(late["std"].mean()),
                "median_cv": float(late["cv"].median(skipna=True)),
                "final_mean": float(stats.iloc[-1]["mean"]),
                "final_std": float(stats.iloc[-1]["std"]),
            }
        )
    variability = pd.DataFrame(rows)
    variability.to_csv(out / "05_seed_variability_summary.csv", index=False)
    if variability.empty:
        return

    plot_df = variability.sort_values("median_cv", ascending=True)
    plt.rcParams.update(STYLE)
    sns.set_theme(context="paper", style="ticks", rc=STYLE)
    fig, ax = plt.subplots(figsize=(10.8, 5.8), constrained_layout=True)
    colors = sns.color_palette("crest", n_colors=len(plot_df))
    ax.barh(plot_df["label"], plot_df["median_cv"], color=colors, edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Median coefficient of variation across seeds")
    ax.set_ylabel("")
    ax.set_title("Where Do Seeds Differ Most?")
    ax.text(
        0.99,
        0.02,
        "Computed after the first 10% of training to avoid startup spikes.",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="#64748B",
    )
    for ext in ("png", "pdf"):
        fig.savefig(out / f"05_seed_variability_summary.{ext}")
    plt.close(fig)


def final_summary(df: pd.DataFrame, out: Path) -> None:
    rows = []
    tags = [s.tag for s in PROGRESS + SKATE_METRICS + TERMINATIONS]
    for run in sorted(df["run"].unique()):
        r_df = df[df["run"] == run]
        row = {"run": run}
        for tag in tags:
            sub = r_df[r_df["tag"] == tag].sort_values("step")
            if not sub.empty:
                row[tag] = float(sub.iloc[-1]["value"])
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "final_summary_by_seed.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/stage1_multiseed"))
    parser.add_argument(
        "--reference-run",
        type=Path,
        default=None,
        help="Optional single-run reference shown as a dashed baseline in significance-style plots.",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    runs = [p for p in args.runs if p.exists()]
    if not runs:
        raise SystemExit("No existing run directories or scalar CSVs provided.")

    df = pd.concat([read_run(p) for p in runs], ignore_index=True)
    reference_df = None
    if args.reference_run is not None and args.reference_run.exists():
        reference_df = read_run(args.reference_run)
    df.to_csv(args.out / "all_scalars_long.csv", index=False)
    final_summary(df, args.out)
    plot_specs(df, PROGRESS, "Stage 1 Multi-Seed Progress", args.out, "01_progress_mean_std")
    plot_specs(df, SKATE_METRICS, "Stage 1 Multi-Seed Skate Metrics", args.out, "02_skate_metrics_mean_std")
    plot_specs(df, TERMINATIONS, "Stage 1 Multi-Seed Termination Causes", args.out, "03_terminations_mean_std")
    plot_specs_ci(df, PROGRESS, "Stage 1 Progress with 95% Confidence Intervals", args.out, "11_progress_mean_95ci")
    plot_specs_ci(
        df,
        SKATE_METRICS,
        "Stage 1 Skate Metrics with 95% Confidence Intervals",
        args.out,
        "12_skate_metrics_mean_95ci",
    )
    plot_specs_ci(
        df,
        TERMINATIONS,
        "Stage 1 Termination Causes with 95% Confidence Intervals",
        args.out,
        "13_terminations_mean_95ci",
    )
    plot_seed_traces(df, PROGRESS, "Stage 1 Progress by Individual Seed", args.out, "06_progress_seed_traces")
    plot_seed_traces(df, SKATE_METRICS, "Skate Mechanics by Individual Seed", args.out, "07_skate_metrics_seed_traces")
    plot_seed_traces(df, TERMINATIONS, "Termination Causes by Individual Seed", args.out, "08_terminations_seed_traces")
    plot_endpoint_comparison(df, args.out)
    plot_variability_summary(df, args.out)
    plot_final_ci_vs_reference(df, args.out, reference_df)
    plot_seed_delta_vs_seed0(df, args.out)
    print(f"saved multi-seed plots to {args.out}")


if __name__ == "__main__":
    main()
