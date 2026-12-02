#!/usr/bin/env python3
"""Generate thesis-quality training plots from tensorboard logs.

Usage:
    uv run tools/plot_training.py [LOG_DIR] [--out DIR]

LOG_DIR defaults to the latest run under logs/rsl_rl/k1_skate/.
Plots are saved to LOG_DIR/plots/ (or --out if given).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from tbparse import SummaryReader

matplotlib.use("Agg")

# ── Thesis style ���─────────────────────────────────────────────────────────────

# Custom palette: high-contrast but desaturated, designed to hold up under
# colour-print and grayscale photocopying. Order chosen so the first six are
# the most distinct in luminance for stacked plots.
_PALETTE = [
    "#2E5BFF",  # cobalt
    "#FF6B35",  # sunset
    "#1AAE9F",  # teal
    "#B847CA",  # violet
    "#F2C744",  # amber
    "#3D4D5C",  # slate
    "#E94560",  # coral
    "#00B894",  # mint
    "#7B5BA6",  # iris
    "#9C5A2A",  # bronze
    "#F08080",  # salmon
    "#5D6D7E",  # graphite
]

STYLE = {
    "figure.figsize": (7.2, 4.2),
    "figure.dpi": 300,
    "figure.facecolor": "white",
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.06,
    "figure.constrained_layout.w_pad": 0.08,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "savefig.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "semibold",
    "axes.titlepad": 8,
    "axes.titlelocation": "left",
    "axes.labelsize": 10.5,
    "axes.labelpad": 4,
    "axes.linewidth": 0.9,
    "axes.edgecolor": "#3D4D5C",
    "axes.facecolor": "#FAFBFC",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.color": "#3D4D5C",
    "ytick.color": "#3D4D5C",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "legend.fontsize": 9,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#D5DBE0",
    "legend.facecolor": "white",
    "legend.borderpad": 0.5,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.6,
    "legend.columnspacing": 1.2,
    "legend.borderaxespad": 0.5,
    "axes.grid": True,
    "axes.grid.which": "major",
    "axes.axisbelow": True,
    "grid.color": "#D5DBE0",
    "grid.alpha": 0.65,
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.7,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "lines.antialiased": True,
    "patch.antialiased": True,
    "axes.prop_cycle": plt.cycler(color=_PALETTE),
    "image.cmap": "viridis",
}

SMOOTH_WINDOW = 7

_TITLE_COLOR = "#1F2933"
_FILL_ALPHA = 0.10


def _stylize_axes(ax):
    """Per-axes polish that rcParams cannot fully express."""
    ax.title.set_color(_TITLE_COLOR)
    ax.tick_params(axis="both", which="both", direction="out", color="#9AA5B1")
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#B0BAC4")
    ax.set_axisbelow(True)


def _polish_figure(fig, suptitle: str | None = None):
    """Apply consistent suptitle and per-axes treatment."""
    for ax in fig.axes:
        _stylize_axes(ax)
    if suptitle:
        fig.suptitle(
            suptitle,
            fontsize=14,
            fontweight="semibold",
            color=_TITLE_COLOR,
            y=1.01,
        )


def smooth(y: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    if len(y) < window:
        return y
    kernel = np.ones(window) / window
    return np.convolve(y, kernel, mode="same")


def get_series(df, tag: str):
    sub = df[df["tag"] == tag].sort_values("step")
    return sub["step"].values, sub["value"].values


def set_robust_ylim(ax, values: list[np.ndarray], *, floor_zero: bool = True):
    """Use percentile limits so one spike does not flatten the whole figure."""
    finite = [v[np.isfinite(v)] for v in values if len(v) > 0]
    if not finite:
        return
    joined = np.concatenate(finite)
    if len(joined) == 0:
        return
    lo = float(np.nanpercentile(joined, 2))
    hi = float(np.nanpercentile(joined, 98))
    if floor_zero:
        lo = min(0.0, lo)
    if hi <= lo:
        hi = lo + 1.0
    pad = 0.08 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)


def save(fig, out_dir: Path, name: str):
    for ax in fig.axes:
        _stylize_axes(ax)
    for fmt in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{fmt}")
    plt.close(fig)
    print(f"  saved {name}")


def export_scalars(df, out: Path):
    """Save the raw TensorBoard scalar table used for all thesis plots."""
    df.sort_values(["tag", "step"]).to_csv(out / "scalars.csv", index=False)
    tags = "\n".join(sorted(df["tag"].unique()))
    (out / "scalar_tags.txt").write_text(tags + "\n")
    print("  saved scalars.csv")
    print("  saved scalar_tags.txt")


# ── Plot definitions ─────��────────────────────��───────────────────────────────


def plot_reward_and_episode_length(df, out: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))

    steps, reward = get_series(df, "Train/mean_reward")
    ax1.plot(steps, smooth(reward), color="C0", label="Mean reward")
    ax1.fill_between(steps, reward, alpha=0.10, color="C0")
    ax1.set_xlabel("Training Steps")
    ax1.set_ylabel("Mean Episode Reward")
    ax1.set_title("(a) Total Reward")
    ax1.legend()

    steps, ep_len = get_series(df, "Train/mean_episode_length")
    ax2.plot(steps, smooth(ep_len), color="C1", label="Mean episode length")
    ax2.fill_between(steps, ep_len, alpha=0.10, color="C1")
    ax2.set_xlabel("Training Steps")
    ax2.set_ylabel("Steps per Episode")
    ax2.set_title("(b) Episode Length")
    ax2.legend()

    fig.suptitle("Training Progress", fontsize=13, y=1.02)
    save(fig, out,"01_reward_and_episode_length")


def plot_skateboard_rewards(df, out: Path):
    tags = {
        "Episode_Reward/board_distance_gated": "Board distance gated",
        "Episode_Reward/grounded_body_progress": "Grounded body progress",
        "Episode_Reward/xor_stance_bonus": "XOR stance bonus",
        "Episode_Reward/any_foot_near_ground": "Off-board foot near ground",
        "Episode_Reward/offboard_foot_recovery_height": "Off-board foot recovery height",
        "Episode_Reward/offboard_foot_flatness": "Off-board foot flatness",
        "Episode_Reward/standing_still_on_board": "Standing still penalty",
        "Episode_Reward/board_wrong_way": "Board wrong-way penalty",
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (tag, label) in enumerate(tags.items()):
        steps, vals = get_series(df, tag)
        if len(steps) == 0:
            continue
        ax.plot(steps, smooth(vals), label=label, color=f"C{i}")

    ax.set_xlabel("Training Steps")
    ax.set_ylabel("Reward Component (per step)")
    ax.set_title("Skateboard-Specific Reward Components")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, out,"02_skateboard_rewards")


def plot_skate_metrics(df, out: Path):
    tags = {
        "Episode_Metrics/board_forward_speed_mps": "Board forward speed (m/s)",
        "Episode_Metrics/grounded_body_progress_mps": "Grounded progress (m/s)",
        "Episode_Metrics/trunk_forward_velocity_mps": "Trunk forward velocity (m/s)",
        "Episode_Metrics/xor_stance_rate": "XOR stance rate",
        "Episode_Metrics/offboard_foot_near_ground_rate": "Off-board foot near ground",
        "Episode_Metrics/offboard_foot_height_m": "Off-board foot height (m)",
        "Episode_Metrics/offboard_foot_flatness_error": "Off-board foot flatness error",
        "Episode_Metrics/offboard_foot_yaw_error_abs": "Off-board foot yaw error (rad)",
        "Episode_Metrics/offboard_ground_knee_velocity_abs": "Ground-leg knee velocity (rad/s)",
        "Episode_Metrics/board_contact_rate": "Board contact rate",
        "Episode_Metrics/ground_contact_rate": "Ground contact rate",
        "Episode_Metrics/robot_board_yaw_diff_abs": "Robot-board yaw diff (rad)",
        "Episode_Metrics/onboard_foot_yaw_error_abs": "Board-foot yaw error (rad)",
    }
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for i, (tag, label) in enumerate(tags.items()):
        steps, vals = get_series(df, tag)
        if len(steps) == 0:
            continue
        ax.plot(steps, smooth(vals), label=label, color=f"C{i}")

    ax.set_xlabel("Training Steps")
    ax.set_ylabel("Episode Metric")
    ax.set_title("Skate Task Metrics")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, out,"03_skate_metrics")


def plot_stage2_propulsion(df, out: Path):
    """Stage 2 paper figure: propulsion speed vs stance/recovery rates."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))

    for tag, label, color in [
        ("Episode_Metrics/board_forward_speed_mps", "Board forward speed", "C0"),
        (
            "Episode_Metrics/grounded_body_progress_mps",
            "Grounded body progress",
            "C1",
        ),
        (
            "Episode_Metrics/trunk_forward_velocity_mps",
            "Trunk forward velocity",
            "C2",
        ),
    ]:
        steps, vals = get_series(df, tag)
        if len(steps) == 0:
            continue
        ax1.plot(steps, smooth(vals), label=label, color=color)

    ax1.set_xlabel("Training Steps")
    ax1.set_ylabel("Velocity (m/s)")
    ax1.set_title("(a) Propulsion Speeds")
    ax1.legend()

    for tag, label, color in [
        ("Episode_Metrics/xor_stance_rate", "XOR stance", "C3"),
        (
            "Episode_Metrics/offboard_foot_near_ground_rate",
            "Off-board foot near ground",
            "C4",
        ),
        ("Episode_Metrics/offboard_foot_height_m", "Off-board foot height", "C7"),
        (
            "Episode_Metrics/offboard_foot_flatness_error",
            "Foot flatness error",
            "C8",
        ),
        (
            "Episode_Metrics/offboard_foot_yaw_error_abs",
            "Off-board foot yaw error",
            "C9",
        ),
        (
            "Episode_Metrics/offboard_ground_knee_velocity_abs",
            "Ground knee velocity",
            "C10",
        ),
        ("Episode_Metrics/board_contact_rate", "Board contact", "C5"),
        ("Episode_Metrics/ground_contact_rate", "Ground contact", "C6"),
    ]:
        steps, vals = get_series(df, tag)
        if len(steps) == 0:
            continue
        ax2.plot(steps, smooth(vals), label=label, color=color)

    ax2.set_xlabel("Training Steps")
    ax2.set_ylabel("Rate")
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_title("(b) Stance and Contact Rates")
    ax2.legend()

    fig.suptitle("Stage 2 Propulsion and Stance Development", fontsize=13, y=1.02)
    save(fig, out,"10_stage2_propulsion")


def plot_stage2_gait_quality(df, out: Path):
    """Paper figure: gait mechanics without mixing incompatible units."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    ax_speed, ax_rates, ax_feet, ax_orient = axes.flatten()

    speed_vals = []
    for tag, label, color in [
        ("Episode_Metrics/board_forward_speed_mps", "Board forward", "C0"),
        ("Episode_Metrics/grounded_body_progress_mps", "Grounded progress", "C1"),
        ("Episode_Metrics/trunk_forward_velocity_mps", "Trunk forward", "C2"),
        ("Episode_Metrics/board_lateral_speed_mps", "Board lateral", "C3"),
    ]:
        steps, vals = get_series(df, tag)
        if len(steps) == 0:
            continue
        y = smooth(vals)
        speed_vals.append(y)
        ax_speed.plot(steps, y, label=label, color=color)
    set_robust_ylim(ax_speed, speed_vals)
    ax_speed.set_title("(a) Useful Speed vs Sideways Drift")
    ax_speed.set_xlabel("Training Steps")
    ax_speed.set_ylabel("m/s")
    if ax_speed.get_legend_handles_labels()[0]:
        ax_speed.legend()

    rate_vals = []
    for tag, label, color in [
        ("Episode_Metrics/xor_stance_rate", "XOR stance", "C4"),
        ("Episode_Metrics/offboard_foot_near_ground_rate", "Off-board near ground", "C5"),
        ("Episode_Metrics/offboard_foot_recovery_rate", "Recovery lift", "C6"),
        ("Episode_Metrics/board_contact_rate", "Board contact", "C7"),
        ("Episode_Metrics/ground_contact_rate", "Ground contact", "C8"),
    ]:
        steps, vals = get_series(df, tag)
        if len(steps) == 0:
            continue
        y = smooth(vals)
        rate_vals.append(y)
        ax_rates.plot(steps, y, label=label, color=color)
    ax_rates.set_ylim(-0.03, 1.03)
    ax_rates.set_title("(b) Stance / Recovery Duty Cycle")
    ax_rates.set_xlabel("Training Steps")
    ax_rates.set_ylabel("Rate")
    if ax_rates.get_legend_handles_labels()[0]:
        ax_rates.legend()

    foot_vals = []
    for tag, label, color in [
        ("Episode_Metrics/offboard_foot_height_m", "Mean off-board height", "C0"),
        ("Episode_Metrics/offboard_foot_swing_clearance_m", "Swing clearance", "C1"),
        ("Episode_Metrics/offboard_foot_trailing_distance_m", "Trailing distance", "C2"),
        ("Episode_Metrics/offboard_foot_lateral_offset_m", "Lateral offset", "C3"),
    ]:
        steps, vals = get_series(df, tag)
        if len(steps) == 0:
            continue
        y = smooth(vals)
        foot_vals.append(y)
        ax_feet.plot(steps, y, label=label, color=color)
    set_robust_ylim(ax_feet, foot_vals)
    ax_feet.set_title("(c) Foot Path Geometry")
    ax_feet.set_xlabel("Training Steps")
    ax_feet.set_ylabel("m")
    if ax_feet.get_legend_handles_labels()[0]:
        ax_feet.legend()

    orient_vals = []
    for tag, label, color in [
        ("Episode_Metrics/offboard_foot_yaw_error_abs", "Off-board yaw", "C4"),
        ("Episode_Metrics/onboard_foot_yaw_error_abs", "Board-foot yaw", "C5"),
        ("Episode_Metrics/offboard_foot_flatness_error", "Side-edge error", "C6"),
        ("Episode_Metrics/robot_board_yaw_diff_abs", "Robot-board yaw", "C7"),
    ]:
        steps, vals = get_series(df, tag)
        if len(steps) == 0:
            continue
        y = smooth(vals)
        orient_vals.append(y)
        ax_orient.plot(steps, y, label=label, color=color)
    set_robust_ylim(ax_orient, orient_vals)
    ax_orient.set_title("(d) Alignment / Contact Quality")
    ax_orient.set_xlabel("Training Steps")
    ax_orient.set_ylabel("rad or unitless")
    if ax_orient.get_legend_handles_labels()[0]:
        ax_orient.legend()

    fig.suptitle("Skate Gait Quality Diagnostics", fontsize=14, y=1.02)
    save(fig, out,"12_stage2_gait_quality")


def plot_stage2_safety(df, out: Path):
    """Stage 2 paper figure: alignment and exploit-guard terminations."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))

    steps, yaw = get_series(df, "Episode_Metrics/robot_board_yaw_diff_abs")
    if len(steps) > 0:
        ax1.plot(steps, smooth(yaw), color="C0", label="Yaw difference")
        ax1.axhline(0.4, color="0.35", linestyle="--", linewidth=1.0, label="Limit")
    ax1.set_xlabel("Training Steps")
    ax1.set_ylabel("Absolute yaw difference (rad)")
    ax1.set_title("(a) Robot-Board Alignment")
    ax1.legend()

    for tag, label, color in [
        (
            "Episode_Metrics/onboard_foot_yaw_error_abs",
            "Board-foot yaw error",
            "C5",
        ),
        ("Episode_Termination/board_foot_displaced", "Foot displaced", "C1"),
        ("Episode_Termination/robot_board_yaw_misaligned", "Yaw misaligned", "C2"),
        ("Episode_Termination/both_feet_on_board", "Both feet on board", "C3"),
        ("Episode_Termination/board_out_of_bounds", "Board out of bounds", "C4"),
    ]:
        steps, vals = get_series(df, tag)
        if len(steps) == 0:
            continue
        ax2.plot(steps, smooth(vals), label=label, color=color)

    ax2.set_xlabel("Training Steps")
    ax2.set_ylabel("Terminations per Iteration")
    ax2.set_title("(b) Safety / Exploit Guards")
    ax2.legend()

    fig.suptitle("Stage 2 Stability Diagnostics", fontsize=13, y=1.02)
    save(fig, out,"11_stage2_safety")


def plot_termination_evolution(df, out: Path):
    """Paper figure: how failure causes change during training."""
    groups = [
        (
            "Posture / Balance",
            [
                ("Episode_Termination/trunk_too_low", "Trunk too low", "C0"),
                ("Episode_Termination/fell_over", "Fell over", "C1"),
                ("Episode_Termination/board_inverted", "Board inverted", "C2"),
                ("Episode_Termination/spinning_out", "Spinning out", "C3"),
            ],
        ),
        (
            "Skate-Specific Failure Modes",
            [
                ("Episode_Termination/board_out_of_bounds", "Board out of bounds", "C4"),
                ("Episode_Termination/board_foot_displaced", "Board foot displaced", "C5"),
                ("Episode_Termination/robot_board_yaw_misaligned", "Yaw misaligned", "C6"),
                ("Episode_Termination/both_feet_on_board", "Both feet on board", "C7"),
            ],
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharex=True)
    for ax, (title, series) in zip(axes, groups, strict=True):
        plotted = []
        for tag, label, color in series:
            steps, vals = get_series(df, tag)
            if len(steps) == 0:
                continue
            y = smooth(vals)
            plotted.append(y)
            ax.plot(steps, y, label=label, color=color)
        set_robust_ylim(ax, plotted)
        ax.set_title(title)
        ax.set_xlabel("Training Steps")
        ax.set_ylabel("Terminations / iteration")
        ax.legend()

    fig.suptitle("Episode Termination Causes Over Training", fontsize=14, y=1.03)
    save(fig, out,"13_termination_evolution")


def plot_regularization_rewards(df, out: Path):
    tags = {
        "Episode_Reward/upright": "Upright posture",
        "Episode_Reward/pose": "Pose tracking",
        "Episode_Reward/action_rate_l2": "Action rate (penalty)",
        "Episode_Reward/dof_pos_limits": "Joint limits (penalty)",
        "Episode_Reward/self_collisions": "Self-collisions (penalty)",
        "Episode_Reward/body_ang_vel": "Body ang. vel. (penalty)",
        "Episode_Reward/angular_momentum": "Angular momentum (penalty)",
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (tag, label) in enumerate(tags.items()):
        steps, vals = get_series(df, tag)
        if len(steps) == 0:
            continue
        ax.plot(steps, smooth(vals), label=label, color=f"C{i}")

    ax.set_xlabel("Training Steps")
    ax.set_ylabel("Reward Component (per step)")
    ax.set_title("Regularization Reward Components")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, out,"04_regularization_rewards")


def plot_velocity_tracking(df, out: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))

    steps, xy_err = get_series(df, "Metrics/twist/error_vel_xy")
    ax1.plot(steps, smooth(xy_err), color="C0")
    ax1.fill_between(steps, xy_err, alpha=0.10, color="C0")
    ax1.set_xlabel("Training Steps")
    ax1.set_ylabel("Velocity Error (m/s)")
    ax1.set_title("(a) Board Linear Velocity Error")

    steps, yaw_err = get_series(df, "Metrics/twist/error_vel_yaw")
    ax2.plot(steps, smooth(yaw_err), color="C2")
    ax2.fill_between(steps, yaw_err, alpha=0.10, color="C2")
    ax2.set_xlabel("Training Steps")
    ax2.set_ylabel("Angular Velocity Error (rad/s)")
    ax2.set_title("(b) Board Yaw Rate Error")

    fig.suptitle("Velocity Command Tracking Accuracy", fontsize=13, y=1.02)
    save(fig, out,"05_velocity_tracking_error")


def plot_terminations(df, out: Path):
    tags = {
        "Episode_Termination/time_out": "Time-out",
        "Episode_Termination/fell_over": "Fell over",
        "Episode_Termination/robot_far_from_board": "Left board",
        "Episode_Termination/board_out_of_bounds": "Board OOB",
        "Episode_Termination/trunk_too_low": "Trunk too low",
        "Episode_Termination/board_inverted": "Board inverted",
        "Episode_Termination/robot_board_yaw_misaligned": "Yaw misaligned",
        "Episode_Termination/board_foot_displaced": "Board foot displaced",
        "Episode_Termination/both_feet_on_board": "Both feet on board",
    }
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottom = None
    stacked = []
    colors = sns.color_palette("tab10", len(tags)).as_hex()
    for (tag, label), color in zip(tags.items(), colors):
        steps, vals = get_series(df, tag)
        if len(steps) == 0:
            continue
        smoothed = smooth(vals)
        if bottom is None:
            ax.fill_between(steps, 0, smoothed, label=label, alpha=0.7, color=color)
            bottom = smoothed.copy()
        else:
            ax.fill_between(
                steps, bottom, bottom + smoothed, label=label, alpha=0.7, color=color
            )
            bottom += smoothed
        stacked.append(bottom.copy())

    ax.set_xlabel("Training Steps")
    ax.set_ylabel("Terminations per Iteration")
    ax.set_title("Episode Termination Causes")
    set_robust_ylim(ax, stacked)
    ax.legend(loc="upper right")
    save(fig, out,"06_terminations")


def plot_curriculum(df, out: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))

    for tag, label, color in [
        ("Curriculum/command_vel/lin_vel_x_max", "lin_vel_x max", "C0"),
        ("Curriculum/command_vel/lin_vel_x_min", "lin_vel_x min", "C0"),
        ("Curriculum/command_vel/lin_vel_y_max", "lin_vel_y max", "C1"),
        ("Curriculum/command_vel/lin_vel_y_min", "lin_vel_y min", "C1"),
        ("Curriculum/command_vel/ang_vel_z_max", "ang_vel_z max", "C2"),
        ("Curriculum/command_vel/ang_vel_z_min", "ang_vel_z min", "C2"),
    ]:
        steps, vals = get_series(df, tag)
        if len(steps) == 0:
            continue
        ls = "--" if "min" in label else "-"
        ax1.plot(steps, vals, label=label, color=color, linestyle=ls)

    ax1.set_xlabel("Training Steps")
    ax1.set_ylabel("Velocity Range (m/s or rad/s)")
    ax1.set_title("(a) Command Velocity Curriculum")
    ax1.legend(ncol=2, fontsize=8)

    steps, stage = get_series(df, "Curriculum/reset_difficulty/stage")
    if len(steps) > 0:
        ax2.step(steps, stage, color="C3", where="post")
        ax2.set_xlabel("Training Steps")
        ax2.set_ylabel("Difficulty Stage")
        ax2.set_title("(b) Reset Difficulty Curriculum")
        ax2.set_yticks(range(int(stage.max()) + 1))

    fig.suptitle("Training Curriculum Progression", fontsize=13, y=1.02)
    save(fig, out,"07_curriculum")


def plot_loss_and_lr(df, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, tag, title, color in [
        (axes[0], "Loss/value", "Value Loss", "C0"),
        (axes[1], "Loss/surrogate", "Surrogate Loss (PPO)", "C1"),
        (axes[2], "Loss/learning_rate", "Learning Rate", "C3"),
    ]:
        steps, vals = get_series(df, tag)
        if len(steps) == 0:
            continue
        ax.plot(steps, smooth(vals), color=color)
        ax.fill_between(steps, vals, alpha=0.1, color=color)
        ax.set_xlabel("Training Steps")
        ax.set_title(title)

    fig.suptitle("PPO Training Diagnostics", fontsize=13, y=1.02)
    save(fig, out,"08_ppo_diagnostics")


def plot_performance(df, out: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))

    steps, fps = get_series(df, "Perf/total_fps")
    ax1.plot(steps, smooth(fps), color="C0")
    ax1.set_xlabel("Training Steps")
    ax1.set_ylabel("Steps per Second")
    ax1.set_title("(a) Training Throughput")

    for tag, label, color in [
        ("Perf/collection_time", "Collection", "C1"),
        ("Perf/learning_time", "Learning", "C2"),
    ]:
        steps, vals = get_series(df, tag)
        if len(steps) == 0:
            continue
        ax2.plot(steps, smooth(vals), label=label, color=color)

    ax2.set_xlabel("Training Steps")
    ax2.set_ylabel("Time (s)")
    ax2.set_title("(b) Per-Iteration Timing")
    ax2.legend()

    fig.suptitle("Compute Performance", fontsize=13, y=1.02)
    save(fig, out,"09_performance")


# ── Main ─────────────────��─────────────────────────────────���──────────────────

ALL_PLOTS = [
    plot_reward_and_episode_length,
    plot_skateboard_rewards,
    plot_skate_metrics,
    plot_stage2_propulsion,
    plot_stage2_gait_quality,
    plot_stage2_safety,
    plot_termination_evolution,
    plot_regularization_rewards,
    plot_velocity_tracking,
    plot_terminations,
    plot_curriculum,
    plot_loss_and_lr,
    plot_performance,
]


def find_latest_run(base: Path) -> Path:
    runs = sorted(base.glob("20*"), key=lambda p: p.name)
    if not runs:
        sys.exit(f"No runs found under {base}")
    return runs[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "log_dir",
        nargs="?",
        default=None,
        help="Path to a specific run directory. Default: latest run.",
    )
    parser.add_argument(
        "--experiment",
        default="k1_skate",
        help="Experiment name under logs/rsl_rl/ (default: k1_skate)",
    )
    parser.add_argument("--out", default=None, help="Output directory for plots.")
    parser.add_argument(
        "--step-offset",
        type=int,
        default=0,
        help="Offset scalar steps for staged fine-tunes (e.g. 20000 for Stage 2).",
    )
    args = parser.parse_args()

    if args.log_dir:
        log_dir = Path(args.log_dir)
    else:
        base = Path("logs/rsl_rl") / args.experiment
        if not base.exists():
            sys.exit(f"Experiment directory not found: {base}")
        log_dir = find_latest_run(base)

    out_dir = Path(args.out) if args.out else log_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading logs from: {log_dir}")
    print(f"Saving plots to:   {out_dir}\n")

    reader = SummaryReader(str(log_dir))
    df = reader.scalars
    if df.empty:
        sys.exit("No scalar data found in tensorboard logs.")
    if args.step_offset:
        df = df.copy()
        df["step"] = df["step"] + args.step_offset

    plt.rcParams.update(STYLE)

    export_scalars(df, out_dir)

    for plot_fn in ALL_PLOTS:
        plot_fn(df, out_dir)

    print(f"\nDone — {len(ALL_PLOTS)} figures saved to {out_dir}/")


if __name__ == "__main__":
    main()
