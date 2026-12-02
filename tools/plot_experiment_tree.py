#!/usr/bin/env python3
"""Create a thesis-ready branch diagram for the skate experiments.

The diagram is intentionally hand-laid out: the branch structure is part of the
scientific story, and a force-directed graph tends to obscure that narrative.
Run from the repository root:

    uv run --project tools tools/plot_experiment_tree.py
"""

from __future__ import annotations

import argparse
import csv
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = ROOT / "results" / "experiment_registry.csv"
DEFAULT_OUT = ROOT / "outputs" / "experiment_tree"


STYLE = {
    "figure.dpi": 220,
    "savefig.dpi": 320,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.facecolor": "#F7F4ED",
}


COLORS = {
    "root": {
        "face": "#DDF7E8",
        "edge": "#1B7F4C",
        "title": "#155C38",
        "accent": "#1B7F4C",
    },
    "failed": {
        "face": "#FFE6E0",
        "edge": "#D1495B",
        "title": "#9F2638",
        "accent": "#D1495B",
    },
    "diagnostic": {
        "face": "#FFF1C7",
        "edge": "#B78103",
        "title": "#7C5600",
        "accent": "#B78103",
    },
    "replay": {
        "face": "#E4EEFF",
        "edge": "#2E5BFF",
        "title": "#163EAA",
        "accent": "#2E5BFF",
    },
    "continuation": {
        "face": "#F4E8FF",
        "edge": "#8E44AD",
        "title": "#5B2C6F",
        "accent": "#8E44AD",
    },
}


@dataclass(frozen=True)
class Node:
    key: str
    title: str
    subtitle: str
    outcome: str
    x: float
    y: float
    w: float
    h: float
    kind: str


def read_registry(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return {row["label"]: row for row in csv.DictReader(f)}


def short_checkpoint(registry: dict[str, dict[str, str]], label: str) -> str:
    row = registry.get(label, {})
    policy = row.get("policy_checkpoint", "").strip()
    run_dir = row.get("run_dir", "").strip()
    if policy:
        return policy
    if run_dir:
        return Path(run_dir).name
    return ""


def make_nodes(registry: dict[str, dict[str, str]]) -> list[Node]:
    """Return a fixed, thesis-oriented layout."""

    root_ckpt = short_checkpoint(registry, "stage1_20k_baseline") or "model_20000.pt"
    replay_run = Path(registry.get("stage1_seeded_replay", {}).get("run_dir", "")).name

    return [
        Node(
            key="stage1_20k_baseline",
            title="Stage 1: selected 20k policy",
            subtitle=f"{root_ckpt} | real skating mechanics",
            outcome="Stable but conservative pushes. Clean source for Stage 2.",
            x=0.055,
            y=0.455,
            w=0.265,
            h=0.215,
            kind="root",
        ),
        Node(
            key="stage2a_speed_confidence",
            title="Stage 2a: speed pressure",
            subtitle="Higher progress pressure",
            outcome="Failed: faster scalars, but still tiny shuffling.",
            x=0.395,
            y=0.705,
            w=0.255,
            h=0.155,
            kind="failed",
        ),
        Node(
            key="stage2b_board_foot_alignment",
            title="Stage 2b: board-foot alignment",
            subtitle="Penalize on-board foot yaw",
            outcome="Failed: more upright; foot yaw and conservative stance persisted.",
            x=0.395,
            y=0.505,
            w=0.255,
            h=0.155,
            kind="failed",
        ),
        Node(
            key="stage2c_confident_strokes",
            title="Stage 2c: stacked confidence",
            subtitle="Continuation from Stage 2b",
            outcome="Failed diagnostic: side-foot pushing and stalls.",
            x=0.715,
            y=0.505,
            w=0.245,
            h=0.155,
            kind="continuation",
        ),
        Node(
            key="stage2d_flat_foot",
            title="Stage 2d: flat-foot penalty",
            subtitle="Discourage side-edge contact",
            outcome="Failed: toe-out side-stepping replaced edge contact.",
            x=0.395,
            y=0.305,
            w=0.255,
            h=0.155,
            kind="failed",
        ),
        Node(
            key="stage2f_foot_yaw_control_pilot",
            title="Stage 2f: foot-yaw control",
            subtitle="On-board + off-board yaw penalties",
            outcome="Failed: yaw and OOB returned after brief improvement.",
            x=0.715,
            y=0.305,
            w=0.245,
            h=0.155,
            kind="failed",
        ),
        Node(
            key="stage2e_20k_diagnostic",
            title="Stage 2e: diagnostic branch",
            subtitle="Stage 1 weights + gait metrics",
            outcome="Measured high foot yaw; knee was already active.",
            x=0.395,
            y=0.105,
            w=0.255,
            h=0.155,
            kind="diagnostic",
        ),
        Node(
            key="stage1_seeded_replay",
            title="Seeded Stage 1 replay",
            subtitle=f"Seed 42 + richer logging ({replay_run or 'active run'})",
            outcome="Reproduction/data branch for thesis plots.",
            x=0.715,
            y=0.105,
            w=0.245,
            h=0.155,
            kind="replay",
        ),
    ]


def draw_node(ax, node: Node):
    colors = COLORS[node.kind]
    box = FancyBboxPatch(
        (node.x, node.y),
        node.w,
        node.h,
        boxstyle="round,pad=0.012,rounding_size=0.028",
        linewidth=1.65,
        edgecolor=colors["edge"],
        facecolor=colors["face"],
        zorder=3,
    )
    box.set_path_effects(
        [
            pe.SimplePatchShadow(offset=(2.0, -2.0), alpha=0.16, rho=0.96),
            pe.Normal(),
        ]
    )
    ax.add_patch(box)

    ax.text(
        node.x + 0.018,
        node.y + node.h - 0.036,
        node.title,
        ha="left",
        va="top",
        color=colors["title"],
        fontsize=9.5,
        fontweight="bold",
        zorder=4,
    )
    ax.text(
        node.x + 0.018,
        node.y + node.h - 0.064,
        textwrap.fill(node.subtitle, 31),
        ha="left",
        va="top",
        color="#4C5563",
        fontsize=7.6,
        zorder=4,
    )
    ax.text(
        node.x + 0.018,
        node.y + 0.026,
        textwrap.fill(node.outcome, 33),
        ha="left",
        va="bottom",
        color="#202A36",
        fontsize=8.0,
        linespacing=1.08,
        zorder=4,
    )


def node_center(node: Node, side: str) -> tuple[float, float]:
    if side == "right":
        return node.x + node.w, node.y + node.h * 0.5
    if side == "left":
        return node.x, node.y + node.h * 0.5
    if side == "top":
        return node.x + node.w * 0.5, node.y + node.h
    if side == "bottom":
        return node.x + node.w * 0.5, node.y
    raise ValueError(side)


def draw_arrow(
    ax,
    src: Node,
    dst: Node,
    *,
    src_side: str = "right",
    dst_side: str = "left",
    rad: float = 0.0,
    dashed: bool = False,
):
    color = COLORS[dst.kind]["accent"]
    arrow = FancyArrowPatch(
        node_center(src, src_side),
        node_center(dst, dst_side),
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.55,
        color=color,
        alpha=0.78,
        linestyle=(0, (4, 3)) if dashed else "solid",
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=9,
        shrinkB=9,
        zorder=2,
    )
    ax.add_patch(arrow)


def draw_legend(ax):
    entries = [
        ("Selected root", "root"),
        ("Failed intervention", "failed"),
        ("Diagnostic only", "diagnostic"),
        ("Reproduction/data", "replay"),
        ("Stacked continuation", "continuation"),
    ]
    x0, y0 = 0.055, 0.045
    for i, (label, kind) in enumerate(entries):
        x = x0 + i * 0.182
        colors = COLORS[kind]
        patch = FancyBboxPatch(
            (x, y0),
            0.018,
            0.018,
            boxstyle="round,pad=0.002,rounding_size=0.004",
            facecolor=colors["face"],
            edgecolor=colors["edge"],
            linewidth=1.0,
            zorder=5,
        )
        ax.add_patch(patch)
        ax.text(
            x + 0.025,
            y0 + 0.009,
            label,
            va="center",
            ha="left",
            fontsize=8.8,
            color="#334155",
            zorder=5,
        )


def draw(registry: dict[str, dict[str, str]], out_dir: Path):
    plt.rcParams.update(STYLE)
    out_dir.mkdir(parents=True, exist_ok=True)

    nodes = make_nodes(registry)
    by_key = {node.key: node for node in nodes}

    fig, ax = plt.subplots(figsize=(15.6, 8.8))
    fig.patch.set_facecolor("#F7F4ED")
    ax.set_facecolor("#F7F4ED")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.055,
        0.965,
        "Skate Policy Experiment Branches",
        ha="left",
        va="top",
        fontsize=22,
        fontweight="bold",
        color="#17202A",
    )
    ax.text(
        0.055,
        0.922,
        "The selected 20k Stage 1 policy is the scientific root. Stage 2 branches are evaluated as clean interventions unless marked as continuation-only.",
        ha="left",
        va="top",
        fontsize=10.5,
        color="#475569",
    )

    root = by_key["stage1_20k_baseline"]
    draw_arrow(ax, root, by_key["stage2a_speed_confidence"], rad=0.17)
    draw_arrow(ax, root, by_key["stage2b_board_foot_alignment"], rad=0.03)
    draw_arrow(ax, by_key["stage2b_board_foot_alignment"], by_key["stage2c_confident_strokes"], rad=0.0, dashed=True)
    draw_arrow(ax, root, by_key["stage2d_flat_foot"], rad=-0.03)
    draw_arrow(ax, root, by_key["stage2f_foot_yaw_control_pilot"], rad=-0.12)
    draw_arrow(ax, root, by_key["stage2e_20k_diagnostic"], rad=-0.17)
    draw_arrow(ax, root, by_key["stage1_seeded_replay"], rad=-0.22, dashed=True)

    for node in nodes:
        draw_node(ax, node)

    ax.text(
        0.055,
        0.008,
        "Thesis framing: failed branches are evidence, not clutter. They show which simple reward changes did not improve movement quality.",
        ha="left",
        va="bottom",
        fontsize=9.2,
        color="#475569",
    )
    draw_legend(ax)

    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_dir / f"stage_branch_tree.{ext}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    registry = read_registry(args.registry)
    draw(registry, args.out)
    print(f"saved branch plot to {args.out}")


if __name__ == "__main__":
    main()
