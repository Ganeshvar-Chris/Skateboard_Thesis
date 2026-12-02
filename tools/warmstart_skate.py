#!/usr/bin/env python3
"""Convert a walker checkpoint into a skate-compatible warm-start checkpoint.

Skate obs dims are a strict superset of walker obs dims: the skate task
appends roller-related observation terms (14 for actor, 24 for critic)
to the tail of the walker's observation dict. This script pads the
walker actor's first-layer weights and observation normalizer stats to
match the skate shapes, leaving the new columns at zero so the freshly
initialized obs contribute nothing until the policy learns to use them.

The critic is not warm-started — its obs extension is not a clean prefix
of the walker's critic obs (extra critic-only terms are interleaved, and
skate keeps some that the walker dropped). We leave it uninitialized so
rsl_rl will use whatever the fresh skate actor-critic module contains.
This works because we run a 0-iter fresh skate training first to materialize
a valid skate checkpoint, then surgery the actor on top.

Usage (from the project root, inside docker):
    uv run python tools/warmstart_skate.py \\
        --walker-ckpt /app/logs/rsl_rl/k1_walk/<run>/model_<iter>.pt \\
        --skate-template-ckpt /app/logs/rsl_rl/k1_skate/<fresh>/model_0.pt \\
        --output /app/logs/rsl_rl/k1_skate/walk_warmstart/model_0.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def pad_first_layer(
    walker_weight: torch.Tensor, skate_weight: torch.Tensor
) -> torch.Tensor:
    """Copy walker (hidden, walker_obs) into the first cols of skate
    (hidden, skate_obs); leave trailing cols as whatever the template had."""
    out = skate_weight.clone()
    h_w, o_w = walker_weight.shape
    h_s, o_s = out.shape
    if h_w != h_s:
        raise ValueError(f"hidden dim mismatch: walker {h_w} vs skate {h_s}")
    if o_w > o_s:
        raise ValueError(
            f"walker obs dim {o_w} larger than skate obs dim {o_s}"
        )
    out[:, :o_w] = walker_weight
    return out


def pad_1d_obs_stat(
    walker: torch.Tensor, skate: torch.Tensor
) -> torch.Tensor:
    """For tensors of shape (1, obs_dim): copy walker prefix, leave tail."""
    out = skate.clone()
    out[:, : walker.shape[-1]] = walker
    return out


def warmstart_actor(
    walker_sd: dict[str, torch.Tensor],
    skate_sd: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Build a new actor state dict that copies walker weights into skate-sized
    tensors, padding the first-layer weights and obs normalizer stats."""
    out: dict[str, torch.Tensor] = {}
    # Keep skate's fresh std (walker may have been trained with a different
    # noise_std_type; copying the raw tensor misrepresents the noise level).
    _SKIP_KEYS = {"std"}
    for key, skate_tensor in skate_sd.items():
        if key in _SKIP_KEYS:
            out[key] = skate_tensor.clone()
            continue
        if key not in walker_sd:
            # Key exists in skate actor but not walker — keep fresh template.
            out[key] = skate_tensor.clone()
            continue
        walker_tensor = walker_sd[key]
        if walker_tensor.shape == skate_tensor.shape:
            # Shapes match — direct copy (deeper layers, biases, count).
            out[key] = walker_tensor.clone()
        elif key.endswith("mlp.0.weight"):
            out[key] = pad_first_layer(walker_tensor, skate_tensor)
        elif key.startswith("obs_normalizer.") and walker_tensor.dim() == 2:
            out[key] = pad_1d_obs_stat(walker_tensor, skate_tensor)
        else:
            print(
                f"  [warn] unexpected shape mismatch for {key}: "
                f"walker {tuple(walker_tensor.shape)} vs "
                f"skate {tuple(skate_tensor.shape)} — keeping template",
                file=sys.stderr,
            )
            out[key] = skate_tensor.clone()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walker-ckpt", required=True, type=Path)
    parser.add_argument("--skate-template-ckpt", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    for p in (args.walker_ckpt, args.skate_template_ckpt):
        if not p.exists():
            sys.exit(f"Missing checkpoint: {p}")

    print(f"Walker:   {args.walker_ckpt}")
    print(f"Template: {args.skate_template_ckpt}")

    walker = torch.load(args.walker_ckpt, map_location="cpu", weights_only=False)
    skate = torch.load(
        args.skate_template_ckpt, map_location="cpu", weights_only=False
    )

    walker_actor = walker["actor_state_dict"]
    skate_actor = skate["actor_state_dict"]

    # Report shape summary.
    first_layer_walker = walker_actor["mlp.0.weight"].shape
    first_layer_skate = skate_actor["mlp.0.weight"].shape
    print(
        f"Actor first-layer: walker {tuple(first_layer_walker)} -> "
        f"skate {tuple(first_layer_skate)} "
        f"(padding {first_layer_skate[1] - first_layer_walker[1]} cols)"
    )

    new_actor = warmstart_actor(walker_actor, skate_actor)

    # Build the output checkpoint: warm-started actor, fresh-template critic,
    # no optimizer state (fresh momentum), iter=0.
    out_ckpt = {
        "actor_state_dict": new_actor,
        "critic_state_dict": skate["critic_state_dict"],
        "optimizer_state_dict": skate["optimizer_state_dict"],
        "iter": 0,
        "infos": walker.get("infos", skate.get("infos", {})),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
