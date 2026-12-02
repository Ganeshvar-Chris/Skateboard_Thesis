#!/usr/bin/env python3
"""Build an actor-only Stage 2 skate warm-start checkpoint.

This is for continuing a successful skate policy under a changed reward
objective. We copy the actor and actor observation normalizer from the source
checkpoint, keep the fresh template critic and optimizer, reset the training
iteration to 0, and optionally lower the actor exploration standard deviation.

That combination preserves the learned motor policy while avoiding a stale
critic/optimizer and overly large PPO exploration noise from the previous run.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch


def _clone_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
  return {key: value.clone() for key, value in state_dict.items()}


def _reset_actor_std(
  actor_state_dict: dict[str, torch.Tensor], target_std: float
) -> None:
  log_std_value = math.log(target_std)
  for key in ("log_std", "distribution.log_std_param"):
    if key in actor_state_dict:
      actor_state_dict[key] = torch.full_like(actor_state_dict[key], log_std_value)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--source-ckpt", required=True, type=Path)
  parser.add_argument("--template-ckpt", required=True, type=Path)
  parser.add_argument("--output", required=True, type=Path)
  parser.add_argument("--target-std", type=float, default=0.8)
  args = parser.parse_args()

  for path in (args.source_ckpt, args.template_ckpt):
    if not path.exists():
      raise FileNotFoundError(path)

  source = torch.load(args.source_ckpt, map_location="cpu", weights_only=False)
  template = torch.load(args.template_ckpt, map_location="cpu", weights_only=False)

  source_actor = source["actor_state_dict"]
  template_actor = template["actor_state_dict"]
  if source_actor.keys() != template_actor.keys():
    missing = sorted(template_actor.keys() - source_actor.keys())
    extra = sorted(source_actor.keys() - template_actor.keys())
    raise ValueError(f"Actor key mismatch: missing={missing}, extra={extra}")

  for key, source_tensor in source_actor.items():
    template_tensor = template_actor[key]
    if source_tensor.shape != template_tensor.shape:
      raise ValueError(
        f"Actor shape mismatch for {key}: "
        f"source={tuple(source_tensor.shape)} "
        f"template={tuple(template_tensor.shape)}"
      )

  actor = _clone_state_dict(source_actor)
  _reset_actor_std(actor, args.target_std)

  out = {
    "actor_state_dict": actor,
    "critic_state_dict": _clone_state_dict(template["critic_state_dict"]),
    "optimizer_state_dict": template["optimizer_state_dict"],
    "iter": 0,
    "infos": {
      **template.get("infos", {}),
      "stage2_warmstart": {
        "source": str(args.source_ckpt),
        "target_std": args.target_std,
        "actor_only": True,
      },
    },
  }

  args.output.parent.mkdir(parents=True, exist_ok=True)
  torch.save(out, args.output)
  print(f"Wrote {args.output}")
  print(f"Actor copied from {args.source_ckpt}")
  print("Critic/optimizer copied from fresh template")
  print(f"Actor exploration std reset to {args.target_std}")


if __name__ == "__main__":
  main()
