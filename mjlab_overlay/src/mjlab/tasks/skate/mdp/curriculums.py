from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypedDict

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.curriculum_manager import CurriculumTermCfg


class EventCurriculumStage(TypedDict):
  step: int
  params: dict[str, Any]


class event_curriculum:
  """Update an event term's params based on training progress."""

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    event_name: str = cfg.params["event_name"]
    stages: list[EventCurriculumStage] = cfg.params["stages"]
    self._event_name = event_name
    self._term_cfg = env.event_manager.get_term_cfg(event_name)
    self._stages = stages

    for i in range(1, len(self._stages)):
      if self._stages[i]["step"] < self._stages[i - 1]["step"]:
        raise ValueError(
          f"Event curriculum stages for '{event_name}' must be ordered by step."
        )
    unknown = set()
    for stage in self._stages:
      unknown.update(stage.get("params", {}).keys() - self._term_cfg.params.keys())
    if unknown:
      raise KeyError(
        f"Unknown event curriculum params for '{event_name}': {sorted(unknown)}"
      )

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    stages: list[EventCurriculumStage],
  ) -> dict[str, torch.Tensor]:
    del env_ids, event_name, stages

    active_stage = 0
    for i, stage in enumerate(self._stages):
      if env.common_step_counter >= stage["step"]:
        self._term_cfg.params.update(stage["params"])
        active_stage = i

    return {"stage": torch.tensor(float(active_stage))}
