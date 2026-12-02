from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROLLER_CFG = SceneEntityCfg("transport_roller")
_ROBOT_CFG = SceneEntityCfg("robot")


def roller_pos_rel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
  reference_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Roller position relative to the robot root, expressed in robot frame."""
  roller: Entity = env.scene[asset_cfg.name]
  robot: Entity = env.scene[reference_cfg.name]
  rel_pos_w = roller.data.root_link_pos_w - robot.data.root_link_pos_w
  return quat_apply_inverse(robot.data.root_link_quat_w, rel_pos_w)


def roller_vel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Roller planar linear velocity plus yaw rate in world frame."""
  roller: Entity = env.scene[asset_cfg.name]
  return torch.cat(
    [
      roller.data.root_link_lin_vel_w[:, :2],
      roller.data.root_link_ang_vel_w[:, 2:3],
    ],
    dim=1,
  )


def roller_ang_vel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Roller angular velocity in world frame."""
  roller: Entity = env.scene[asset_cfg.name]
  return roller.data.root_link_ang_vel_w


def roller_projected_gravity(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Gravity projected into the roller frame, useful for board tilt awareness."""
  roller: Entity = env.scene[asset_cfg.name]
  return roller.data.projected_gravity_b


def feet_on_board(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Binary per-foot board contact."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).float()


def skate_phase_sincos(
  env: ManagerBasedRlEnv, cycle_time: float = 1.2
) -> torch.Tensor:
  """Cyclic push/ride phase signal as (sin 2πφ, cos 2πφ).

  φ = (episode_length_buf * step_dt / cycle_time) mod 1. A cycle-time of
  1.2 s approximates a natural skate push-ride cadence. This telegraphs
  cadence to the policy so phase-gated rewards (push rewards in the
  low-phase window, ride rewards in the high-phase window) give a
  coherent correlated signal rather than forcing the policy to discover
  the push cadence from scratch.
  """
  phase = (env.episode_length_buf.float() * env.step_dt / cycle_time) % 1.0
  two_pi_phase = 2.0 * torch.pi * phase
  return torch.stack([torch.sin(two_pi_phase), torch.cos(two_pi_phase)], dim=-1)


def skate_phase_scalar(
  env: ManagerBasedRlEnv, cycle_time: float = 1.2
) -> torch.Tensor:
  """Return the scalar phase φ ∈ [0, 1) used by phase-gated rewards."""
  return (env.episode_length_buf.float() * env.step_dt / cycle_time) % 1.0
