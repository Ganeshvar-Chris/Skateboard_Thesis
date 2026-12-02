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


def robot_far_from_board(
  env: ManagerBasedRlEnv,
  max_distance: float,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Terminate when the robot has clearly separated from the roller."""
  robot: Entity = env.scene[robot_cfg.name]
  roller: Entity = env.scene[roller_cfg.name]
  distance = torch.norm(
    robot.data.root_link_pos_w[:, :2] - roller.data.root_link_pos_w[:, :2],
    dim=1,
  )
  return (distance > max_distance) & (env.episode_length_buf > 2)


def entity_out_of_bounds(
  env: ManagerBasedRlEnv,
  max_distance: float,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Terminate when an entity drifts too far from its environment origin."""
  asset: Entity = env.scene[asset_cfg.name]
  displacement = torch.norm(
    asset.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2],
    dim=1,
  )
  return displacement > max_distance


def board_inverted(
  env: ManagerBasedRlEnv,
  max_tilt_cos: float = -0.5,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Terminate when the board is tipped past max_tilt_cos.

  ``projected_gravity_b[:, 2]`` is -1 when upright, 0 at 90°, +1 inverted.
  Default -0.5 ≈ 60° tilt — caught before the board spins freely on edge.
  """
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.projected_gravity_b[:, 2] > max_tilt_cos


def board_foot_displaced(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  max_displacement: float = 0.05,
  on_board_z_b_threshold: float = 0.0,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Terminate when an on-board foot drifts in the board's body frame.

  At episode start (episode_length_buf == 1) every foot whose z in the
  board's body frame exceeds ``on_board_z_b_threshold`` is recorded as
  an "on-board foot" along with its initial board-frame position. Each
  subsequent step compares the current board-frame foot position to the
  recorded value; if any active foot has displaced more than
  ``max_displacement`` (Euclidean, board frame), the episode ends.

  Catches both hopping (large xy/z drift) and clip-through (z_b drops
  below the board surface), since both register as displacement in the
  board's body frame.
  """
  robot: Entity = env.scene[asset_cfg.name]
  roller: Entity = env.scene[roller_cfg.name]

  foot_pos_w = robot.data.body_link_pos_w[:, asset_cfg.body_ids, :]
  board_pos_w = roller.data.root_link_pos_w.unsqueeze(1)
  rel_w = foot_pos_w - board_pos_w
  num_feet = rel_w.shape[1]
  board_quat = roller.data.root_link_quat_w.unsqueeze(1).expand(
    -1, num_feet, -1
  )
  foot_pos_b = quat_apply_inverse(
    board_quat.reshape(-1, 4), rel_w.reshape(-1, 3)
  ).reshape_as(rel_w)

  if not hasattr(env, "_board_foot_init_pos_b"):
    env._board_foot_init_pos_b = torch.zeros_like(foot_pos_b)
    env._board_foot_active = torch.zeros(
      env.num_envs, num_feet, dtype=torch.bool, device=env.device,
    )

  fresh = env.episode_length_buf == 1
  if fresh.any():
    env._board_foot_init_pos_b[fresh] = foot_pos_b[fresh]
    env._board_foot_active[fresh] = (
      foot_pos_b[fresh, :, 2] > on_board_z_b_threshold
    )

  displacement = torch.norm(
    foot_pos_b - env._board_foot_init_pos_b, dim=-1
  )
  exceeded = (displacement > max_displacement) & env._board_foot_active
  return exceeded.any(dim=-1) & (env.episode_length_buf > 1)


def both_feet_on_board(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Terminate when both feet are simultaneously on the board.

  Skating IS the push stance — one foot anchored on the deck, the
  other stroking the ground. Letting both feet land on the board
  collapses the policy into a "stand parallel on the board" attractor
  with no propulsion. Ending the episode forecloses that local
  optimum and keeps the policy in stance regions where the off-board
  foot can produce ground reaction force.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  on_board = sensor.data.found > 0
  return on_board.all(dim=1) & (env.episode_length_buf > 2)


def _quat_yaw_angle(quat: torch.Tensor) -> torch.Tensor:
  """Extract yaw angle (radians) from a (w, x, y, z) quaternion."""
  qw = quat[..., 0]
  qx = quat[..., 1]
  qy = quat[..., 2]
  qz = quat[..., 3]
  return torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def robot_board_yaw_misaligned(
  env: ManagerBasedRlEnv,
  max_yaw_diff: float = 0.5,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Terminate when robot and board yaw diverge past max_yaw_diff (rad).

  Robot and board should face the same direction. A large yaw mismatch
  is the early signature of the robot twisting off the board's axis,
  usually right before a fall or a side-launch exploit. Default 0.5 rad
  ≈ 28°, well above the reset jitter (~0.08 rad combined) but tight
  enough to fire before the policy can build sideways momentum.
  """
  robot: Entity = env.scene[robot_cfg.name]
  roller: Entity = env.scene[roller_cfg.name]
  yaw_r = _quat_yaw_angle(robot.data.root_link_quat_w)
  yaw_b = _quat_yaw_angle(roller.data.root_link_quat_w)
  diff = yaw_r - yaw_b
  diff = torch.atan2(torch.sin(diff), torch.cos(diff))
  return (diff.abs() > max_yaw_diff) & (env.episode_length_buf > 2)


def excessive_base_ang_vel(
  env: ManagerBasedRlEnv,
  max_ang_vel: float = 8.0,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Terminate when the robot root is spinning above max_ang_vel (rad/s).

  Helicopter-style spin is a known exploit. A hard termination cuts off
  bad trajectories before the velocity penalty has to accumulate.
  """
  asset: Entity = env.scene[asset_cfg.name]
  ang_vel_norm = torch.norm(asset.data.root_link_ang_vel_w, dim=1)
  return ang_vel_norm > max_ang_vel
