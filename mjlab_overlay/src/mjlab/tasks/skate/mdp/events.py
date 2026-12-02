from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_from_euler_xyz,
  quat_mul,
  sample_uniform,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROLLER_CFG = SceneEntityCfg("transport_roller")
_ROBOT_CFG = SceneEntityCfg("robot")

# Analytical push-stance pose: right leg off board (on ground ~12cm below
# the deck), left leg on the deck. Joints are chosen so the geometry is
# self-consistent — no need for manual sculpting or pose-editor files.
#
# Right leg — rolled outward + more knee bend to reach ground 12cm lower:
#   Hip_Roll -0.40 rad (≈23° outward lateral swing)
#   Knee_Pitch +0.55 rad bends leg, ankle stays flat
# Left leg — standard bent-knee stance on the deck.
# K1 leg geometry (from k1.xml, body offsets):
#   trunk → hip_pitch: 0.077m down
#   thigh (hip to knee): 0.192m (0.026 + 0.0485 + 0.117)
#   shank (knee to ankle): 0.245m
#   ankle → foot sole: ~0.038m down
# Straight-leg trunk-to-sole: ~0.552m.
# For the straight off-board leg to plant at z=0 the trunk must be at
# ~0.552m. The bent on-board leg then reaches deck z=0.12 with knee
# flexion of ~1.5 rad (foot tilted — ankle_pitch is capped at 0.345).
_PUSH_POSE: dict[str, float] = {
    # Left (on-board) leg — thigh tilts back so far that the shin
    # hangs vertical (hip_pitch = -knee). This lets ankle stay at 0
    # and the foot sit flat on the deck, avoiding the heel-clip issue
    # that came from maxing out Ankle_Pitch at its 0.345 rad limit.
    "Left_Hip_Pitch":   -1.20,
    "Left_Hip_Roll":     0.00,
    "Left_Hip_Yaw":      0.00,
    "Left_Knee_Pitch":   1.20,
    "Left_Ankle_Pitch":  0.00,
    "Left_Ankle_Roll":   0.00,
    # Right (off-board) leg — straight down to reach the ground.
    "Right_Hip_Pitch":   0.00,
    "Right_Hip_Roll":   -0.05,
    "Right_Hip_Yaw":     0.00,
    "Right_Knee_Pitch":  0.02,
    "Right_Ankle_Pitch": 0.00,
    "Right_Ankle_Roll":  0.00,
}

# Trunk height for push-stance spawns — 0.55m puts the on-board foot
# box bottom exactly at the board top (z=0.120). The earlier 0.52m
# attempt to force compressed contact pushed the foot 3cm INTO the
# board volume (clipping through the deck visually and physically).
# With the position-based XOR gate and contact sensors actually
# verified working (audit on 2026-04-26), no compression is
# needed for push reward discovery — clean spawn is preferred.
_PUSH_TRUNK_Z = 0.55

# Joints whose sign flips when mirroring right-off → left-off (lateral/rot)
_MIRROR_NEGATE = {"Hip_Roll", "Hip_Yaw", "Ankle_Roll"}


def _mirror_pose(pose: dict[str, float]) -> dict[str, float]:
    """Mirror a right-leg-off-board pose to a left-leg-off-board pose.

    Swaps Left/Right prefixes and negates lateral/rotational joints
    (Hip_Roll, Hip_Yaw, Ankle_Roll) so the mirrored stance is symmetric.
    """
    out: dict[str, float] = {}
    for name, val in pose.items():
        if name.startswith("Left_"):
            new_name = "Right_" + name[5:]
        elif name.startswith("Right_"):
            new_name = "Left_" + name[6:]
        else:
            new_name = name
        suffix = name.split("_", 1)[1]  # e.g. "Hip_Roll"
        sign = -1.0 if suffix in _MIRROR_NEGATE else 1.0
        out[new_name] = sign * val
    return out


def reset_skate_scene(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  board_xy_range: dict[str, tuple[float, float]],
  board_yaw_range: tuple[float, float],
  robot_xy_offset_range: dict[str, tuple[float, float]],
  robot_yaw_delta_range: tuple[float, float],
  board_init_vel_range: dict[str, tuple[float, float]] | None = None,
  push_stance_ratio: float = 0.0,
  push_stance_y_offset: float = 0.31,
  push_stance_x_offset: float = -0.03,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> None:
  """Reset the roller and robot for skating.

  Args:
    board_init_vel_range: Optional initial velocity for the board at reset.
      Keys: "x", "y" with (min, max) ranges. Gives the robot experience of
      a moving board from the start.
    push_stance_ratio: Fraction of envs (0.0-1.0) where the robot spawns
      offset to one side of the board (asymmetric skating stance). This
      places the robot so one foot is on the board edge and the other is
      near the ground, making push discovery easier.
    push_stance_y_offset: Lateral offset (m) for push-stance spawns.
      The board is 390mm wide, so ~0.31m puts the robot's center past
      the board edge with a small margin so the off-board leg doesn't
      clip the board side.
    push_stance_x_offset: Backward offset (m) for push-stance spawns
      along the board's local x-axis. Small negative value places the
      on-board foot slightly behind the deck center rather than at the
      front edge.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)

  roller: Entity = env.scene[roller_cfg.name]
  robot: Entity = env.scene[robot_cfg.name]

  roller_default = roller.data.default_root_state[env_ids].clone()
  robot_default = robot.data.default_root_state[env_ids].clone()
  env_origins = env.scene.env_origins[env_ids]

  board_xy_ranges = torch.tensor(
    [
      board_xy_range.get("x", (0.0, 0.0)),
      board_xy_range.get("y", (0.0, 0.0)),
    ],
    device=env.device,
  )
  board_xy = sample_uniform(
    board_xy_ranges[:, 0],
    board_xy_ranges[:, 1],
    (len(env_ids), 2),
    device=env.device,
  )
  board_yaw = sample_uniform(
    board_yaw_range[0],
    board_yaw_range[1],
    (len(env_ids),),
    device=env.device,
  )

  roller_pos = roller_default[:, :3]
  roller_pos[:, :2] = roller_default[:, :2] + env_origins[:, :2] + board_xy
  roller_pos[:, 2] = roller_default[:, 2] + env_origins[:, 2]
  roller_quat = quat_mul(
    roller_default[:, 3:7],
    quat_from_euler_xyz(
      torch.zeros_like(board_yaw),
      torch.zeros_like(board_yaw),
      board_yaw,
    ),
  )
  roller.write_root_link_pose_to_sim(
    torch.cat([roller_pos, roller_quat], dim=-1),
    env_ids=env_ids,
  )

  # Store board start position for displacement-based rewards.
  # Initialised on first reset, then updated only for resetting envs so
  # each env tracks its own episode's origin independently.
  if not hasattr(env, "_board_start_pos_w"):
    env._board_start_pos_w = roller.data.root_link_pos_w[:, :2].clone()
  env._board_start_pos_w[env_ids] = roller_pos[:, :2].clone()

  # Initial board velocity — gives robot experience of a moving board
  board_vel = torch.zeros((len(env_ids), 6), device=env.device)
  if board_init_vel_range is not None:
    vel_x_range = board_init_vel_range.get("x", (0.0, 0.0))
    vel_y_range = board_init_vel_range.get("y", (0.0, 0.0))
    board_vel[:, 0] = sample_uniform(
      vel_x_range[0], vel_x_range[1], (len(env_ids),), device=env.device
    )
    board_vel[:, 1] = sample_uniform(
      vel_y_range[0], vel_y_range[1], (len(env_ids),), device=env.device
    )
  roller.write_root_link_velocity_to_sim(board_vel, env_ids=env_ids)

  # Robot position — normal centered spawn + optional push-stance offset
  robot_xy_ranges = torch.tensor(
    [
      robot_xy_offset_range.get("x", (0.0, 0.0)),
      robot_xy_offset_range.get("y", (0.0, 0.0)),
    ],
    device=env.device,
  )
  robot_xy_offset = sample_uniform(
    robot_xy_ranges[:, 0],
    robot_xy_ranges[:, 1],
    (len(env_ids), 2),
    device=env.device,
  )

  # Push stance: offset some envs laterally so one foot is off the board
  push_side: torch.Tensor | None = None
  if push_stance_ratio > 0.0:
    # Ceil so a single-env play run (num_envs=1 * any ratio) still gets
    # the push stance — int() would round 0.3 down to 0.
    n_push = max(1, math.ceil(len(env_ids) * push_stance_ratio))
    if n_push > 0:
      # Random sign: offset left or right
      push_side = torch.where(
        torch.rand(n_push, device=env.device) > 0.5,
        torch.ones(n_push, device=env.device),
        -torch.ones(n_push, device=env.device),
      )
      robot_xy_offset[:n_push, 1] += push_side * push_stance_y_offset
      robot_xy_offset[:n_push, 0] += push_stance_x_offset

  robot_offset_local = torch.zeros((len(env_ids), 3), device=env.device)
  robot_offset_local[:, :2] = robot_xy_offset
  robot_offset_world = quat_apply(roller_quat, robot_offset_local)

  robot_yaw_delta = sample_uniform(
    robot_yaw_delta_range[0],
    robot_yaw_delta_range[1],
    (len(env_ids),),
    device=env.device,
  )
  robot_pos = robot_default[:, :3]
  robot_pos[:, :2] = roller_pos[:, :2] + robot_offset_world[:, :2]
  robot_pos[:, 2] = robot_default[:, 2] + env_origins[:, 2]
  # Push-stance envs need a lower trunk so the off-board leg can reach
  # the ground while the on-board leg stays on the deck.
  if push_side is not None:
    robot_pos[: len(push_side), 2] = _PUSH_TRUNK_Z + env_origins[: len(push_side), 2]
  robot_quat = quat_mul(
    roller_quat,
    quat_from_euler_xyz(
      torch.zeros_like(robot_yaw_delta),
      torch.zeros_like(robot_yaw_delta),
      robot_yaw_delta,
    ),
  )
  robot.write_root_link_pose_to_sim(
    torch.cat([robot_pos, robot_quat], dim=-1),
    env_ids=env_ids,
  )
  robot.write_root_link_velocity_to_sim(
    torch.zeros((len(env_ids), 6), device=env.device),
    env_ids=env_ids,
  )

  # Apply the analytical push pose. _PUSH_POSE is defined for right-leg-off
  # spawns; mirror it for left-leg-off spawns.
  if push_side is not None:
    push_env_ids = env_ids[: len(push_side)]
    right_off = push_side < 0  # right leg off board → raw pose
    left_off = push_side > 0   # left leg off board  → mirrored pose

    sides = [
      (right_off, _PUSH_POSE),
      (left_off, _mirror_pose(_PUSH_POSE)),
    ]
    for mask, pose in sides:
      if not mask.any():
        continue
      envs = push_env_ids[mask]
      n = int(mask.sum())
      for joint_name, val in pose.items():
        ids, _ = robot.find_joints(joint_name)
        robot.write_joint_position_to_sim(
          torch.full((n, 1), val, device=env.device),
          joint_ids=ids,
          env_ids=envs,
        )
