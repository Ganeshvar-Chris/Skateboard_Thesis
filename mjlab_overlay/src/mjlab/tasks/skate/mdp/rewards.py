from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROLLER_CFG = SceneEntityCfg("transport_roller")
_ROBOT_CFG = SceneEntityCfg("robot")


def _phase_mask(
  env: ManagerBasedRlEnv, cycle_time: float, lo: float, hi: float
) -> torch.Tensor:
  """Return a [B] {0,1} mask that is 1 when the cyclic phase φ is in [lo, hi).

  φ = (episode_length_buf * step_dt / cycle_time) mod 1.
  """
  phase = (env.episode_length_buf.float() * env.step_dt / cycle_time) % 1.0
  return ((phase >= lo) & (phase < hi)).float()


def _cmd_world_xy(
  env: ManagerBasedRlEnv,
  command_name: str,
  fallback_entity: Entity | None = None,
) -> torch.Tensor:
  """Rotate a command's xy vector from its entity frame to world.

  The velocity command lives in the body frame of the command term's
  configured ``entity_name``. For the skate task that entity is the
  board, not the robot. Rotating with the robot yaw therefore silently
  skews every command-aligned reward/metric when the robot and board are
  not perfectly aligned.

  ``fallback_entity`` is kept for older call sites and non-command terms
  that may not expose an ``entity_name``.
  """
  cmd = env.command_manager.get_command(command_name)
  cmd_3d = torch.zeros(cmd.shape[0], 3, device=cmd.device, dtype=cmd.dtype)
  cmd_3d[:, :2] = cmd[:, :2]
  term = env.command_manager.get_term(command_name)
  entity_name = getattr(term.cfg, "entity_name", None)
  if entity_name is not None:
    entity = env.scene[entity_name]
    quat_w = entity.data.root_link_quat_w
  elif fallback_entity is not None:
    quat_w = fallback_entity.data.root_link_quat_w
  else:
    raise ValueError(
      f"Command '{command_name}' has no entity_name and no fallback entity."
    )
  return quat_apply(quat_w, cmd_3d)[:, :2]


def forward_progress(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.05,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Linear shaping reward for moving along the commanded direction.

  Projects the base linear velocity onto the commanded direction and clips
  to [0, cmd_speed]. Gives a dense non-zero gradient when the Gaussian
  velocity tracker is flat (large tracking error), which accelerates
  early learning. Envs with ||command_xy|| < command_threshold are zeroed.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  cmd_xy = command[:, :2]
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  actual_xy = asset.data.root_link_lin_vel_b[:, :2]
  cmd_dir = cmd_xy / (cmd_speed.unsqueeze(1) + 1e-6)
  projection = (actual_xy * cmd_dir).sum(dim=1)
  # Clip to [0, cmd_speed]: no credit for reverse, no bonus for overshoot.
  progress = torch.clamp(projection, min=0.0) - torch.clamp(
    projection - cmd_speed, min=0.0
  )
  active = cmd_speed > command_threshold
  return progress * active.float()


def _feet_on_board_mask(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Return a per-env [0,1] mask: 1 if at least one foot is contacting the
  board, 0 otherwise. Used to gate board-velocity rewards so the policy can
  only collect them while actually riding."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).any(dim=1).float()


def track_board_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
  contact_sensor_name: str | None = None,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  phase_cycle_time: float | None = None,
  phase_lo: float = 0.0,
  phase_hi: float = 1.0,
) -> torch.Tensor:
  """Reward tracking the commanded board planar velocity in world frame.

  The command is expressed in the robot body frame, so we rotate it to
  world before comparing against the board's world-frame velocity. This
  avoids a silent frame-mismatch when the board and robot yaws drift
  apart (e.g. casters letting the board swing).

  If ``contact_sensor_name`` is provided, the reward is zeroed when the robot
  has no foot contact with the board — so the policy cannot collect reward
  by knocking the board away and watching it roll.
  """
  roller: Entity = env.scene[asset_cfg.name]
  robot: Entity = env.scene[robot_cfg.name]
  target = _cmd_world_xy(env, command_name, robot)
  actual = roller.data.root_link_lin_vel_w[:, :2]
  error = torch.sum(torch.square(target - actual), dim=1)
  reward = torch.exp(-error / std**2)
  if contact_sensor_name is not None:
    reward = reward * _feet_on_board_mask(env, contact_sensor_name)
  if phase_cycle_time is not None:
    reward = reward * _phase_mask(env, phase_cycle_time, phase_lo, phase_hi)
  return reward


def board_velocity_error_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Non-negative L2 tracking error on commanded vs. actual board velocity.

  The Gaussian ``track_board_linear_velocity`` rewards *good* tracking but
  is flat at ~0 when error is large — so "stand still" costs nothing. The
  prior run converged on exactly that: balance rewards paid out, board
  velocity reward was silent, no gradient pulled the policy toward moving
  the board. This term returns the raw error magnitude (m/s) so a
  *negative* weight in the config turns it into a direct penalty
  proportional to how far the board is from the commanded velocity.

  Gated on ``||cmd|| > command_threshold`` so envs with near-zero command
  are not penalized for a stationary board.
  """
  roller: Entity = env.scene[asset_cfg.name]
  robot: Entity = env.scene[robot_cfg.name]
  cmd_xy = _cmd_world_xy(env, command_name, robot)
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  board_vel = roller.data.root_link_lin_vel_w[:, :2]
  error = torch.linalg.norm(cmd_xy - board_vel, dim=1)
  active = (cmd_speed > command_threshold).float()
  return error * active


def board_distance_gated(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.05,
  trunk_min_height: float = 0.50,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Per-step contribution to forward board distance in the command direction.

  Integrated over an episode this is the distance the board travelled
  toward the commanded heading while the robot trunk was upright above
  ``trunk_min_height``. Non-negative by construction — backward board
  motion earns zero (the wrong-way penalty handles the punishment side).

  Motivation: the Gaussian velocity tracker rewarded a *target speed*,
  which made "stand still" a locally flat optimum and "drift at the right
  speed without pushing" a winning exploit. A distance-based signal, in
  contrast, pays out exactly proportional to the outcome we care about
  (board displacement) and cannot be gamed by posture collapse because
  the trunk-height gate zeros it out.
  """
  roller: Entity = env.scene[asset_cfg.name]
  robot: Entity = env.scene[robot_cfg.name]
  cmd_xy = _cmd_world_xy(env, command_name, robot)
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  cmd_dir = cmd_xy / (cmd_speed.unsqueeze(1) + 1e-6)
  board_vel_xy = roller.data.root_link_lin_vel_w[:, :2]
  progress = (board_vel_xy * cmd_dir).sum(dim=1).clamp(min=0.0)
  trunk_z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  trunk_ok = (trunk_z > trunk_min_height).float()
  cmd_active = (cmd_speed > command_threshold).float()
  return progress * trunk_ok * cmd_active


class TrackBoardVelocityPushGated(ManagerTermBase):
  """Board linear-velocity tracking reward, gated on recent push activity.

  Maintains a per-env counter of steps since the XOR push stance (one foot
  on ground, one on board) was last active. Returns the standard Gaussian
  velocity-tracking reward only when that counter is within
  ``recency_steps``; otherwise returns zero. Allows coasting for up to the
  recency window after each push, then forces the policy to push again to
  keep earning velocity-tracking reward.

  This replaces plain ``track_board_linear_velocity`` to close the drift
  local-minimum: the original only required feet-on-board contact, so the
  policy could stand on the deck and let trunk motion drift the board to
  collect the reward without ever pushing.
  """

  def __init__(self, cfg, env: "ManagerBasedRlEnv"):
    super().__init__(env)
    # Large initial value so freshly-reset envs must push before earning.
    # Counter grows by 1 per step; using a finite large int keeps it in
    # a long-lived tensor without float-inf accumulation issues.
    self._steps_since_push = torch.full(
      (env.num_envs,), 10_000, dtype=torch.long, device=env.device
    )

  def reset(self, env_ids):
    if env_ids is None:
      env_ids = slice(None)
    self._steps_since_push[env_ids] = 10_000

  def __call__(
    self,
    env: "ManagerBasedRlEnv",
    std: float,
    command_name: str,
    ground_sensor_name: str,
    board_sensor_name: str,
    recency_steps: int = 30,
    asset_cfg: SceneEntityCfg = _ROLLER_CFG,
    robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  ) -> torch.Tensor:
    robot: Entity = env.scene[robot_cfg.name]
    roller: Entity = env.scene[asset_cfg.name]
    ground_sensor: ContactSensor = env.scene[ground_sensor_name]
    board_sensor: ContactSensor = env.scene[board_sensor_name]
    assert ground_sensor.data.found is not None
    assert board_sensor.data.found is not None
    foot_on_ground = ground_sensor.data.found > 0  # [B, 2]
    foot_on_board = board_sensor.data.found > 0  # [B, 2]
    xor_pair = (
      (foot_on_ground[:, 0] & ~foot_on_board[:, 0])
      & (foot_on_board[:, 1] & ~foot_on_ground[:, 1])
    ) | (
      (foot_on_ground[:, 1] & ~foot_on_board[:, 1])
      & (foot_on_board[:, 0] & ~foot_on_ground[:, 0])
    )
    # Update per-env recency counter: +1 each step, reset to 0 on XOR.
    self._steps_since_push += 1
    self._steps_since_push[xor_pair] = 0

    target = _cmd_world_xy(env, command_name, robot)
    actual = roller.data.root_link_lin_vel_w[:, :2]
    error = torch.sum(torch.square(target - actual), dim=1)
    reward = torch.exp(-error / std**2)

    # Gate: pushed within window AND at least one foot on board.
    any_on_board = foot_on_board.any(dim=1)
    mask = (self._steps_since_push <= recency_steps) & any_on_board
    return reward * mask.float()


def board_progress_while_mounted(
  env: ManagerBasedRlEnv,
  command_name: str,
  contact_sensor_name: str,
  command_threshold: float = 0.05,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  phase_cycle_time: float | None = None,
  phase_lo: float = 0.0,
  phase_hi: float = 1.0,
) -> torch.Tensor:
  """Linear shaping reward for board velocity along the commanded direction,
  gated on at least one foot contacting the board.

  Projects the board's world-frame planar velocity onto the commanded
  direction (rotated from robot body frame to world). Zero when both feet
  are off the board, so the policy must actually be riding (or pushing
  with one foot on) to earn it.
  """
  roller: Entity = env.scene[asset_cfg.name]
  robot: Entity = env.scene[robot_cfg.name]
  cmd_xy = _cmd_world_xy(env, command_name, robot)
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  actual_xy = roller.data.root_link_lin_vel_w[:, :2]
  cmd_dir = cmd_xy / (cmd_speed.unsqueeze(1) + 1e-6)
  projection = (actual_xy * cmd_dir).sum(dim=1)
  progress = torch.clamp(projection, min=0.0) - torch.clamp(
    projection - cmd_speed, min=0.0
  )
  active = (cmd_speed > command_threshold).float()
  mounted = _feet_on_board_mask(env, contact_sensor_name)
  reward = progress * active * mounted
  if phase_cycle_time is not None:
    reward = reward * _phase_mask(env, phase_cycle_time, phase_lo, phase_hi)
  return reward


def track_board_angular_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
  contact_sensor_name: str | None = None,
) -> torch.Tensor:
  """Reward tracking the commanded board yaw rate.

  If ``contact_sensor_name`` is provided, the reward is zeroed when the
  robot has no foot contact with the board — so tracking a zero yaw rate
  on an abandoned static board does not pay out.
  """
  roller: Entity = env.scene[asset_cfg.name]
  target = env.command_manager.get_command(command_name)[:, 2]
  actual = roller.data.root_link_ang_vel_b[:, 2]
  error = torch.square(target - actual)
  reward = torch.exp(-error / std**2)
  if contact_sensor_name is not None:
    reward = reward * _feet_on_board_mask(env, contact_sensor_name)
  return reward


def board_wrong_way_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.05,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Penalize board moving opposite to the commanded planar direction.

  Projects board body-frame planar velocity onto ``-cmd_dir`` and clamps
  to [0, ∞). Returns 0 when the projection is non-negative (board going
  the right way or stationary), positive when board is moving against
  command. Meant to be paired with a negative weight to crush the
  ``push off the board to launch body forward'' exploit, which sends the
  board backwards while the robot goes forwards.
  """
  roller: Entity = env.scene[asset_cfg.name]
  robot: Entity = env.scene[robot_cfg.name]
  cmd_xy = _cmd_world_xy(env, command_name, robot)
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  actual_xy = roller.data.root_link_lin_vel_w[:, :2]
  cmd_dir = cmd_xy / (cmd_speed.unsqueeze(1) + 1e-6)
  projection = (actual_xy * cmd_dir).sum(dim=1)
  wrong_way = torch.clamp(-projection, min=0.0)
  active = (cmd_speed > command_threshold).float()
  return wrong_way * active


def feet_on_board_reward(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Reward keeping feet on the board; two feet is better than one."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).float().mean(dim=1)


def standing_still_on_board_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  speed_threshold: float = 0.05,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Return 1.0 when BOTH feet are on the board AND the board is nearly
  stationary (planar speed < ``speed_threshold``), else 0.

  Paired with a small negative weight, this penalizes the ``stand on the
  deck and do nothing`` strategy while leaving the two real skating
  phases untouched: during a push only one foot is on the board (mask
  fails), and during the riding phase the board is moving (speed check
  fails). So the only state this fires in is idle-standing.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  both_on_board = (sensor.data.found > 0).all(dim=1)
  roller: Entity = env.scene[asset_cfg.name]
  board_speed = torch.linalg.norm(
    roller.data.root_link_lin_vel_w[:, :2], dim=1
  )
  stationary = board_speed < speed_threshold
  return (both_on_board & stationary).float()


def no_feet_on_board_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  phase_cycle_time: float | None = None,
  phase_lo: float = 0.0,
  phase_hi: float = 1.0,
  phase_scale: float = 0.0,
) -> torch.Tensor:
  """Return 1.0 per-env when ZERO feet are on the board, else 0.

  Paired with a strongly negative weight, this makes abandoning the deck
  an actively bad state. Optional phase gating: during the push window
  (phase_lo → phase_hi) the return is multiplied by ``phase_scale``
  (default 0.0) so the penalty is silenced while the foot is allowed to
  lift. Outside the window the full penalty applies.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  any_foot_on_board = (sensor.data.found > 0).any(dim=1)
  out = (~any_foot_on_board).float()
  if phase_cycle_time is not None:
    in_push = _phase_mask(env, phase_cycle_time, phase_lo, phase_hi)
    # In push window: scale by phase_scale (lift allowed).
    # Outside push window: full penalty.
    out = out * (phase_scale * in_push + 1.0 * (1.0 - in_push))
  return out


def feet_centered_on_board(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  board_half_length: float,
  board_half_width: float,
  margin: float,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Reward keeping the feet well inside the usable board footprint."""
  robot: Entity = env.scene[asset_cfg.name]
  roller: Entity = env.scene[roller_cfg.name]

  foot_pos_w = robot.data.body_link_pos_w[:, asset_cfg.body_ids, :]
  board_pos_w = roller.data.root_link_pos_w.unsqueeze(1)
  rel_pos_w = foot_pos_w - board_pos_w

  board_quat = roller.data.root_link_quat_w.unsqueeze(1).expand(
    -1, rel_pos_w.shape[1], -1
  )
  rel_pos_b = quat_apply_inverse(
    board_quat.reshape(-1, 4),
    rel_pos_w.reshape(-1, 3),
  ).reshape_as(rel_pos_w)

  clearance_x = board_half_length - rel_pos_b[..., 0].abs()
  clearance_y = board_half_width - rel_pos_b[..., 1].abs()
  clearance = torch.minimum(clearance_x, clearance_y)
  reward = torch.clamp(clearance / margin, min=0.0, max=1.0)
  return reward.mean(dim=1)


def robot_board_velocity_match(
  env: ManagerBasedRlEnv,
  std: float,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Reward moving with the board rather than sliding away from it."""
  robot: Entity = env.scene[robot_cfg.name]
  roller: Entity = env.scene[roller_cfg.name]
  error = torch.sum(
    torch.square(
      robot.data.root_com_vel_w[:, :2] - roller.data.root_link_lin_vel_w[:, :2]
    ),
    dim=1,
  )
  return torch.exp(-error / std**2)


def board_level(
  env: ManagerBasedRlEnv,
  std: float,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Reward keeping the board relatively level."""
  roller: Entity = env.scene[asset_cfg.name]
  tilt_error = torch.sum(torch.square(roller.data.projected_gravity_b[:, :2]), dim=1)
  return torch.exp(-tilt_error / std**2)


def skating_push_reward(
  env: ManagerBasedRlEnv,
  ground_sensor_name: str,
  board_sensor_name: str,
  command_name: str,
  command_threshold: float = 0.1,
  phase_cycle_time: float | None = None,
  phase_lo: float = 0.0,
  phase_hi: float = 1.0,
) -> torch.Tensor:
  """Reward alternating foot contact: one foot on board, one pushing off ground.

  This encourages actual skating motion rather than standing still or shuffling.
  Only active when a nonzero velocity is commanded.
  """
  ground_sensor: ContactSensor = env.scene[ground_sensor_name]
  board_sensor: ContactSensor = env.scene[board_sensor_name]

  assert ground_sensor.data.found is not None
  assert board_sensor.data.found is not None

  foot_on_ground = (ground_sensor.data.found > 0).float()  # [B, 2]
  foot_on_board = (board_sensor.data.found > 0).float()  # [B, 2]

  # Ideal skating: one foot on board, other on ground (pushing)
  # XOR-like: reward when feet are doing different things
  one_board_one_ground = (
    foot_on_board[:, 0] * foot_on_ground[:, 1]
    + foot_on_board[:, 1] * foot_on_ground[:, 0]
  )

  # Also reward both feet on board (riding phase)
  both_on_board = foot_on_board[:, 0] * foot_on_board[:, 1]

  # Blend: pushing gets full reward, riding gets partial
  reward = one_board_one_ground + 0.5 * both_on_board

  # Only active when velocity is commanded
  command = env.command_manager.get_command(command_name)
  cmd_norm = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  scale = (cmd_norm > command_threshold).float()
  out = reward * scale
  if phase_cycle_time is not None:
    out = out * _phase_mask(env, phase_cycle_time, phase_lo, phase_hi)
  return out


def directional_push_reward(
  env: ManagerBasedRlEnv,
  ground_sensor_name: str,
  board_sensor_name: str,
  command_name: str,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  command_threshold: float = 0.1,
  phase_cycle_time: float | None = None,
  phase_lo: float = 0.0,
  phase_hi: float = 1.0,
) -> torch.Tensor:
  """Reward a proper skating push: the XOR stance (one foot on ground
  only, the other on the board only) where the ground foot moves BACKWARD
  relative to the board's motion along the command direction.

  For each foot i the cross-gate `push_mask_i` is true iff:
    foot_i on ground AND NOT on board
    AND other foot on board AND NOT on ground
  Reward then uses (v_foot_i_w - v_board_w) . (-cmd_dir), clamped ≥ 0.

  Exploit history motivating the redesign (2026-04-22):
    The prior form gated on "any foot on board" and used world-frame
    foot velocity alone. Peak policy learned a helicopter-rotor
    strategy — keep one foot on the board, spin the other around the
    hip. The swinging foot produces world-frame backward velocity on
    every half-cycle, firing the reward without any real skate push.
    Trunk yaw + base lateral slip penalties target the *body*, not the
    limb, so they never caught it.

    Fix rationale:
    - Cross-gate (other foot on board AND not on ground) forces the
      reward to fire only in genuine XOR push stance. The earlier
      concern that "it never fires" is addressed by the current
      push_stance_ratio=0.7 initial-state seeding.
    - Projecting (v_foot - v_board) onto -cmd_dir expresses the push
      in the frame that matters physically: the foot moves backward
      relative to the rolling board. A simple helicopter spin with
      no board motion fires weakly; an actual plant-and-push against
      a moving board fires strongly. The limb-spin attractor is
      additionally crushed by foot_angular_velocity_penalty.

  Caveat: a stationary ground foot next to a coasting board also
  satisfies the projection (v_foot=0, v_board forward → projected
  backward). This double-counts with sustained_push but is not
  pathological: sustained_push already rewards this case directly.
  """
  robot: Entity = env.scene[asset_cfg.name]
  roller: Entity = env.scene[roller_cfg.name]
  ground_sensor: ContactSensor = env.scene[ground_sensor_name]
  board_sensor: ContactSensor = env.scene[board_sensor_name]
  assert ground_sensor.data.found is not None
  assert board_sensor.data.found is not None

  ground = ground_sensor.data.found > 0  # [B, 2]
  board = board_sensor.data.found > 0  # [B, 2]
  # push_mask_i == this foot is ground-only AND the other is board-only.
  # Restoring the cross-gate dropped from the earlier looser form.
  other_board_only = board.flip(dims=[1]) & ~ground.flip(dims=[1])
  push_mask = (ground & ~board & other_board_only).float()  # [B, 2]

  foot_vel_w = robot.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2]
  board_vel_w = roller.data.root_link_lin_vel_w[:, :2]  # [B, 2]
  # Relative velocity: foot wrt rolling board — the physical push frame.
  rel_vel = foot_vel_w - board_vel_w.unsqueeze(1)  # [B, 2, 2]

  cmd_xy = _cmd_world_xy(env, command_name, robot)
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  cmd_dir = cmd_xy / (cmd_speed.unsqueeze(1) + 1e-6)

  backward = -(rel_vel * cmd_dir.unsqueeze(1)).sum(dim=-1)  # [B, 2]
  backward = backward.clamp(min=0.0)

  reward = (push_mask * backward).sum(dim=1)

  active = (cmd_speed > command_threshold).float()
  out = reward * active
  if phase_cycle_time is not None:
    out = out * _phase_mask(env, phase_cycle_time, phase_lo, phase_hi)
  return out


def _foot_positions_wrt_board(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Return foot positions in world and board frames, shape [B, 2, 3]."""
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
  return foot_pos_w, foot_pos_b


def _foot_on_board_pos_mask(
  foot_pos_b: torch.Tensor,
  board_half_length: float,
  board_half_width: float,
) -> torch.Tensor:
  """Return [B, 2] bool mask for feet inside the board footprint.

  Using only ``z_b > 0`` is too loose: a foot hovering beside the deck
  can still sit above the board centre plane and be misclassified as
  "on-board". The footprint check makes the heuristic consistent with
  the actual geometry of the board.
  """
  within_x = foot_pos_b[..., 0].abs() <= board_half_length
  within_y = foot_pos_b[..., 1].abs() <= board_half_width
  above_plane = foot_pos_b[..., 2] > 0.0
  return within_x & within_y & above_plane


def _foot_xor_stance_pos(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg,
  ground_z_max: float,
  board_half_length: float = 0.295,
  board_half_width: float = 0.195,
) -> torch.Tensor:
  """Position-based XOR push stance: returns [B] bool.

  One foot must be inside the board footprint and above the board plane;
  the other must be outside that footprint and near the ground. This is
  still a heuristic, but it is materially closer to the real skate
  geometry than the earlier ``z_b > 0`` test.
  """
  foot_pos_w, foot_pos_b = _foot_positions_wrt_board(env, asset_cfg, roller_cfg)

  on_board = _foot_on_board_pos_mask(
    foot_pos_b, board_half_length=board_half_length, board_half_width=board_half_width
  )
  on_ground = foot_pos_w[..., 2] < ground_z_max

  other_on_board = on_board.flip(dims=[1])
  other_not_on_ground = ~on_ground.flip(dims=[1])
  return (on_ground & ~on_board & other_on_board & other_not_on_ground).any(dim=1)


def grounded_body_progress(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  ground_z_max: float = 0.08,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Reward body forward progress while in XOR push stance.

  Per-step reward = trunk forward velocity in commanded direction
  (clamped ≥ 0), gated by a POSITION-based XOR check (one foot above
  the board's centre plane, the other foot near the ground in world
  frame). The contact-sensor version of the gate fired at <0.1% even
  at spawn in Run 15, so we use foot positions directly.

  Failure modes closed:
    * Helicopter spin: foot lifted → not near ground → XOR fails.
    * Standing still: trunk velocity 0 → no reward.
    * Parallel-on-board: both feet above board plane → XOR fails (and
      both_feet_on_board termination also fires).
    * Lateral drift: only the cmd-direction component is rewarded.
  """
  robot: Entity = env.scene[asset_cfg.name]
  in_stance = _foot_xor_stance_pos(env, asset_cfg, roller_cfg, ground_z_max)

  cmd_xy = _cmd_world_xy(env, command_name, robot)
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  cmd_dir = cmd_xy / (cmd_speed.unsqueeze(1) + 1e-6)
  trunk_vel_w = robot.data.root_link_lin_vel_w[:, :2]
  forward_vel = (trunk_vel_w * cmd_dir).sum(dim=1).clamp(min=0)

  active = (cmd_speed > command_threshold).float()
  return forward_vel * in_stance.float() * active


def any_foot_near_ground(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  std: float = 0.20,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  board_half_length: float = 0.295,
  board_half_width: float = 0.195,
) -> torch.Tensor:
  """Reward an OFF-board foot being near world-frame z=0 (ground).

  The earlier version rewarded the lowest foot regardless of whether it
  was on the deck. That accidentally paid substantial reward to the
  on-board foot simply for riding low on the board, which is not the
  intended signal.

  We now ignore feet that are inside the board footprint and only look
  at the lowest OFF-board foot. If no foot is off-board, the reward is 0.
  """
  robot: Entity = env.scene[asset_cfg.name]
  _, foot_pos_b = _foot_positions_wrt_board(env, asset_cfg, roller_cfg)
  on_board = _foot_on_board_pos_mask(
    foot_pos_b, board_half_length=board_half_length, board_half_width=board_half_width
  )

  foot_z = robot.data.body_link_pos_w[:, asset_cfg.body_ids, 2].clamp(min=0.0)
  off_board_z = torch.where(on_board, torch.full_like(foot_z, float("inf")), foot_z)
  min_off_board_z = off_board_z.min(dim=1).values
  has_off_board_foot = (~on_board).any(dim=1)
  reward = torch.exp(-min_off_board_z.square() / std**2)
  return reward * has_off_board_foot.float()


def offboard_foot_height_m(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  board_half_length: float = 0.295,
  board_half_width: float = 0.195,
) -> torch.Tensor:
  """Mean world-frame height of the off-board foot, in metres.

  This is a metric, not a reward. It helps distinguish genuine recovery/lift
  from the low-foot shuffle that can still score well on forward progress.
  """
  robot: Entity = env.scene[asset_cfg.name]
  foot_pos_w, foot_pos_b = _foot_positions_wrt_board(env, asset_cfg, roller_cfg)
  on_board = _foot_on_board_pos_mask(
    foot_pos_b, board_half_length=board_half_length, board_half_width=board_half_width
  )
  off_board = ~on_board
  foot_z = foot_pos_w[..., 2].clamp(min=0.0)
  off_board_z = torch.where(off_board, foot_z, torch.zeros_like(foot_z))
  count = off_board.float().sum(dim=1).clamp(min=1.0)
  return off_board_z.sum(dim=1) / count


def offboard_foot_recovery_rate(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  min_height: float = 0.10,
  board_half_length: float = 0.295,
  board_half_width: float = 0.195,
) -> torch.Tensor:
  """Metric: 1 when an off-board foot is lifted into recovery height.

  The successful 20k policy skates, but visually uses very small ground-foot
  movements. This metric separates "foot planted in XOR stance" from a true
  push-and-reset cycle without affecting learning.
  """
  foot_pos_w, foot_pos_b = _foot_positions_wrt_board(env, asset_cfg, roller_cfg)
  on_board = _foot_on_board_pos_mask(
    foot_pos_b, board_half_length=board_half_length, board_half_width=board_half_width
  )
  off_board = ~on_board
  recovered = (off_board & (foot_pos_w[..., 2] > min_height)).any(dim=1)
  return (on_board.any(dim=1) & recovered).float()


def offboard_foot_swing_clearance_m(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  board_half_length: float = 0.295,
  board_half_width: float = 0.195,
) -> torch.Tensor:
  """Metric: maximum off-board foot height above the ground."""
  foot_pos_w, foot_pos_b = _foot_positions_wrt_board(env, asset_cfg, roller_cfg)
  on_board = _foot_on_board_pos_mask(
    foot_pos_b, board_half_length=board_half_length, board_half_width=board_half_width
  )
  off_board_z = torch.where(
    ~on_board, foot_pos_w[..., 2].clamp(min=0.0), torch.zeros_like(foot_pos_w[..., 2])
  )
  return off_board_z.max(dim=1).values


def offboard_foot_trailing_distance_m(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  ground_z_max: float = 0.12,
  board_half_length: float = 0.295,
  board_half_width: float = 0.195,
) -> torch.Tensor:
  """Metric: how far the grounded push foot trails behind the board foot.

  A tiny-shuffle policy keeps this small; a clearer skating stroke should show
  a larger fore-aft separation during push contact.
  """
  foot_pos_w, foot_pos_b = _foot_positions_wrt_board(env, asset_cfg, roller_cfg)
  on_board = _foot_on_board_pos_mask(
    foot_pos_b, board_half_length=board_half_length, board_half_width=board_half_width
  )
  active_offboard = (~on_board) & (foot_pos_w[..., 2] < ground_z_max)

  on_weights = on_board.float()
  off_weights = active_offboard.float()
  onboard_x = (foot_pos_b[..., 0] * on_weights).sum(dim=1) / on_weights.sum(
    dim=1
  ).clamp(min=1.0)
  trailing = (onboard_x.unsqueeze(1) - foot_pos_b[..., 0]).clamp(min=0.0)
  value = (trailing * off_weights).sum(dim=1) / off_weights.sum(dim=1).clamp(min=1.0)
  active = on_board.any(dim=1) & active_offboard.any(dim=1)
  return torch.where(active, value, torch.zeros_like(value))


def offboard_foot_lateral_offset_m(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  ground_z_max: float = 0.12,
  board_half_length: float = 0.295,
  board_half_width: float = 0.195,
) -> torch.Tensor:
  """Metric: side-step distance of the grounded off-board foot from board center."""
  foot_pos_w, foot_pos_b = _foot_positions_wrt_board(env, asset_cfg, roller_cfg)
  on_board = _foot_on_board_pos_mask(
    foot_pos_b, board_half_length=board_half_length, board_half_width=board_half_width
  )
  active_offboard = (~on_board) & (foot_pos_w[..., 2] < ground_z_max)
  weights = active_offboard.float()
  value = (foot_pos_b[..., 1].abs() * weights).sum(dim=1) / weights.sum(dim=1).clamp(
    min=1.0
  )
  return torch.where(
    active_offboard.any(dim=1), value, torch.zeros_like(value)
  )


def offboard_foot_recovery_height(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  target_height: float = 0.16,
  std: float = 0.05,
  min_board_speed: float = 0.20,
  trunk_min_height: float = 0.50,
  board_half_length: float = 0.295,
  board_half_width: float = 0.195,
) -> torch.Tensor:
  """Reward lifting the off-board foot during a board-moving recovery phase.

  The push terms reward the foot-down XOR phase. Without a complementary
  recovery signal, the policy learns a low-foot shuffle because lifting the
  ground foot temporarily turns off the push reward. This term only becomes
  active once the board is already moving, so it encourages a short lift/reset
  phase rather than replacing propulsion.
  """
  robot: Entity = env.scene[asset_cfg.name]
  foot_pos_w, foot_pos_b = _foot_positions_wrt_board(env, asset_cfg, roller_cfg)
  on_board = _foot_on_board_pos_mask(
    foot_pos_b, board_half_length=board_half_length, board_half_width=board_half_width
  )
  off_board = ~on_board
  foot_z = foot_pos_w[..., 2].clamp(min=0.0)
  height_reward = torch.exp(-torch.square(foot_z - target_height) / std**2)
  height_reward = torch.where(off_board, height_reward, torch.zeros_like(height_reward))
  best_offboard = height_reward.max(dim=1).values

  trunk_z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  board_speed = board_forward_speed_mps(env, command_name, asset_cfg=roller_cfg)
  active = (
    on_board.any(dim=1)
    & off_board.any(dim=1)
    & (trunk_z > trunk_min_height)
    & (board_speed > min_board_speed)
  )
  return best_offboard * active.float()


def offboard_foot_flatness_error(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  ground_z_max: float = 0.12,
  board_half_length: float = 0.295,
  board_half_width: float = 0.195,
) -> torch.Tensor:
  """Metric/penalty for pushing with the side edge of the off-board foot.

  Returns 0 when a near-ground off-board foot is flat (its local z axis is
  vertical in world frame), and approaches 1 when the foot rolls onto its
  side. The mask only includes off-board feet near the ground, so recovery
  lift is not punished.
  """
  robot: Entity = env.scene[asset_cfg.name]
  foot_pos_w, foot_pos_b = _foot_positions_wrt_board(env, asset_cfg, roller_cfg)
  on_board = _foot_on_board_pos_mask(
    foot_pos_b, board_half_length=board_half_length, board_half_width=board_half_width
  )
  near_ground = foot_pos_w[..., 2] < ground_z_max
  active_foot = (~on_board) & near_ground

  foot_quat_w = robot.data.body_link_quat_w[:, asset_cfg.body_ids, :]
  b = foot_quat_w.shape[0]
  e_z = torch.zeros(b * 2, 3, device=foot_quat_w.device)
  e_z[:, 2] = 1.0
  foot_z_w = quat_apply(foot_quat_w.reshape(-1, 4), e_z).reshape(b, 2, 3)
  flatness_error = 1.0 - foot_z_w[..., 2].abs().clamp(max=1.0)

  active_count = active_foot.float().sum(dim=1)
  summed_error = (flatness_error * active_foot.float()).sum(dim=1)
  return torch.where(
    active_count > 0,
    summed_error / active_count.clamp(min=1.0),
    torch.zeros_like(summed_error),
  )


def xor_stance_pos_rate(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  ground_z_max: float = 0.08,
) -> torch.Tensor:
  """1 per step in position-based XOR stance, 0 otherwise.

  Bypasses contact sensors. Logged at meaningful weight = real reward
  driving stance maintenance.
  """
  return _foot_xor_stance_pos(env, asset_cfg, roller_cfg, ground_z_max).float()


def onboard_foot_yaw_error_abs(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  board_half_length: float = 0.295,
  board_half_width: float = 0.195,
) -> torch.Tensor:
  """Metric: absolute yaw error of the on-board foot relative to the deck.

  Returns radians. A value near 0 means the foot's +x axis points along the
  board's +x axis. This catches the stance-foot twist seen in visual playback:
  the foot can keep its position on the board while yawing enough that the
  robot compensates with a sideways push step.
  """
  robot: Entity = env.scene[asset_cfg.name]
  roller: Entity = env.scene[roller_cfg.name]

  _, foot_pos_b = _foot_positions_wrt_board(env, asset_cfg, roller_cfg)
  on_board = _foot_on_board_pos_mask(
    foot_pos_b, board_half_length=board_half_length, board_half_width=board_half_width
  )

  foot_quat_w = robot.data.body_link_quat_w[:, asset_cfg.body_ids, :]
  b = foot_quat_w.shape[0]
  e_x = torch.zeros(b * 2, 3, device=foot_quat_w.device)
  e_x[:, 0] = 1.0
  foot_fwd_w = quat_apply(foot_quat_w.reshape(-1, 4), e_x).reshape(b, 2, 3)

  board_quat = roller.data.root_link_quat_w.unsqueeze(1).expand(-1, 2, -1)
  foot_fwd_b = quat_apply_inverse(
    board_quat.reshape(-1, 4), foot_fwd_w.reshape(-1, 3)
  ).reshape_as(foot_fwd_w)

  yaw_error = torch.atan2(foot_fwd_b[..., 1], foot_fwd_b[..., 0]).abs()
  weights = on_board.float()
  denom = weights.sum(dim=1).clamp(min=1e-6)
  has_onboard_foot = on_board.any(dim=1).float()
  return (yaw_error * weights).sum(dim=1) / denom * has_onboard_foot


def onboard_foot_yaw_alignment_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Penalty term for stance-foot yaw twist relative to the board.

  Intended for use with a negative weight. ``1 - cos(error)`` is gentle near
  zero but grows quickly once the board foot yaws far enough to force a
  compensating side-step.
  """
  yaw_error = onboard_foot_yaw_error_abs(env, asset_cfg, roller_cfg)
  return 1.0 - torch.cos(yaw_error)


def offboard_foot_yaw_error_abs(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  ground_z_max: float = 0.12,
  board_half_length: float = 0.295,
  board_half_width: float = 0.195,
) -> torch.Tensor:
  """Metric: yaw error of the near-ground off-board foot vs board heading.

  This captures the visual failure where the ground foot rotates inward and
  the robot side-steps or stalls after a few pushes. The mask only includes
  off-board feet near the ground, so lifted recovery motion is not counted.
  """
  robot: Entity = env.scene[asset_cfg.name]
  roller: Entity = env.scene[roller_cfg.name]

  foot_pos_w, foot_pos_b = _foot_positions_wrt_board(env, asset_cfg, roller_cfg)
  on_board = _foot_on_board_pos_mask(
    foot_pos_b, board_half_length=board_half_length, board_half_width=board_half_width
  )
  active = (~on_board) & (foot_pos_w[..., 2] < ground_z_max)

  foot_quat_w = robot.data.body_link_quat_w[:, asset_cfg.body_ids, :]
  b = foot_quat_w.shape[0]
  e_x = torch.zeros(b * 2, 3, device=foot_quat_w.device)
  e_x[:, 0] = 1.0
  foot_fwd_w = quat_apply(foot_quat_w.reshape(-1, 4), e_x).reshape(b, 2, 3)

  board_quat = roller.data.root_link_quat_w.unsqueeze(1).expand(-1, 2, -1)
  foot_fwd_b = quat_apply_inverse(
    board_quat.reshape(-1, 4), foot_fwd_w.reshape(-1, 3)
  ).reshape_as(foot_fwd_w)

  yaw_error = torch.atan2(foot_fwd_b[..., 1], foot_fwd_b[..., 0]).abs()
  weights = active.float()
  denom = weights.sum(dim=1).clamp(min=1e-6)
  has_active_foot = active.any(dim=1).float()
  return (yaw_error * weights).sum(dim=1) / denom * has_active_foot


def offboard_foot_yaw_alignment_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Penalty term for ground-foot toe-in/toe-out relative to the board.

  Intended for use with a negative weight. This targets the observed failure
  mode where the pushing foot rotates sideways, producing a side-step instead
  of a clean skateboard stroke. The underlying metric only activates for the
  near-ground off-board foot, so recovery lift is not punished.
  """
  yaw_error = offboard_foot_yaw_error_abs(env, asset_cfg, roller_cfg)
  return 1.0 - torch.cos(yaw_error)


def offboard_ground_knee_velocity_abs(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  ground_z_max: float = 0.12,
  board_half_length: float = 0.295,
  board_half_width: float = 0.195,
) -> torch.Tensor:
  """Metric: absolute knee-pitch velocity of the grounded off-board leg.

  This is only a diagnostic for now. It tells us whether the skater is using
  the ground-leg knee during the push phase or locking the leg and side-stepping.
  """
  robot: Entity = env.scene[asset_cfg.name]
  foot_pos_w, foot_pos_b = _foot_positions_wrt_board(env, asset_cfg, roller_cfg)
  on_board = _foot_on_board_pos_mask(
    foot_pos_b, board_half_length=board_half_length, board_half_width=board_half_width
  )
  active = (~on_board) & (foot_pos_w[..., 2] < ground_z_max)

  knee_vel = robot.data.joint_vel[:, asset_cfg.joint_ids].abs()
  weights = active.float()
  denom = weights.sum(dim=1).clamp(min=1e-6)
  has_active_foot = active.any(dim=1).float()
  return (knee_vel * weights).sum(dim=1) / denom * has_active_foot


def board_forward_speed_mps(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.05,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Metric: board forward speed along the commanded direction, in m/s."""
  roller: Entity = env.scene[asset_cfg.name]
  robot: Entity = env.scene[robot_cfg.name]
  cmd_xy = _cmd_world_xy(env, command_name, robot)
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  cmd_dir = cmd_xy / (cmd_speed.unsqueeze(1) + 1e-6)
  board_vel_xy = roller.data.root_link_lin_vel_w[:, :2]
  progress = (board_vel_xy * cmd_dir).sum(dim=1).clamp(min=0.0)
  return progress * (cmd_speed > command_threshold).float()


def robot_board_yaw_diff_abs(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Metric: absolute robot-board yaw difference in radians."""
  robot: Entity = env.scene[robot_cfg.name]
  roller: Entity = env.scene[roller_cfg.name]
  trunk_fwd = quat_apply(
    robot.data.root_link_quat_w,
    torch.tensor([1.0, 0.0, 0.0], device=env.device).expand(env.num_envs, -1),
  )[:, :2]
  board_fwd = quat_apply(
    roller.data.root_link_quat_w,
    torch.tensor([1.0, 0.0, 0.0], device=env.device).expand(env.num_envs, -1),
  )[:, :2]
  yaw_r = torch.atan2(trunk_fwd[:, 1], trunk_fwd[:, 0])
  yaw_b = torch.atan2(board_fwd[:, 1], board_fwd[:, 0])
  diff = yaw_r - yaw_b
  return torch.atan2(torch.sin(diff), torch.cos(diff)).abs()


def dbg_xor_stance_rate(
  env: ManagerBasedRlEnv,
  ground_sensor_name: str,
  board_sensor_name: str,
) -> torch.Tensor:
  """Diagnostic: contact-sensor-based XOR rate (kept for comparison)."""
  ground_sensor: ContactSensor = env.scene[ground_sensor_name]
  board_sensor: ContactSensor = env.scene[board_sensor_name]
  assert ground_sensor.data.found is not None
  assert board_sensor.data.found is not None
  ground = ground_sensor.data.found > 0
  board = board_sensor.data.found > 0
  other_board_only = board.flip(dims=[1]) & ~ground.flip(dims=[1])
  return (ground & ~board & other_board_only).any(dim=1).float()


def dbg_any_board_contact(
  env: ManagerBasedRlEnv,
  board_sensor_name: str,
) -> torch.Tensor:
  """Diagnostic: 1 if any foot has board contact this step, else 0.

  Lets us tell whether the board contact sensor is firing at all. If
  this stays at 0 even at episode start (spawn in push stance), the
  issue is sensor/contact detection, not policy behavior.
  """
  sensor: ContactSensor = env.scene[board_sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).any(dim=1).float()


def dbg_any_ground_contact(
  env: ManagerBasedRlEnv,
  ground_sensor_name: str,
) -> torch.Tensor:
  """Diagnostic: 1 if any foot has ground contact this step, else 0."""
  sensor: ContactSensor = env.scene[ground_sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).any(dim=1).float()


def dbg_trunk_forward_velocity(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Diagnostic: trunk velocity component along cmd direction (clamped ≥ 0).

  Reads as raw m/s per step. Logged at small weight; divide log by
  weight for ep total, by ep_len for per-step average velocity.
  """
  robot: Entity = env.scene[asset_cfg.name]
  cmd_xy = _cmd_world_xy(env, command_name, robot)
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  cmd_dir = cmd_xy / (cmd_speed.unsqueeze(1) + 1e-6)
  trunk_vel_w = robot.data.root_link_lin_vel_w[:, :2]
  return (trunk_vel_w * cmd_dir).sum(dim=1).clamp(min=0)


def trunk_board_aligned_penalty(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Penalise trunk yaw misalignment with board forward axis (world xy).

  Returns ``1 - cos(angle)`` where ``angle`` is the planar angle between
  the trunk's +x axis and the board's +x axis in world frame. 0 when
  aligned, 1 at 90°, 2 at 180°. Applied with a negative weight.

  Targets the *sustained-state* yaw deviation that ``robot_yaw_deviation``
  (rate-based) only fires on during active rotation. A helicopter/spin
  tends to leave the trunk off-heading at rest; this term makes that
  expensive every step.
  """
  robot: Entity = env.scene[robot_cfg.name]
  roller: Entity = env.scene[roller_cfg.name]

  trunk_quat_w = robot.data.root_link_quat_w
  board_quat_w = roller.data.root_link_quat_w

  b = trunk_quat_w.shape[0]
  e_x = torch.zeros(b, 3, device=trunk_quat_w.device)
  e_x[:, 0] = 1.0

  trunk_fwd = quat_apply(trunk_quat_w, e_x)[:, :2]
  board_fwd = quat_apply(board_quat_w, e_x)[:, :2]

  trunk_fwd = trunk_fwd / (
    torch.linalg.norm(trunk_fwd, dim=1, keepdim=True) + 1e-6
  )
  board_fwd = board_fwd / (
    torch.linalg.norm(board_fwd, dim=1, keepdim=True) + 1e-6
  )

  cos_angle = (trunk_fwd * board_fwd).sum(dim=1).clamp(min=-1.0, max=1.0)
  return 1.0 - cos_angle


def foot_angular_velocity_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Squared penalty on foot-link angular velocity magnitude (world frame).

  Directly targets the "helicopter rotor" limb-spin exploit: a fast
  swinging/twisting foot has high ang_vel regardless of whether the
  rotation is around the hip (orbital swing), the ankle (yaw twist),
  or a combination. Trunk yaw penalty (robot_yaw_deviation) and base
  slip penalty see only the *body*, so limb-spin was previously free.

  Squared magnitude so mild foot rotation during normal gait is cheap
  and high-rate twisting is expensive. Averaged across both feet.
  """
  robot: Entity = env.scene[asset_cfg.name]
  foot_ang_vel_w = robot.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :]
  # [B, 2, 3] → squared magnitude per foot → mean over feet.
  sq = torch.sum(foot_ang_vel_w * foot_ang_vel_w, dim=-1)  # [B, 2]
  return sq.mean(dim=1)


def board_foot_aligned_with_command(
  env: ManagerBasedRlEnv,
  board_sensor_name: str,
  command_name: str,
  asset_cfg: SceneEntityCfg,
  command_threshold: float = 0.1,
  phase_cycle_time: float | None = None,
  phase_lo: float = 0.0,
  phase_hi: float = 1.0,
) -> torch.Tensor:
  """Reward the on-board foot pointing along the commanded direction.

  For each foot on the board, computes the cosine between the foot's
  forward axis (body +x rotated into world) and the commanded planar
  direction, clamped to [0, 1]. Averages over feet that are on the board.
  """
  robot: Entity = env.scene[asset_cfg.name]
  board_sensor: ContactSensor = env.scene[board_sensor_name]
  assert board_sensor.data.found is not None

  board_mask = (board_sensor.data.found > 0).float()  # [B, 2]

  foot_quat_w = robot.data.body_link_quat_w[:, asset_cfg.body_ids, :]
  # [B, 2, 4]
  b = foot_quat_w.shape[0]
  e_x = torch.zeros(b * 2, 3, device=foot_quat_w.device)
  e_x[:, 0] = 1.0
  foot_fwd_w = quat_apply(foot_quat_w.reshape(-1, 4), e_x).reshape(b, 2, 3)
  foot_fwd_xy = foot_fwd_w[..., :2]  # [B, 2, 2]

  cmd_xy = _cmd_world_xy(env, command_name, robot)
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  cmd_dir = cmd_xy / (cmd_speed.unsqueeze(1) + 1e-6)

  alignment = (foot_fwd_xy * cmd_dir.unsqueeze(1)).sum(dim=-1)  # [B, 2]
  alignment = alignment.clamp(min=0.0)

  weighted = alignment * board_mask
  mask_sum = board_mask.sum(dim=1).clamp(min=1e-6)
  reward = weighted.sum(dim=1) / mask_sum
  # If no foot is on board, return 0 (no signal, not -1).
  reward = reward * (board_mask.sum(dim=1) > 0).float()

  active = (cmd_speed > command_threshold).float()
  out = reward * active
  if phase_cycle_time is not None:
    out = out * _phase_mask(env, phase_cycle_time, phase_lo, phase_hi)
  return out


def board_speed_reward(
  env: ManagerBasedRlEnv,
  contact_sensor_name: str,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Reward any board planar speed while at least one foot is on the board.

  Direction-agnostic: rewards ‖v_board‖ regardless of heading. Kept at
  low weight as a small exploration signal — the dominant board-progress
  signal is board_displacement_reward which cannot be gamed by oscillation.
  """
  roller: Entity = env.scene[roller_cfg.name]
  board_speed = torch.linalg.norm(roller.data.root_link_lin_vel_w[:, :2], dim=1)
  mounted = _feet_on_board_mask(env, contact_sensor_name)
  return board_speed * mounted


def board_displacement_reward(
  env: ManagerBasedRlEnv,
  contact_sensor_name: str,
  max_displacement: float = 3.0,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Reward the board's net Euclidean distance from its episode start position.

  Oscillation (stepping back and forth) keeps the board near its start
  so displacement ≈ 0 and this reward pays nothing. Only genuine travel
  away from the start position earns reward, monotonically up to
  ``max_displacement`` metres. Gated on at least one foot on the board
  so the robot cannot earn it by kicking the board away and watching it
  roll.

  The start position is written to ``env._board_start_pos_w`` by the
  ``reset_skate_scene`` event at the start of every episode.
  """
  roller: Entity = env.scene[roller_cfg.name]
  start = getattr(env, "_board_start_pos_w", None)
  if start is None:
    return torch.zeros(env.num_envs, device=env.device)
  displacement = torch.linalg.norm(
    roller.data.root_link_pos_w[:, :2] - start, dim=1
  ).clamp(max=max_displacement)
  mounted = _feet_on_board_mask(env, contact_sensor_name)
  return displacement * mounted


def push_foot_rail_reward(
  env: ManagerBasedRlEnv,
  ground_sensor_name: str,
  board_sensor_name: str,
  command_name: str,
  asset_cfg: SceneEntityCfg,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
  rail_inner_y: float = 0.195,
  rail_outer_y: float = 0.42,
  vel_scale: float = 0.5,
  board_vel_scale: float = 1.0,
  command_threshold: float = 0.1,
) -> torch.Tensor:
  """Cascading guide-rail reward for the push foot.

  Imaginary rails run parallel to the board's long axis, just outside the
  deck edge. The reward has three nested levels:

    1. Presence (base):    foot is on the ground, NOT on the board, and
                           inside the rail zone laterally
                           [rail_inner_y, rail_outer_y] in board frame.
    2. Velocity (bonus):   foot is in the zone AND moving
                           (+ vel_scale * ‖v_foot‖).
    3. Contribution (top): foot is in the zone AND the board is gaining
                           speed along the command direction
                           (+ board_vel_scale * v_board · cmd_dir).

  Each level is strictly gated by the previous, so the gradient always
  points toward both being in the right place AND moving productively.
  """
  robot: Entity = env.scene[asset_cfg.name]
  roller: Entity = env.scene[roller_cfg.name]
  ground_sensor: ContactSensor = env.scene[ground_sensor_name]
  board_sensor: ContactSensor = env.scene[board_sensor_name]
  assert ground_sensor.data.found is not None
  assert board_sensor.data.found is not None

  ground_mask = (ground_sensor.data.found > 0).float()  # [B, 2]
  board_mask = (board_sensor.data.found > 0).float()  # [B, 2]
  # Only the foot that is on the ground but NOT on the board counts.
  off_board_ground = ground_mask * (1.0 - board_mask)  # [B, 2]

  # Foot position relative to board, in board frame.
  foot_pos_w = robot.data.body_link_pos_w[:, asset_cfg.body_ids, :]  # [B, 2, 3]
  board_pos_w = roller.data.root_link_pos_w  # [B, 3]
  board_quat_w = roller.data.root_link_quat_w  # [B, 4]
  rel_pos_w = foot_pos_w - board_pos_w.unsqueeze(1)  # [B, 2, 3]
  b = foot_pos_w.shape[0]
  board_quat_exp = board_quat_w.unsqueeze(1).expand(-1, 2, -1).reshape(-1, 4)
  rel_pos_b = quat_apply_inverse(
    board_quat_exp, rel_pos_w.reshape(-1, 3)
  ).reshape(b, 2, 3)

  foot_y_abs = rel_pos_b[:, :, 1].abs()  # [B, 2], lateral dist from board centre
  in_rail = (
    (foot_y_abs >= rail_inner_y) & (foot_y_abs <= rail_outer_y)
  ).float()  # [B, 2]

  # Level 1 — presence in rail zone.
  presence = off_board_ground * in_rail  # [B, 2]

  # Level 2 — foot speed.
  foot_vel_w = robot.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2]  # [B, 2, 2]
  foot_speed = torch.linalg.norm(foot_vel_w, dim=-1)  # [B, 2]

  # Level 3 — board velocity along command direction.
  cmd_xy = _cmd_world_xy(env, command_name, robot)
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  cmd_dir = cmd_xy / (cmd_speed.unsqueeze(1) + 1e-6)
  board_vel_along_cmd = (
    roller.data.root_link_lin_vel_w[:, :2] * cmd_dir
  ).sum(dim=1).clamp(min=0.0)  # [B]

  per_foot = presence * (
    1.0
    + vel_scale * foot_speed
    + board_vel_scale * board_vel_along_cmd.unsqueeze(1)
  )
  reward = per_foot.sum(dim=1)

  active = (cmd_speed > command_threshold).float()
  return reward * active


def push_stance_reward(
  env: ManagerBasedRlEnv,
  ground_sensor_name: str,
  board_sensor_name: str,
  command_name: str,
  asset_cfg: SceneEntityCfg,
  command_threshold: float = 0.1,
  d_max: float = 0.4,
  phase_cycle_time: float | None = None,
  phase_lo: float = 0.0,
  phase_hi: float = 1.0,
) -> torch.Tensor:
  """Canonical push stance: one foot planted on the ground BEHIND the base
  (along the command direction), the other foot purely on the board, with
  forward progress along the command.

  per_foot_i = 1[foot_i on ground] * 1[other foot on board] * 1[foot_i not on board]
               * (1 + clamp(d_behind_i / d_max, 0, 1))
  reward     = sum_i per_foot_i * max(0, v_base . cmd_dir)

  Everything is computed in world frame, with the command rotated out of
  the robot body frame. Gated on an active command.
  """
  robot: Entity = env.scene[asset_cfg.name]
  ground_sensor: ContactSensor = env.scene[ground_sensor_name]
  board_sensor: ContactSensor = env.scene[board_sensor_name]
  assert ground_sensor.data.found is not None
  assert board_sensor.data.found is not None

  ground_mask = (ground_sensor.data.found > 0).float()  # [B, 2]
  board_mask = (board_sensor.data.found > 0).float()  # [B, 2]

  other_board = board_mask.flip(dims=[1])
  other_not_ground = 1.0 - ground_mask.flip(dims=[1])
  stance_mask = ground_mask * other_board * other_not_ground  # [B, 2]

  cmd_xy = _cmd_world_xy(env, command_name, robot)
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  cmd_dir = cmd_xy / (cmd_speed.unsqueeze(1) + 1e-6)

  foot_pos_w = robot.data.body_link_pos_w[:, asset_cfg.body_ids, :2]  # [B, 2, 2]
  base_pos_w = robot.data.root_link_pos_w[:, :2].unsqueeze(1)  # [B, 1, 2]
  rel = foot_pos_w - base_pos_w
  d_behind = -(rel * cmd_dir.unsqueeze(1)).sum(dim=-1)  # [B, 2]
  d_behind_norm = (d_behind / d_max).clamp(0.0, 1.0)

  v_base = robot.data.root_link_lin_vel_w[:, :2]
  v_fwd = (v_base * cmd_dir).sum(dim=1).clamp(min=0.0)  # [B]

  per_foot = stance_mask * (1.0 + d_behind_norm)
  reward = per_foot.sum(dim=1) * v_fwd

  active = (cmd_speed > command_threshold).float()
  out = reward * active
  if phase_cycle_time is not None:
    out = out * _phase_mask(env, phase_cycle_time, phase_lo, phase_hi)
  return out


def robot_yaw_deviation(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Penalize robot trunk yaw-rate deviation from the commanded yaw rate.

  Squared deviation so small wobble is cheap but large spins are expensive.
  Paired with a negative weight, this crushes the ``rotate-body-for-
  momentum'' exploit without forbidding normal gait yaw.
  """
  robot: Entity = env.scene[asset_cfg.name]
  yaw_rate = robot.data.root_link_ang_vel_w[:, 2]
  commanded = env.command_manager.get_command(command_name)[:, 2]
  return torch.square(yaw_rate - commanded)


def robot_lateral_slip(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Penalize robot base velocity component perpendicular to the command.

  Extracts the component of body-frame planar velocity orthogonal to the
  commanded direction. Fires when the robot side-steps or drifts sideways
  rather than moving along the command. Only active when a nontrivial
  command is given.
  """
  robot: Entity = env.scene[asset_cfg.name]
  v_xy = robot.data.root_link_lin_vel_b[:, :2]
  command = env.command_manager.get_command(command_name)
  cmd_xy = command[:, :2]
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  cmd_dir = cmd_xy / (cmd_speed.unsqueeze(1) + 1e-6)
  along = (v_xy * cmd_dir).sum(dim=1, keepdim=True)
  perp = v_xy - along * cmd_dir
  perp_speed = torch.linalg.norm(perp, dim=1)
  active = (cmd_speed > command_threshold).float()
  return perp_speed * active


def board_yaw_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Penalize unintended board yaw when no yaw is commanded."""
  roller: Entity = env.scene[asset_cfg.name]
  board_yaw_rate = roller.data.root_link_ang_vel_w[:, 2]
  command = env.command_manager.get_command(command_name)
  commanded_yaw = command[:, 2]
  error = torch.square(board_yaw_rate - commanded_yaw)
  return error


def board_lateral_speed_mps(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.05,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Metric: board velocity perpendicular to the commanded direction."""
  roller: Entity = env.scene[asset_cfg.name]
  cmd_xy = _cmd_world_xy(env, command_name, roller)
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  cmd_dir = cmd_xy / (cmd_speed.unsqueeze(1) + 1e-6)
  lateral_dir = torch.stack((-cmd_dir[:, 1], cmd_dir[:, 0]), dim=1)
  lateral_speed = (roller.data.root_link_lin_vel_w[:, :2] * lateral_dir).sum(
    dim=1
  ).abs()
  return lateral_speed * (cmd_speed > command_threshold).float()


def board_yaw_rate_abs(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Metric: absolute board yaw rate in rad/s."""
  roller: Entity = env.scene[asset_cfg.name]
  return roller.data.root_link_ang_vel_w[:, 2].abs()


def trunk_vertical_motion_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Penalize trunk vertical velocity to discourage hopping/bouncing.

  Skateboard pushing is a horizontal motion — any meaningful vertical
  trunk velocity is either a hop (spastic start) or a crouch-jump exploit.
  Squared cost on root z-velocity; horizontal motion is untouched.
  """
  robot: Entity = env.scene[asset_cfg.name]
  return torch.square(robot.data.root_com_vel_w[:, 2])


def trunk_height_reward(
  env: ManagerBasedRlEnv,
  target_height: float = 0.55,
  std: float = 0.1,
  std_above: float = 0.2,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Asymmetric Gaussian peaking at the push-stance trunk height.

  Target 0.55 m = trunk height when the off-board leg is straight on
  the ground and the on-board leg bends ~40° to plant on the 12 cm
  deck (analytical push pose, see roller_constants._PUSH_TRUNK_Z).

  Below the target the Gaussian is tight (``std``) so the policy is
  pulled back up to push-stance height. Above the target the Gaussian
  is wider (``std_above``) — a slight degrade rather than a hard cliff
  — so the value function still has a usable gradient back down after
  small overshoots, while parallel-on-board postures (~0.62 m, ~0.67 m)
  earn meaningfully less than the push pose. trunk_too_low termination
  at 0.40 m bounds the lower side.
  """
  robot: Entity = env.scene[asset_cfg.name]
  trunk_z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  diff = trunk_z - target_height
  sq = torch.square(diff)
  reward_below = torch.exp(-sq / std**2)
  reward_above = torch.exp(-sq / std_above**2)
  return torch.where(diff > 0, reward_above, reward_below)


def sustained_push_reward(
  env: ManagerBasedRlEnv,
  command_name: str,
  ground_sensor_name: str,
  board_sensor_name: str,
  command_threshold: float = 0.05,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  roller_cfg: SceneEntityCfg = _ROLLER_CFG,
) -> torch.Tensor:
  """Reward board forward speed in the XOR (one-foot-on-board) stance.

  Rewarding `board_speed × push_stance_indicator` creates a gradient the
  policy climbs by *repeating* the push: speed only accumulates if the
  board keeps moving forward while the push stance holds, so reward goes
  up with every successful push cycle. Complements directional_push
  (which rewards the instantaneous push kinematics) with an outcome
  signal (board actually moving forward from that push).
  """
  robot: Entity = env.scene[robot_cfg.name]
  roller: Entity = env.scene[roller_cfg.name]
  ground_sensor: ContactSensor = env.scene[ground_sensor_name]
  board_sensor: ContactSensor = env.scene[board_sensor_name]
  assert ground_sensor.data.found is not None
  assert board_sensor.data.found is not None
  foot_on_ground = ground_sensor.data.found > 0  # [B, 2]
  foot_on_board = board_sensor.data.found > 0  # [B, 2]
  # XOR stance: one foot on ground only, the other on board only.
  xor_pair = (
    (foot_on_ground[:, 0] & ~foot_on_board[:, 0])
    & (foot_on_board[:, 1] & ~foot_on_ground[:, 1])
  ) | (
    (foot_on_ground[:, 1] & ~foot_on_board[:, 1])
    & (foot_on_board[:, 0] & ~foot_on_ground[:, 0])
  )
  cmd_xy = _cmd_world_xy(env, command_name, robot)
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  cmd_active = cmd_speed > command_threshold
  cmd_dir = cmd_xy / (cmd_speed.unsqueeze(1) + 1e-6)
  board_vel = roller.data.root_link_lin_vel_w[:, :2]
  speed_along_cmd = (board_vel * cmd_dir).sum(dim=1).clamp(min=0.0)
  active = (xor_pair & cmd_active).float()
  return speed_along_cmd * active


class SkatePushReferenceReward(ManagerTermBase):
  """DeepMimic-style phase-locked reference-pose reward for skate push cycle.

  Prescribes a simple mathematical reference trajectory for the hip-pitch
  and knee-pitch of push vs stance legs over a phase φ ∈ [0, 1). Per-env
  leg assignment is decided each step from foot-on-board contacts: if the
  left foot is on the board, the right leg is the push leg (and vice
  versa). Envs without a valid XOR stance receive zero reward.

  Push-leg reference (hip/knee pitch, rad):
    hip_ref(φ)  = hip_amp  * cos(2πφ)        # forward at φ=0, back at φ=0.5
    knee_ref(φ) = knee_mid + knee_amp*cos(2πφ)  # flex at φ=0, extend at φ=0.5
  Stance-leg reference:
    hip_stance  = stance_hip
    knee_stance = stance_knee

  Reward = exp(-kappa * mean_squared_error_over_four_joints), gated on
  XOR push stance. Gives dense per-step signal shaped by a plausible
  cadence without constraining the policy off-cycle.
  """

  def __init__(self, cfg, env: "ManagerBasedRlEnv"):
    super().__init__(env)
    robot: Entity = env.scene[cfg.params["robot_cfg"].name]
    # Cache joint indices in a fixed order:
    #   [0] left hip pitch, [1] right hip pitch,
    #   [2] left knee pitch, [3] right knee pitch.
    ids_lhp, _ = robot.find_joints(["Left_Hip_Pitch"])
    ids_rhp, _ = robot.find_joints(["Right_Hip_Pitch"])
    ids_lkp, _ = robot.find_joints(["Left_Knee_Pitch"])
    ids_rkp, _ = robot.find_joints(["Right_Knee_Pitch"])
    self._joint_ids = torch.tensor(
      [ids_lhp[0], ids_rhp[0], ids_lkp[0], ids_rkp[0]],
      dtype=torch.long,
      device=env.device,
    )

  def __call__(
    self,
    env: "ManagerBasedRlEnv",
    board_sensor_name: str,
    ground_sensor_name: str,
    robot_cfg: SceneEntityCfg = _ROBOT_CFG,
    cycle_time: float = 1.2,
    hip_amp: float = 0.30,
    knee_mid: float = 0.30,
    knee_amp: float = 0.30,
    stance_hip: float = 0.10,
    stance_knee: float = 0.35,
    kappa: float = 3.0,
  ) -> torch.Tensor:
    robot: Entity = env.scene[robot_cfg.name]
    ground_sensor: ContactSensor = env.scene[ground_sensor_name]
    board_sensor: ContactSensor = env.scene[board_sensor_name]
    assert ground_sensor.data.found is not None
    assert board_sensor.data.found is not None
    foot_on_ground = ground_sensor.data.found > 0  # [B, 2], order [L, R]
    foot_on_board = board_sensor.data.found > 0  # [B, 2]

    # XOR stance: exactly one foot on board, the other on ground.
    left_pushes = (
      foot_on_ground[:, 0]
      & ~foot_on_board[:, 0]
      & foot_on_board[:, 1]
      & ~foot_on_ground[:, 1]
    )  # right foot on board → left leg is push
    right_pushes = (
      foot_on_ground[:, 1]
      & ~foot_on_board[:, 1]
      & foot_on_board[:, 0]
      & ~foot_on_ground[:, 0]
    )  # left foot on board → right leg is push
    xor_pair = left_pushes | right_pushes

    # Phase φ ∈ [0, 1).
    phase = (env.episode_length_buf.float() * env.step_dt / cycle_time) % 1.0
    two_pi_phi = 2.0 * torch.pi * phase
    cos_phi = torch.cos(two_pi_phi)  # [B]

    # Reference joint angles per env given push-leg assignment.
    push_hip_ref = hip_amp * cos_phi  # [B]
    push_knee_ref = knee_mid + knee_amp * cos_phi  # [B]
    stance_hip_ref = torch.full_like(cos_phi, stance_hip)
    stance_knee_ref = torch.full_like(cos_phi, stance_knee)

    # Build [B, 4] reference in (LHP, RHP, LKP, RKP) order using leg masks.
    left_mask = left_pushes.float()
    right_mask = right_pushes.float()
    ref_lhp = left_mask * push_hip_ref + right_mask * stance_hip_ref
    ref_rhp = right_mask * push_hip_ref + left_mask * stance_hip_ref
    ref_lkp = left_mask * push_knee_ref + right_mask * stance_knee_ref
    ref_rkp = right_mask * push_knee_ref + left_mask * stance_knee_ref
    ref = torch.stack([ref_lhp, ref_rhp, ref_lkp, ref_rkp], dim=1)  # [B, 4]

    current = robot.data.joint_pos[:, self._joint_ids]  # [B, 4]
    err2 = torch.mean(torch.square(current - ref), dim=1)  # [B]
    reward = torch.exp(-kappa * err2)

    return reward * xor_pair.float()


class AsymmetricLegActionPenalty(ManagerTermBase):
  """Per-joint joint-velocity penalty with push/stance-aware weights.

  Intuition: the push leg (foot on the ground) is *supposed* to move; the
  stance leg (foot on the board) should stay quiet, and the foot glued to
  the deck should barely move at all — any ankle motion kicks the board
  away. A uniform action-rate penalty taxes these three cases equally,
  which is mis-specified.

  This term computes sum(joint_vel^2) per leg segment (hip+knee vs ankle)
  and applies per-env weights based on which foot is on the board:

    left foot on board (left = stance):
      L_hip_knee * stance_leg_w + L_ankle * stance_foot_w
      + R_hip_knee * push_w    + R_ankle * push_w
    mirror when right foot on board.
    when no XOR (both feet on board or both off): default_w * all.

  The term's RewardTermCfg.weight then scales the whole thing (typically
  negative). Acts in concert with the existing action_rate_l2 which
  penalises raw action rate symmetrically.
  """

  def __init__(self, cfg, env: "ManagerBasedRlEnv"):
    super().__init__(env)
    robot: Entity = env.scene[cfg.params["robot_cfg"].name]

    def _one(name: str) -> int:
      ids, _ = robot.find_joints([name])
      return ids[0]

    self._L_hip_knee = torch.tensor(
      [
        _one("Left_Hip_Pitch"),
        _one("Left_Hip_Roll"),
        _one("Left_Hip_Yaw"),
        _one("Left_Knee_Pitch"),
      ],
      dtype=torch.long,
      device=env.device,
    )
    self._R_hip_knee = torch.tensor(
      [
        _one("Right_Hip_Pitch"),
        _one("Right_Hip_Roll"),
        _one("Right_Hip_Yaw"),
        _one("Right_Knee_Pitch"),
      ],
      dtype=torch.long,
      device=env.device,
    )
    self._L_ankle = torch.tensor(
      [_one("Left_Ankle_Pitch"), _one("Left_Ankle_Roll")],
      dtype=torch.long,
      device=env.device,
    )
    self._R_ankle = torch.tensor(
      [_one("Right_Ankle_Pitch"), _one("Right_Ankle_Roll")],
      dtype=torch.long,
      device=env.device,
    )

  def __call__(
    self,
    env: "ManagerBasedRlEnv",
    board_sensor_name: str,
    robot_cfg: SceneEntityCfg = _ROBOT_CFG,
    push_weight: float = 0.3,
    stance_leg_weight: float = 2.0,
    stance_foot_weight: float = 10.0,
    default_weight: float = 1.0,
  ) -> torch.Tensor:
    robot: Entity = env.scene[robot_cfg.name]
    board_sensor: ContactSensor = env.scene[board_sensor_name]
    assert board_sensor.data.found is not None
    foot_on_board = board_sensor.data.found > 0  # [B, 2], order [L, R]

    left_stance = foot_on_board[:, 0] & ~foot_on_board[:, 1]
    right_stance = foot_on_board[:, 1] & ~foot_on_board[:, 0]
    no_xor = ~(left_stance | right_stance)

    v2 = torch.square(robot.data.joint_vel)  # [B, nJ]
    L_hk = v2[:, self._L_hip_knee].sum(dim=1)
    R_hk = v2[:, self._R_hip_knee].sum(dim=1)
    L_ank = v2[:, self._L_ankle].sum(dim=1)
    R_ank = v2[:, self._R_ankle].sum(dim=1)

    total = (
      left_stance.float()
      * (
        stance_leg_weight * L_hk
        + push_weight * R_hk
        + stance_foot_weight * L_ank
        + push_weight * R_ank
      )
      + right_stance.float()
      * (
        stance_leg_weight * R_hk
        + push_weight * L_hk
        + stance_foot_weight * R_ank
        + push_weight * L_ank
      )
      + no_xor.float() * default_weight * (L_hk + R_hk + L_ank + R_ank)
    )
    return total
