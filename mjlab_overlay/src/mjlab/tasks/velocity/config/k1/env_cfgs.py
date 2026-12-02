"""Booster K1 velocity environment configurations."""

import math
from dataclasses import replace

from mjlab.asset_zoo.objects.transport_roller.roller_constants import get_roller_cfg
from mjlab.asset_zoo.robots import (
  K1_ACTION_SCALE,
  get_k1_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.skate.mdp.rewards import forward_progress as _forward_progress
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
)
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg


def booster_k1_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Booster K1 flat terrain velocity configuration."""
  cfg = make_velocity_env_cfg()

  cfg.scene.entities = {
    "robot": get_k1_robot_cfg(),
    "transport_roller": get_roller_cfg(),
  }

  # Remove terrain_scan and foot_height_scan sensors (flat terrain, no need).
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ())
    if s.name not in ("terrain_scan", "foot_height_scan")
  )
  # Remove observations that depend on removed sensors.
  for obs_key in ["height_scan"]:
    cfg.observations["actor"].terms.pop(obs_key, None)
  for obs_key in ["height_scan", "foot_height", "foot_air_time", "foot_contact", "foot_contact_forces"]:
    cfg.observations["critic"].terms.pop(obs_key, None)

  # K1 foot body names for contact detection.
  # The MJCF uses "left_foot_link" and "right_foot_link" as the end bodies.
  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_foot_link|right_foot_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
  )

  # Flat terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Actions: use K1 action scale from actuator specs.
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = K1_ACTION_SCALE

  # Viewer: follow the trunk body.
  cfg.viewer.body_name = "Trunk"

  # Command visualization offset (K1 is ~0.57m tall in home pose).
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 0.8

  # Domain randomization.
  # Disable foot friction DR since K1 MJCF doesn't have named foot collision geoms.
  cfg.events.pop("foot_friction", None)
  cfg.events["base_com"].params["asset_cfg"].body_names = ("Trunk",)

  # Posture reward std values (adapted for K1's 22-DOF configuration).
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    # Lower body.
    r".*Hip_Pitch": 0.3,
    r".*Hip_Roll": 0.15,
    r".*Hip_Yaw": 0.15,
    r".*Knee_Pitch": 0.35,
    r".*Ankle_Pitch": 0.25,
    r".*Ankle_Roll": 0.1,
    # Arms.
    r".*Shoulder_Pitch": 0.15,
    r".*Shoulder_Roll": 0.15,
    r".*Elbow_Pitch": 0.15,
    r".*Elbow_Yaw": 0.15,
    # Head.
    r".*Head.*": 0.1,
  }
  cfg.rewards["pose"].params["std_running"] = {
    # Lower body.
    r".*Hip_Pitch": 0.5,
    r".*Hip_Roll": 0.2,
    r".*Hip_Yaw": 0.2,
    r".*Knee_Pitch": 0.6,
    r".*Ankle_Pitch": 0.35,
    r".*Ankle_Roll": 0.15,
    # Arms.
    r".*Shoulder_Pitch": 0.5,
    r".*Shoulder_Roll": 0.2,
    r".*Elbow_Pitch": 0.35,
    r".*Elbow_Yaw": 0.3,
    # Head.
    r".*Head.*": 0.15,
  }

  cfg.rewards["upright"].params["asset_cfg"].body_names = ("Trunk",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("Trunk",)

  # Remove rewards that depend on foot_height_scan or site_names.
  cfg.rewards.pop("foot_clearance", None)
  cfg.rewards.pop("foot_swing_height", None)
  cfg.rewards.pop("foot_slip", None)
  cfg.rewards.pop("soft_landing", None)

  cfg.rewards["body_ang_vel"].weight = -0.05
  cfg.rewards["angular_momentum"].weight = -0.02
  cfg.rewards["air_time"].weight = 0.0

  # Remove terrain-specific items.
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.curriculum.pop("terrain_levels", None)

  # Apply play mode overrides.
  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}

    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-1.0, 1.5)
    twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

  return cfg


def booster_k1_walk_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Booster K1 flat walking config (legs-only, arms/head locked).

  This is a pretraining task for the skating policy. The action output is
  still 22-DOF (all actuators) so that learned weights can be warm-started
  into the skate policy without reshaping, but scale=0 on arm/head joints
  pins them to the home pose, keeping the effective policy leg-only.
  """
  cfg = booster_k1_flat_env_cfg(play=play)

  # Remove the transport_roller — walking pretrain is on plain flat ground.
  cfg.scene.entities = {"robot": get_k1_robot_cfg()}

  # Parallel envs — matches skate task so SPS is comparable and GPU saturates.
  # env_spacing/extent are generous so the robot has room to translate while
  # executing heading commands before episode timeout.
  cfg.scene.num_envs = 4096
  cfg.scene.env_spacing = 4.0
  cfg.scene.extent = 4.0

  # Zero-scale the arm and head actuators so they hold home pose regardless
  # of network output. Legs keep their normal K1_ACTION_SCALE values.
  walk_scale: dict[str, float] = dict(K1_ACTION_SCALE)
  arm_head_patterns = (
    "A.*_Shoulder_Pitch",
    ".*_Shoulder_Roll",
    ".*_Elbow_Pitch",
    ".*_Elbow_Yaw",
    "AAHead_yaw",
    "Head_pitch",
  )
  for pat in arm_head_patterns:
    walk_scale[pat] = 0.0

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = walk_scale

  # Bump arm/head posture weights slightly since they're fully constrained —
  # this gives a small positive reward for staying at home rather than
  # nothing, and regularizes the network's arm/head outputs toward zero.
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}

  # Rebalance: default velocity config rewards posture/upright too heavily,
  # causing the robot to stand still (v-error ~1.7 m/s while command is ±1).
  # Raise tracking weights, widen tolerance, and reduce standing-pose payoff.
  cfg.rewards["track_linear_velocity"].weight = 5.0
  cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.5)
  cfg.rewards["track_angular_velocity"].weight = 2.0
  cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.5)
  cfg.rewards["pose"].weight = 0.3
  cfg.rewards["upright"].weight = 0.8
  cfg.rewards["air_time"].weight = 1.0  # Encourage stepping under command
  cfg.rewards["air_time"].params["command_threshold"] = 0.1

  # Linear shaping: dense "move in the commanded direction" signal so the
  # policy gets a non-zero gradient even when the Gaussian tracker is flat
  # (early training when velocity error >> std). Clipped at cmd speed so
  # it doesn't incentivize running off.
  cfg.rewards["forward_progress"] = RewardTermCfg(
    func=_forward_progress,
    weight=2.0,
    params={"command_name": "twist", "command_threshold": 0.1},
  )

  # Revert command ranges — full omnidirectional walking with heading.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = True
  twist_cmd.viz.z_offset = 0.8
  # Adjust initial robot spawn height (stood alone, not on the board).
  robot_cfg = cfg.scene.entities["robot"]
  robot_cfg.init_state = replace(robot_cfg.init_state, pos=(0.0, 0.0, 0.57))

  return cfg
