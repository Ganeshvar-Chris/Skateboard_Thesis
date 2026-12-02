"""Booster K1 skateboarding environment configuration."""

from dataclasses import replace

from mjlab.asset_zoo.objects.transport_roller.roller_constants import get_roller_cfg
from mjlab.asset_zoo.robots import K1_ACTION_SCALE, get_k1_robot_cfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.skate import mdp
from mjlab.tasks.skate.skate_env_cfg import make_skate_env_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg


def booster_k1_skate_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the Booster K1 skateboarding config."""
  cfg = make_skate_env_cfg()

  robot_cfg = get_k1_robot_cfg()
  robot_cfg.init_state = replace(robot_cfg.init_state, pos=(0.0, 0.0, 0.69))

  roller_cfg = get_roller_cfg()
  roller_cfg.init_state = replace(roller_cfg.init_state, pos=(0.0, 0.0, 0.111))

  cfg.scene.entities = {
    "robot": robot_cfg,
    "transport_roller": roller_cfg,
  }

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
  feet_on_board_cfg = ContactSensorCfg(
    name="feet_on_board",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_foot_link|right_foot_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="geom", pattern="board", entity="transport_roller"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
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
    feet_on_board_cfg,
    self_collision_cfg,
  )

  # Lock arms/head to home pose — matches walker pretrain (which was
  # trained with these actuators at scale=0). The warmstart actor's
  # output weights for arm/head joints are essentially random-init noise,
  # so enabling them in skate causes spurious arm motion. Keeping scale=0
  # here means policy outputs for those joints are ignored.
  skate_scale: dict[str, float] = dict(K1_ACTION_SCALE)
  for pat in (
    "A.*_Shoulder_Pitch",
    ".*_Shoulder_Roll",
    ".*_Elbow_Pitch",
    ".*_Elbow_Yaw",
    "AAHead_yaw",
    "Head_pitch",
  ):
    skate_scale[pat] = 0.0

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = skate_scale

  cfg.viewer.body_name = "Trunk"
  cfg.viewer.distance = 2.5
  cfg.viewer.elevation = -8.0

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 0.18

  cfg.events.pop("foot_friction", None)
  cfg.events["base_com"].params["asset_cfg"].body_names = ("Trunk",)

  cfg.rewards["pose"].params["std_standing"] = {".*": 0.06}
  cfg.rewards["pose"].params["std_walking"] = {
    r".*Hip_Pitch": 0.35,
    r".*Hip_Roll": 0.18,
    r".*Hip_Yaw": 0.18,
    r".*Knee_Pitch": 0.4,
    r".*Ankle_Pitch": 0.28,
    r".*Ankle_Roll": 0.12,
    r".*Shoulder_Pitch": 0.2,
    r".*Shoulder_Roll": 0.2,
    r".*Elbow_Pitch": 0.2,
    r".*Elbow_Yaw": 0.2,
    r".*Head.*": 0.12,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*Hip_Pitch": 0.55,
    r".*Hip_Roll": 0.24,
    r".*Hip_Yaw": 0.24,
    r".*Knee_Pitch": 0.65,
    r".*Ankle_Pitch": 0.38,
    r".*Ankle_Roll": 0.16,
    r".*Shoulder_Pitch": 0.45,
    r".*Shoulder_Roll": 0.25,
    r".*Elbow_Pitch": 0.3,
    r".*Elbow_Yaw": 0.3,
    r".*Head.*": 0.15,
  }
  cfg.rewards["upright"].params["asset_cfg"].body_names = ("Trunk",)
  # Foot body_names only needed by push/alignment rewards. Skipped when
  # those rewards are disabled upstream (simplified "upright + cruise"
  # reward stack — see skate_env_cfg.py).
  for reward_name in (
    "directional_push",
    "board_foot_aligned",
    "foot_angular_velocity",
    "grounded_body_progress",
    "xor_stance_bonus",
    "any_foot_near_ground",
    "onboard_foot_yaw_alignment",
    "offboard_foot_yaw_alignment",
    "offboard_foot_recovery_height",
    "offboard_foot_flatness",
  ):
    if reward_name in cfg.rewards:
      cfg.rewards[reward_name].params["asset_cfg"].body_names = (
        "left_foot_link",
        "right_foot_link",
      )
  for metric_name in (
    "onboard_foot_yaw_error_abs",
    "offboard_foot_height_m",
    "offboard_foot_recovery_rate",
    "offboard_foot_swing_clearance_m",
    "offboard_foot_trailing_distance_m",
    "offboard_foot_lateral_offset_m",
    "offboard_foot_flatness_error",
    "offboard_foot_yaw_error_abs",
    "offboard_ground_knee_velocity_abs",
  ):
    if metric_name in cfg.metrics:
      cfg.metrics[metric_name].params["asset_cfg"].body_names = (
        "left_foot_link",
        "right_foot_link",
      )
      if metric_name == "offboard_ground_knee_velocity_abs":
        cfg.metrics[metric_name].params["asset_cfg"].joint_names = (
          "Left_Knee_Pitch",
          "Right_Knee_Pitch",
        )
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.1,
    params={"sensor_name": self_collision_cfg.name},
  )

  cfg.terminations["board_foot_displaced"].params["asset_cfg"].body_names = (
    "left_foot_link",
    "right_foot_link",
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.curriculum = {}

    # Match the training distribution (single-stage curriculum in
    # skate_env_cfg.py) so visual eval reflects what the policy actually
    # trained on. Wider ranges can be tested as a separate follow-up.
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (0.2, 0.6)
    twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
    twist_cmd.ranges.ang_vel_z = (0.0, 0.0)

    reset_cfg = cfg.events["reset_skate_scene"]
    reset_cfg.params["board_yaw_range"] = (-0.03, 0.03)
    reset_cfg.params["robot_xy_offset_range"] = {
      "x": (-0.015, 0.015),
      "y": (-0.015, 0.015),
    }
    reset_cfg.params["robot_yaw_delta_range"] = (-0.05, 0.05)
    reset_cfg.params["push_stance_ratio"] = 1.0
    reset_cfg.params["board_init_vel_range"] = {
      "x": (0.0, 0.0),
      "y": (0.0, 0.0),
    }

  return cfg
