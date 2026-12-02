"""Base environment config for skateboarding tasks."""

import math
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.skate import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise


def _env_float(name: str, default: float) -> float:
  value = os.getenv(name)
  return default if value is None else float(value)


def _env_int(name: str, default: int) -> int:
  value = os.getenv(name)
  return default if value is None else int(value)


def make_skate_env_cfg() -> ManagerBasedRlEnvCfg:
  """Create a base skateboarding task config on flat ground."""
  cfg = make_velocity_env_cfg()

  # Skateboarding is a flat-ground task. Remove terrain scanning and keep
  # environments further apart because the board can move substantially.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.num_envs = _env_int("SKATE_NUM_ENVS", 4096)
  cfg.scene.env_spacing = 4.0
  cfg.scene.extent = 4.0

  cfg.scene.sensors = tuple(
    s
    for s in (cfg.scene.sensors or ())
    if s.name not in ("terrain_scan", "foot_height_scan")
  )

  # ── Observations ──────────────────────────────────────────────────────────
  # Remove terrain-specific observations from both actor and critic
  cfg.observations["actor"].terms.pop("height_scan", None)
  for obs_key in ("height_scan", "foot_height"):
    cfg.observations["critic"].terms.pop(obs_key, None)

  # Roller observations for actor — with noise for sim-to-real robustness
  actor_skate_terms = {
    "roller_pos_rel": ObservationTermCfg(
      func=mdp.roller_pos_rel,
      noise=Unoise(n_min=-0.02, n_max=0.02),
      delay_min_lag=1,
      delay_max_lag=3,
    ),
    "roller_vel": ObservationTermCfg(
      func=mdp.roller_vel,
      noise=Unoise(n_min=-0.1, n_max=0.1),
      delay_min_lag=1,
      delay_max_lag=3,
    ),
    "roller_ang_vel": ObservationTermCfg(
      func=mdp.roller_ang_vel,
      noise=Unoise(n_min=-0.1, n_max=0.1),
      delay_min_lag=1,
      delay_max_lag=3,
    ),
    "roller_projected_gravity": ObservationTermCfg(
      func=mdp.roller_projected_gravity,
      noise=Unoise(n_min=-0.03, n_max=0.03),
      delay_min_lag=1,
      delay_max_lag=2,
    ),
    "feet_on_board": ObservationTermCfg(
      func=mdp.feet_on_board,
      params={"sensor_name": "feet_on_board"},
    ),
    # Phase sincos observation disabled with skate_push_reference. Option B
    # showed reference-pose reward climbing (2.97) while actual push rewards
    # stayed flat (<1) — the policy learned the pose without converting to
    # push. Without the hardcoded cycle, policy must discover its own push.
    # "skate_phase": ObservationTermCfg(
    #   func=mdp.skate_phase_sincos,
    #   params={"cycle_time": 1.2},
    # ),
  }
  cfg.observations["actor"].terms.update(actor_skate_terms)

  # Critic gets clean roller observations (asymmetric actor-critic)
  critic_skate_terms = {
    "roller_pos_rel": ObservationTermCfg(func=mdp.roller_pos_rel),
    "roller_vel": ObservationTermCfg(func=mdp.roller_vel),
    "roller_ang_vel": ObservationTermCfg(func=mdp.roller_ang_vel),
    "roller_projected_gravity": ObservationTermCfg(
      func=mdp.roller_projected_gravity,
    ),
    "feet_on_board": ObservationTermCfg(
      func=mdp.feet_on_board,
      params={"sensor_name": "feet_on_board"},
    ),
    # "skate_phase": ObservationTermCfg(
    #   func=mdp.skate_phase_sincos,
    #   params={"cycle_time": 1.2},
    # ),
  }
  cfg.observations["critic"].terms.update(critic_skate_terms)

  # Add observation delay to proprioceptive sensors for sim-to-real
  for obs_name in ("base_lin_vel", "base_ang_vel"):
    if obs_name in cfg.observations["actor"].terms:
      cfg.observations["actor"].terms[obs_name].delay_min_lag = 1
      cfg.observations["actor"].terms[obs_name].delay_max_lag = 2

  # ── Commands ──────────────────────────────────────────────────────────────
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.entity_name = "transport_roller"
  twist_cmd.heading_command = False
  twist_cmd.rel_heading_envs = 0.0
  twist_cmd.rel_world_envs = 1.0
  # No "standing" envs in skate — we do not want to teach the policy that
  # zero command is a valid mode. Skating IS motion.
  twist_cmd.rel_standing_envs = 0.0
  twist_cmd.rel_forward_envs = 0.6
  twist_cmd.init_velocity_prob = 0.0
  twist_cmd.viz.z_offset = 0.15
  twist_cmd.ranges.lin_vel_x = (-0.35, 0.8)
  twist_cmd.ranges.lin_vel_y = (-0.2, 0.2)
  twist_cmd.ranges.ang_vel_z = (-0.2, 0.2)
  twist_cmd.ranges.heading = None

  # ── Events (resets + domain randomization) ────────────────────────────────
  cfg.events.pop("push_robot", None)
  # Remove the generic joint reset — reset_skate_scene handles joint init
  # including the push-stance pose. Keeping reset_robot_joints would override
  # the sculpted pose by resetting all joints to URDF defaults afterward.
  cfg.events.pop("reset_robot_joints", None)
  cfg.events["reset_skate_scene"] = EventTermCfg(
    func=mdp.reset_skate_scene,
    mode="reset",
    params={
      "board_xy_range": {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
      },
      "board_yaw_range": (-0.03, 0.03),
      "robot_xy_offset_range": {
        "x": (-0.015, 0.015),
        "y": (-0.015, 0.015),
      },
      "robot_yaw_delta_range": (-0.05, 0.05),
      # All envs spawn in push stance — the both_feet_on_board
      # termination makes parallel-on-deck a terminal state, so a
      # centered spawn (both feet on the board) would terminate at
      # step 1. 1.0 keeps every env in the only valid stance.
      "push_stance_ratio": 1.0,
      "push_stance_y_offset": 0.14,
      # Board starts static — robot must generate motion by pushing.
      # (Previously this handed out free riding momentum, which the policy
      # exploited to collect board-velocity rewards without ever pushing.)
      "board_init_vel_range": {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
      },
    },
  )

  # Domain randomization for sim-to-real
  cfg.events["dr_pd_gains"] = EventTermCfg(
    mode="startup",
    func=dr.pd_gains,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "kp_range": (0.85, 1.15),
      "kd_range": (0.85, 1.15),
      "operation": "scale",
    },
  )
  cfg.events["dr_joint_damping"] = EventTermCfg(
    mode="startup",
    func=dr.joint_damping,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "ranges": (0.8, 1.2),
      "operation": "scale",
    },
  )
  cfg.events["dr_joint_friction"] = EventTermCfg(
    mode="startup",
    func=dr.joint_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "ranges": (0.8, 1.2),
      "operation": "scale",
    },
  )
  cfg.events["dr_roller_friction"] = EventTermCfg(
    mode="startup",
    func=dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("transport_roller", geom_names=(".*",)),
      "operation": "scale",
      "ranges": (0.7, 1.3),
      "shared_random": True,
    },
  )
  cfg.events["dr_roller_mass"] = EventTermCfg(
    mode="startup",
    func=dr.body_mass,
    params={
      "asset_cfg": SceneEntityCfg("transport_roller", body_names=("transport_roller",)),
      "ranges": (0.85, 1.15),
      "operation": "scale",
    },
  )

  # ── Rewards ───────────────────────────────────────────────────────────────
  cfg.rewards.pop("track_linear_velocity", None)
  cfg.rewards.pop("track_angular_velocity", None)
  for reward_name in (
    "foot_clearance",
    "foot_swing_height",
    "foot_slip",
    "soft_landing",
  ):
    cfg.rewards.pop(reward_name, None)

  # Drop the inherited rewards that are redundant with the skate-specific
  # set — saves churn on the reward manager and keeps the log readable.
  for reward_name in ("body_ang_vel", "angular_momentum"):
    cfg.rewards.pop(reward_name, None)

  # Inherited rewards — simplified for the "stay upright + move forward"
  # subproblem. Push mechanics (directional_push, sustained_push) and all
  # their dependent anti-exploit terms have been removed — they made the
  # policy converge on helicopter/idle-stand attractors without the upright
  # signal ever catching up. Strategy: learn upright-cruise first, then
  # layer push in a follow-up run.
  #
  # Upright weight 1.5 → 12. At iter 3001 of Run 4, upright paid 0.158/ep
  # (0.00032/step) — ~4000× below the per-step ceiling of 1.5 — meaning
  # the trunk was tilted on essentially every step. Boosting 8× makes
  # upright a genuine carrot (12/step when actually vertical).
  cfg.rewards["upright"].weight = 12.0
  cfg.rewards["action_rate_l2"].weight = _env_float("SKATE_ACTION_RATE_WEIGHT", -0.01)
  # Zero out dead inherited terms. `pose` paid 0.0014/ep in Run 4 and can't
  # be popped because the K1-specific cfg (config/k1/env_cfgs.py:102) sets
  # its std_* params afterward. Setting weight=0 silences it without
  # touching the downstream override. `air_time` can be popped cleanly.
  cfg.rewards["pose"].weight = 0.0
  cfg.rewards.pop("air_time", None)

  # ── Posture: reward push-stance trunk height (one-sided). ────────────────
  # Target 0.55 m matches the analytical push pose (off-board leg
  # straight on ground, on-board leg bent on the 12 cm deck). Run 8
  # converged on parallel-on-board (~0.62 m) instead of push stance
  # because the previous symmetric Gaussian at 0.62 m rewarded the
  # parallel pose more than the push pose. Switching to one-sided
  # (zero above target, no penalty) lets the policy adopt push stance
  # without leaving trunk_height reward on the table.
  cfg.rewards["trunk_height"] = RewardTermCfg(
    func=mdp.trunk_height_reward,
    weight=15.0,
    params={"target_height": 0.55, "std": 0.10, "std_above": 0.20},
  )
  # ── Primary objective: board distance travelled (trunk-upright gated) ──
  # Per-step reward = board velocity along command direction, clamped ≥0,
  # zeroed when trunk < 0.50m. Integrated = total forward distance travelled
  # while upright. Replaces the Gaussian speed tracker + L2 speed-error
  # penalty stack from prior runs.
  #
  # Why pure distance (not speed matching): the Gaussian tracker rewarded a
  # *target speed*, making "stand still" a locally flat optimum and "drift
  # at the right speed without pushing" a winning exploit. Distance pays
  # out exactly proportional to the outcome we care about, and the trunk
  # gate forecloses the posture-collapse crawl.
  #
  # Weight 40: at board velocity ~0.4 m/s this contributes 0.4 * 40 * dt
  # = 0.32/step (at 50 Hz dt=0.02), making distance the dominant positive
  # signal alongside upright (12) and trunk_height (15).
  cfg.rewards["board_distance_gated"] = RewardTermCfg(
    func=mdp.board_distance_gated,
    weight=_env_float("SKATE_BOARD_DISTANCE_WEIGHT", 40.0),
    params={
      "command_name": "twist",
      "command_threshold": 0.05,
      "trunk_min_height": 0.50,
    },
  )

  # ── Push mechanics: grounded body progress ──────────────────────────────
  # Run 7's directional_push_reward paid for the off-board foot moving
  # backward in world frame. That trains the policy to swing the foot,
  # not push the body — in real skating the foot is an ANCHOR that
  # stays roughly stationary while the body advances over it via
  # friction. Run 7's per-episode push reward stayed at 0.018 because
  # the policy learned the wrong primitive.
  #
  # grounded_body_progress instead pays for trunk forward velocity in
  # the commanded direction, gated by the same XOR cross-gate. Same
  # exploit guards (foot in air → XOR fails; parallel-on-board → both-
  # feet termination) but rewards the right quantity directly.
  # Keep this as the main push-specific shaping term; extra debug probes
  # now live in cfg.metrics instead of the reward objective.
  cfg.rewards["grounded_body_progress"] = RewardTermCfg(
    func=mdp.grounded_body_progress,
    weight=_env_float("SKATE_GROUNDED_BODY_PROGRESS_WEIGHT", 15.0),
    params={
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg("robot"),
    },
  )

  # XOR stance maintenance bonus — POSITION-based. A foot counts as
  # "on-board" only when it is inside the deck footprint and above the
  # board plane; the other foot must be outside that footprint and near
  # the ground.
  cfg.rewards["xor_stance_bonus"] = RewardTermCfg(
    func=mdp.xor_stance_pos_rate,
    weight=_env_float("SKATE_XOR_STANCE_BONUS_WEIGHT", 5.0),
    params={"asset_cfg": SceneEntityCfg("robot")},
  )

  # Reward keeping an OFF-board foot near the ground. The helper ignores
  # feet inside the board footprint, so the on-board foot cannot collect
  # this term just by riding low on the deck.
  cfg.rewards["any_foot_near_ground"] = RewardTermCfg(
    func=mdp.any_foot_near_ground,
    weight=_env_float("SKATE_ANY_FOOT_GROUND_WEIGHT", 4.0),
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.rewards["onboard_foot_yaw_alignment"] = RewardTermCfg(
    func=mdp.onboard_foot_yaw_alignment_penalty,
    weight=_env_float("SKATE_BOARD_FOOT_ALIGNMENT_WEIGHT", 0.0),
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.rewards["offboard_foot_yaw_alignment"] = RewardTermCfg(
    func=mdp.offboard_foot_yaw_alignment_penalty,
    weight=_env_float("SKATE_OFFBOARD_FOOT_YAW_WEIGHT", 0.0),
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.rewards["offboard_foot_recovery_height"] = RewardTermCfg(
    func=mdp.offboard_foot_recovery_height,
    weight=_env_float("SKATE_OFFBOARD_FOOT_RECOVERY_WEIGHT", 0.0),
    params={
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg("robot"),
    },
  )
  cfg.rewards["offboard_foot_flatness"] = RewardTermCfg(
    func=mdp.offboard_foot_flatness_error,
    weight=_env_float("SKATE_OFFBOARD_FOOT_FLAT_WEIGHT", 0.0),
    params={"asset_cfg": SceneEntityCfg("robot")},
  )

  # Keep debugging signals out of the reward objective. Metrics report true
  # per-step means in physical units and do not perturb learning.
  cfg.metrics["board_forward_speed_mps"] = MetricsTermCfg(
    func=mdp.board_forward_speed_mps,
    params={"command_name": "twist"},
  )
  cfg.metrics["grounded_body_progress_mps"] = MetricsTermCfg(
    func=mdp.grounded_body_progress,
    params={
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg("robot"),
    },
  )
  cfg.metrics["xor_stance_rate"] = MetricsTermCfg(
    func=mdp.xor_stance_pos_rate,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.metrics["offboard_foot_near_ground_rate"] = MetricsTermCfg(
    func=mdp.any_foot_near_ground,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.metrics["offboard_foot_height_m"] = MetricsTermCfg(
    func=mdp.offboard_foot_height_m,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.metrics["offboard_foot_recovery_rate"] = MetricsTermCfg(
    func=mdp.offboard_foot_recovery_rate,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.metrics["offboard_foot_swing_clearance_m"] = MetricsTermCfg(
    func=mdp.offboard_foot_swing_clearance_m,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.metrics["offboard_foot_trailing_distance_m"] = MetricsTermCfg(
    func=mdp.offboard_foot_trailing_distance_m,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.metrics["offboard_foot_lateral_offset_m"] = MetricsTermCfg(
    func=mdp.offboard_foot_lateral_offset_m,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.metrics["offboard_foot_flatness_error"] = MetricsTermCfg(
    func=mdp.offboard_foot_flatness_error,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.metrics["offboard_foot_yaw_error_abs"] = MetricsTermCfg(
    func=mdp.offboard_foot_yaw_error_abs,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.metrics["offboard_ground_knee_velocity_abs"] = MetricsTermCfg(
    func=mdp.offboard_ground_knee_velocity_abs,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.metrics["trunk_forward_velocity_mps"] = MetricsTermCfg(
    func=mdp.dbg_trunk_forward_velocity,
    params={"command_name": "twist"},
  )
  cfg.metrics["board_contact_rate"] = MetricsTermCfg(
    func=mdp.dbg_any_board_contact,
    params={"board_sensor_name": "feet_on_board"},
  )
  cfg.metrics["ground_contact_rate"] = MetricsTermCfg(
    func=mdp.dbg_any_ground_contact,
    params={"ground_sensor_name": "feet_ground_contact"},
  )
  cfg.metrics["robot_board_yaw_diff_abs"] = MetricsTermCfg(
    func=mdp.robot_board_yaw_diff_abs,
  )
  cfg.metrics["board_lateral_speed_mps"] = MetricsTermCfg(
    func=mdp.board_lateral_speed_mps,
    params={"command_name": "twist"},
  )
  cfg.metrics["board_yaw_rate_abs"] = MetricsTermCfg(
    func=mdp.board_yaw_rate_abs,
  )
  cfg.metrics["onboard_foot_yaw_error_abs"] = MetricsTermCfg(
    func=mdp.onboard_foot_yaw_error_abs,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )

  # ── Anti-exploit penalties (slim set) ────────────────────────────────────
  # Closes the "stand on deck with both feet, do nothing" escape route.
  # Fires only when BOTH feet on the board AND board speed < 0.05 m/s.
  # Weight -50 → -10 (2026-04-24): at -50 this was a hammer that punished
  # any transient stop-state (e.g. coast-to-stop before a new push). With
  # push rewards gone and board_distance_gated now the dominant positive
  # signal, a lighter anti-idle pressure suffices — zero board velocity
  # already pays zero distance reward.
  cfg.rewards["standing_still_on_board"] = RewardTermCfg(
    func=mdp.standing_still_on_board_penalty,
    weight=-10.0,
    params={"sensor_name": "feet_on_board", "speed_threshold": 0.05},
  )
  # Penalise the "push off the board to launch body forward" exploit —
  # both feet on board, robot pushes off, board goes backward.
  # Weight -6 → -4 (2026-04-24): scaled down with other penalties now
  # that push shaping is gone.
  cfg.rewards["board_wrong_way"] = RewardTermCfg(
    func=mdp.board_wrong_way_penalty,
    weight=-4.0,
    params={"command_name": "twist", "command_threshold": 0.05},
  )

  # ── Terminations ──────────────────────────────────────────────────────────
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.terminations["robot_far_from_board"] = TerminationTermCfg(
    func=mdp.robot_far_from_board,
    params={"max_distance": 0.7},
  )
  # time_out=False: treat board-off-roller as a terminal failure, not a
  # benign time-out. time_out=True bootstraps the terminal value in rsl_rl,
  # which removed the penalty signal for the drift-skid-off strategy the
  # prior run converged on. With time_out=False the value function learns
  # that this state has zero future return — the policy feels the cost.
  cfg.terminations["board_out_of_bounds"] = TerminationTermCfg(
    func=mdp.entity_out_of_bounds,
    time_out=False,
    params={
      "asset_cfg": SceneEntityCfg("transport_roller"),
      "max_distance": 1.4,
    },
  )
  # Tighten fell_over from the velocity base (70°) to 50°. Option B peaked
  # with fell_over already near zero, so the earlier trigger costs little
  # for a converged policy and strongly accelerates early learning: bad
  # trajectories get culled before they accumulate step-reward-garbage.
  cfg.terminations["fell_over"] = TerminationTermCfg(
    func=mdp.bad_orientation,
    params={"limit_angle": math.radians(50.0)},
  )
  # Trunk collapse: catch the "crumpled on the deck" state early. Target
  # trunk height is 0.62; at <0.40 the robot is essentially on its knees
  # or back. Far tighter than the 70° orientation check and catches
  # postures that keep the trunk near-upright but sunk.
  cfg.terminations["trunk_too_low"] = TerminationTermCfg(
    func=mdp.root_height_below_minimum,
    params={
      "minimum_height": 0.40,
      "asset_cfg": SceneEntityCfg("robot", body_names=("Trunk",)),
    },
  )
  # NaN detection: crash safety so a numerical blowup becomes a clean
  # termination instead of corrupting the whole batch.
  cfg.terminations["nan_detection"] = TerminationTermCfg(
    func=mdp.nan_detection,
  )
  # Board flipped on edge. Kills the "kick the board away" exploit
  # before the board OOB termination has to catch it.
  cfg.terminations["board_inverted"] = TerminationTermCfg(
    func=mdp.board_inverted,
    params={"max_tilt_cos": -0.5},
  )
  # Helicopter-style trunk spin. The foot_angular_velocity reward penalty
  # was necessary but not sufficient in the Option B run; a hard termination
  # deletes bad trajectories before they accumulate any reward.
  cfg.terminations["spinning_out"] = TerminationTermCfg(
    func=mdp.excessive_base_ang_vel,
    params={"max_ang_vel": 8.0},
  )
  # Board-foot drift termination. Run 5 found a clip-through exploit where
  # a foot pierced the deck and the policy hopped with the board stuck on
  # it. Recording each on-board foot's initial board-frame position and
  # terminating on > 5 cm displacement closes both the clip-through path
  # (z_b plunges) and the hop path (xy_b drift). Body names filled in by
  # the K1 config (foot link names are robot-specific).
  cfg.terminations["board_foot_displaced"] = TerminationTermCfg(
    func=mdp.board_foot_displaced,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "max_displacement": 0.05,
    },
  )
  # Robot/board yaw alignment — robot must keep facing the same direction
  # as the board. Large yaw mismatch precedes spinning/side-launch exploits.
  cfg.terminations["robot_board_yaw_misaligned"] = TerminationTermCfg(
    func=mdp.robot_board_yaw_misaligned,
    params={"max_yaw_diff": 0.4},
  )
  # Skating IS the push stance — both feet on the board collapses to a
  # "stand on the deck" attractor with no propulsion. Hard termination
  # rules that state out so the policy is forced to keep one foot off
  # the board for the off-board ground stroke. Pairs with
  # push_stance_ratio = 1.0 so no env spawns in the terminated state.
  cfg.terminations["both_feet_on_board"] = TerminationTermCfg(
    func=mdp.both_feet_on_board,
    params={"sensor_name": "feet_on_board"},
  )

  # ── Curriculum ────────────────────────────────────────────────────────────
  # The prior run advanced velocity stages on a timer and broke: the policy
  # hadn't mastered skate-pushing at stage 0, and stage 2 (lin_vel_x_max
  # 1.2 at iter ~14000) destroyed the fragile drift strategy without the
  # policy having push fundamentals to fall back on. Peak reward 82 at
  # iter 7150 → 36 by iter 18700. No recovery.
  #
  # Now: single forward-only velocity range for the whole run (0.2–0.6
  # m/s). We'll harden the task (backward/lateral/yaw) in a follow-up run
  # once the policy has actually learned to push. For the same reason we
  # collapse reset_difficulty to one stage with push_stance_ratio=0.7 —
  # 70% of episodes start in the XOR stance so the policy directly visits
  # and gets gradient through the "one foot on ground, one on board"
  # state, where directional_push and sustained_push can actually fire.
  cfg.curriculum = {
    "command_vel": CurriculumTermCfg(
      func=mdp.commands_vel,
      params={
        "command_name": "twist",
        "velocity_stages": [
          {
            "step": 0,
            "lin_vel_x": (0.2, 0.6),
            "lin_vel_y": (0.0, 0.0),
            "ang_vel_z": (0.0, 0.0),
          },
        ],
      },
    ),
    "reset_difficulty": CurriculumTermCfg(
      func=mdp.event_curriculum,
      params={
        "event_name": "reset_skate_scene",
        "stages": [
          {
            "step": 0,
            "params": {
              "board_yaw_range": (-0.03, 0.03),
              "robot_xy_offset_range": {
                "x": (-0.015, 0.015),
                "y": (-0.015, 0.015),
              },
              "robot_yaw_delta_range": (-0.05, 0.05),
              "push_stance_ratio": 1.0,
              "board_init_vel_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
              },
            },
          },
        ],
      },
    ),
  }

  return cfg
