# Method: task, observations, rewards and terminations

This document describes the `Mjlab-Skate-Flat-Booster-K1` task exactly as used
for the Stage 1 results (selected policy and the three-seed replication). Every
number below can be checked against the source in
[`mjlab_overlay/src/mjlab/tasks/skate/`](../mjlab_overlay/src/mjlab/tasks/skate/)
and against the saved run configs in `logs/rsl_rl/k1_skate/<run>/params/env.yaml`.

Main entry points:

| File | Contents |
|---|---|
| `tasks/skate/skate_env_cfg.py` | Robot-agnostic task: observations, command, resets, domain randomisation, rewards, metrics, terminations, curriculum |
| `tasks/skate/config/k1/env_cfgs.py` | K1-specific overrides: entities, contact sensors, locked arms/head, foot body names, play config |
| `tasks/skate/config/k1/rl_cfg.py` | PPO hyper-parameters |
| `tasks/skate/mdp/rewards.py` | All reward **and metric** functions (also contains many legacy terms from earlier iterations that are no longer enabled) |
| `tasks/skate/mdp/terminations.py` | Skate-specific terminations |
| `tasks/skate/mdp/events.py` | `reset_skate_scene` (push-stance spawn) |
| `tasks/skate/mdp/observations.py` | Board observations |
| `asset_zoo/objects/transport_roller/` | Board MJCF |
| `asset_zoo/robots/booster_k1/` | K1 MJCF, meshes, actuator constants |

## 1. Scene

* **Robot:** Booster K1, 22 DoF (2 head, 8 arm, 12 leg), position-controlled
  with PD actuators whose parameters come from Booster's `booster_train`
  (`k1_constants.py`). Initial trunk height 0.69 m (overridden by the reset
  event, see below).
* **Board:** a "transport roller": a 590 x 390 x 18 mm birch-plywood deck on
  four free-swivel 75 mm TPE casters, 4.22 kg total, deck top at z = 0.12 m.
  The casters swivel freely, so the board rolls in any horizontal direction.
  There is no lean-to-steer coupling as on a real skateboard, and the policy
  has to keep the board aligned itself.
* **World:** flat plane, environment spacing 4 m. MuJoCo-Warp physics at
  200 Hz (`timestep` 0.005 s), policy at 50 Hz (`decimation` 4).
* **Episode length:** 20 s (1000 policy steps).
* **Parallel environments:** 6144 (`SKATE_NUM_ENVS`; the code default is 4096).
  A short throughput benchmark (`./train.sh bench-envs`) gave about 26k, 30k and
  34k env-steps/s for 4096, 6144 and 8129 envs on an RTX 5070 Ti. 6144 was the
  best trade-off between throughput and iteration time.

## 2. Initial state: the push stance

`reset_skate_scene` (`mdp/events.py`) places **every** environment
(`push_stance_ratio = 1.0`) in a skating push stance:

* trunk at z = 0.55 m, so the on-board foot sits exactly on the deck surface
  without clipping;
* on-board leg: hip pitch -1.20 rad, knee +1.20 rad, flat foot;
* off-board leg: nearly straight (knee 0.02 rad), slight hip roll, foot on the
  ground beside the deck (lateral offset about 0.14 m);
* left/right stance is mirrored at random;
* small jitter: board yaw +/-0.03 rad, robot yaw +/-0.05 rad, robot xy +/-0.015 m;
* the board starts at rest. Giving it initial velocity was found to be
  exploited (the policy rode the free momentum instead of pushing).

`tools/pose_editor.py` is the interactive MuJoCo tool that was used to sculpt
this pose.

## 3. Command

A `UniformVelocityCommand` expressed in the **board** frame
(`entity_name = "transport_roller"`): forward speed sampled from
U(0.2, 0.6) m/s, zero lateral and yaw command. There are no standing
environments. The velocity curriculum has a single stage, so the range is fixed
for the whole run.

> Earlier runs had a bug where the body-frame command was compared against
> world-frame board velocity. `_cmd_world_xy()` now rotates the command with
> the command entity's (board's) orientation. A unit test covers this
> (`tests/test_skate_task.py::test_cmd_world_xy_uses_command_entity_frame`).

## 4. Observations (asymmetric actor-critic)

**Actor** = the inherited mjlab velocity-task terms (base linear/angular
velocity, projected gravity, joint positions, joint velocities, last action,
velocity command) plus board terms:

| Term | Content | Noise | Delay |
|---|---|---|---|
| `roller_pos_rel` | board position relative to the robot, robot frame (3) | +/-0.02 | 1-3 steps |
| `roller_vel` | board planar velocity + yaw rate, world frame (3) | +/-0.1 | 1-3 steps |
| `roller_ang_vel` | board angular velocity, world frame (3) | +/-0.1 | 1-3 steps |
| `roller_projected_gravity` | board tilt (3) | +/-0.03 | 1-2 steps |
| `feet_on_board` | binary board contact per foot (2) | none | none |

Base linear and angular velocity get a 1-2 step delay on the actor. Terrain
scans and foot-height observations from the velocity task are removed.

**Critic** gets the same terms without noise or delay.

A phase-clock observation (`skate_phase_sincos`) exists in the code but is
**disabled**. With a phase clock and reference pose, an earlier variant
learned the pose without turning it into propulsion.

## 5. Actions

Joint position targets with `K1_ACTION_SCALE` for the legs and waist. The
action scale of the **arm and head joints is 0**, matching the walker
pre-train (whose arm/head outputs were never trained), so they hold the home
pose. The actor still outputs 22 values, so walker weights transfer without
reshaping.

## 6. Domain randomisation (at start-up)

PD gains x[0.85, 1.15], joint damping x[0.8, 1.2], joint friction x[0.8, 1.2],
board geom friction x[0.7, 1.3] (shared per env), board mass x[0.85, 1.15],
plus the inherited base centre-of-mass randomisation on the trunk. Random
pushes on the robot are disabled.

## 7. Rewards (Stage 1 weights)

| Term | Weight | Env var | Definition |
|---|---:|---|---|
| `upright` | +12 | | exp(-‖projected gravity_xy‖² / std²) on the trunk |
| `trunk_height` | +15 | | one-sided Gaussian around 0.55 m (std 0.10 below, 0.20 above) |
| `board_distance_gated` | +40 | `SKATE_BOARD_DISTANCE_WEIGHT` | board velocity along the command direction, clamped >= 0, zero if trunk < 0.50 m. Integrates to the board distance travelled while upright |
| `grounded_body_progress` | +15 | `SKATE_GROUNDED_BODY_PROGRESS_WEIGHT` | trunk velocity along the command, clamped >= 0, only while in a **position-based XOR stance** (one foot inside the deck footprint above the deck, the other outside it and below 0.08 m) |
| `xor_stance_bonus` | +5 | `SKATE_XOR_STANCE_BONUS_WEIGHT` | 1 while in that XOR stance |
| `any_foot_near_ground` | +4 | `SKATE_ANY_FOOT_GROUND_WEIGHT` | exp(-z² / 0.20²) for the lowest **off-board** foot |
| `standing_still_on_board` | -10 | | both feet on board and board speed < 0.05 m/s |
| `board_wrong_way` | -4 | | board velocity component opposite to the command |
| `action_rate_l2` | -0.01 | `SKATE_ACTION_RATE_WEIGHT` | inherited regulariser |
| `self_collisions` | -0.1 | | trunk self-contact |
| `pose` | 0 | | inherited, silenced |
| `onboard_foot_yaw_alignment` | 0 | `SKATE_BOARD_FOOT_ALIGNMENT_WEIGHT` | Stage 2 only |
| `offboard_foot_yaw_alignment` | 0 | `SKATE_OFFBOARD_FOOT_YAW_WEIGHT` | Stage 2 only |
| `offboard_foot_recovery_height` | 0 | `SKATE_OFFBOARD_FOOT_RECOVERY_WEIGHT` | Stage 2 only (planned 2g) |
| `offboard_foot_flatness` | 0 | `SKATE_OFFBOARD_FOOT_FLAT_WEIGHT` | Stage 2 only |

Velocity-tracking rewards (Gaussian speed trackers) were deliberately
**removed**. They made standing still a flat local optimum and paid for
drifting at the right speed without pushing. The distance-style reward pays
in proportion to the outcome. Many of the other functions in `rewards.py`
(`directional_push_reward`, `push_stance_reward`, `TrackBoardVelocityPushGated`,
and others) belong to those earlier attempts and are kept for reference only.

### Why the gait is conservative

`any_foot_near_ground` directly rewards keeping the off-board foot low.
Relative to ground level, its weighted reward rate drops by about 0.24, 0.88
and 1.72 at foot heights of 0.05, 0.10 and 0.15 m. A proper lift-and-recover
swing is therefore slightly penalised, which matches the observed
low-clearance shuffle. This was **not** confirmed by an ablation. It is the
first thing to test (see [future work](hardware_deployment_and_future_work.md)).

## 8. Terminations: the core of the method

The rewards say what is good. The terminations remove the exploits that kept
appearing in earlier iterations (see the pictures in [`media/`](../media/)).

| Term | Threshold | Exploit / failure it removes |
|---|---|---|
| `time_out` | 20 s | (episode cap) |
| `fell_over` | tilt > 50° | falls (tightened from the inherited 70°) |
| `trunk_too_low` | trunk z < 0.40 m | crouching, split-crawl |
| `nan_detection` | NaN | numerical blow-ups |
| `board_inverted` | board up-axis cos < -0.5 | kicking or flipping the board |
| `spinning_out` | ‖root ang vel‖ > 8 rad/s | "helicopter" spinning |
| `robot_far_from_board` | xy distance > 0.7 m | leaving the board |
| `board_out_of_bounds` | board > 1.4 m from env origin (`time_out=False`) | board run-off. A real failure, so it is not bootstrapped as a time-out |
| `board_foot_displaced` | on-board foot moves > 5 cm in the board frame (from step 2) | hopping, sliding the foot along the deck, clipping through the deck |
| `robot_board_yaw_misaligned` | yaw difference > 0.4 rad | twisting sideways, side launches |
| `both_feet_on_board` | both feet in board contact (from step 3) | standing on the deck and drifting (the strongest attractor) |

**Termination-shaped curriculum.** Their prevalence changes over training in a
consistent pattern, visible in all three seeds
([`results/stage1_multiseed/03_terminations_grid.png`](../results/stage1_multiseed/03_terminations_grid.png)):

1. **Early:** `board_foot_displaced` dominates. The policy first learns to
   keep the deck foot planted.
2. **Middle:** foot displacement falls while the XOR stance rate rises.
3. **Later:** board and trunk speed rise together, and `board_out_of_bounds`
   becomes the main limiter because the policy now actually moves the board.
4. **Mature:** exploit terminations stay near zero and time-outs appear.

## 9. Metrics

Debug quantities are logged as **metrics** (`Episode_Metrics/*`, true
per-step means in physical units) rather than as zero-weight rewards. Use
these, not `Episode_Reward/*`, to judge behaviour. The most useful ones are
`board_forward_speed_mps`, `grounded_body_progress_mps`,
`trunk_forward_velocity_mps`, `xor_stance_rate`,
`offboard_foot_near_ground_rate`, `offboard_foot_height_m`,
`offboard_foot_yaw_error_abs`, `onboard_foot_yaw_error_abs` and
`robot_board_yaw_diff_abs`.

> `Episode_Reward/*` is logged by mjlab as
> `mean(weighted_reward * dt) / max_episode_length_s`. It cannot be read as a
> per-step rate without undoing that scaling. Several early wrong conclusions
> (for example "the XOR reward is 0" or "push never fires") came from
> misreading it.

## 10. PPO (rsl_rl)

| Setting | Value |
|---|---|
| Actor / critic MLP | (512, 256, 128), ELU, observation normalisation |
| Action noise | Gaussian, `noise_std_type="log"`, initial std 1.0 (the `"scalar"` parameterisation crashed with a negative std) |
| Rollout | 24 steps/env, 6144 envs, about 147k samples per iteration |
| Epochs / mini-batches | 5 / 8 |
| Learning rate | 1e-3, adaptive (target KL 0.01) (`SKATE_LEARNING_RATE`) |
| gamma / lambda | 0.99 / 0.95 |
| Clip / entropy / value coef | 0.2 / 0.005 / 1.0 (clipped value loss) |
| Max grad norm | 1.0 |
| Save interval | 200 iterations |
| Iterations | 20,000 (config default 40,000; runs are capped with `MAX_ITERS`) |

## 11. Walker warm start

Skating is not learned from a random initialisation:

1. `Mjlab-Walk-Flat-Booster-K1` (`tasks/velocity/config/k1/`) trains an
   omnidirectional walker with arms/head locked (4096 envs, seed 42). The run
   used, `k1_walk/2026-04-14_19-13-49`, was stopped at iteration 5100.
2. `./train.sh warmstart` creates a fresh 1-iteration skate checkpoint as a
   shape template. `tools/warmstart_skate.py` then copies the walker **actor**
   into it, padding the first-layer weights and the observation normaliser
   with zeros for the 14 new board observation dimensions. The critic is not
   transferred because its observation layout differs. The result is
   `logs/rsl_rl/k1_skate/walk_warmstart/model_0.pt`.
3. `./train.sh start` detects that file and resumes from it into a new run
   directory.

For Stage 2 fine-tuning from a skate policy, `tools/warmstart_skate_stage2.py`
copies only the actor and its normaliser, keeps a fresh critic and optimiser,
resets the iteration counter, and lowers the exploration std (default 0.8;
0.15 was used for the first Stage 2 branch).
