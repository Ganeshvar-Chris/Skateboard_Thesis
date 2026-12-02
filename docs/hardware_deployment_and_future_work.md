# Future work and the path to hardware

## Open research questions (ordered by expected value)

1. **Get a real push-and-recover stroke.** The current policies shuffle with
   the off-board foot near the ground (near-ground rate about 0.92). The
   leading hypothesis is that `any_foot_near_ground` (+4) pays the policy to
   keep the foot low (see [method](method.md#why-the-gait-is-conservative)).
   Test it with a controlled ablation, starting from the Stage 1 setup:
   * reduce or anneal `SKATE_ANY_FOOT_GROUND_WEIGHT` (for example 4 to 0 over
     training) in a **fresh** Stage 1 run from the walker warm start;
   * add a small recovery incentive (`SKATE_OFFBOARD_FOOT_RECOVERY_WEIGHT`,
     already implemented as `offboard_foot_recovery_height`);
   * the planned Stage 2g fine-tune
     ([experiment history](experiment_history.md#4-stage-2-trying-to-get-a-fuller-stroke-all-failed-configs-in-repo))
     is the cheapest first test.
2. **Ablate the terminations.** Development experience suggests that
   `board_foot_displaced` and `robot_board_yaw_misaligned` are the most
   important ones, but no termination was removed individually under a
   controlled setup. Each ablation costs about 29 GPU-hours per seed at 20k
   iterations.
3. **More seeds.** Three seeds show feasibility but give wide confidence
   intervals (board speed 0.270 +/- 0.087 m/s). Five or more would support
   statistical claims.
4. **A light style prior.** If task rewards alone cannot produce a natural
   stroke, a small AMP-style discriminator on top of the existing rewards and
   terminations is the natural hybrid. Human-demonstration systems such as
   HUSKY (Han et al., 2026) get much more human-like motion this way.
5. **Learn to mount the board.** Every episode currently starts in the push
   stance.
6. **Steering and turning.** Lateral and yaw commands are fixed to 0. The
   board has free-swivel casters, so steering is purely a matter of body and
   board yaw control. The command ranges in `skate_env_cfg.py` were already
   wider before being narrowed for Stage 1.
7. **Rollout stalling.** In long play-mode rollouts the selected policy often
   stops making progress after a few seconds (see
   `results/stage1_trajectory_360s/`). Training episodes are 20 s, so behaviour
   far beyond that is out of distribution. Longer episodes, or evaluating the
   seed policies the same way, would show whether this is a general property.

## Hardware deployment (not done)

Testing on a physical Booster K1 was planned but not completed. Deployment is
**not** plug-and-play. Starting the robot in the skate pose is the easy part;
the hard part is the observations.

### What the policy needs that the robot does not have

The actor observes the board directly (see
[method, section 4](method.md#4-observations-asymmetric-actor-critic)):

* board position relative to the robot (robot frame)
* board planar velocity and yaw rate
* board angular velocity
* board projected gravity (tilt)
* per-foot board-contact flags

plus the usual proprioception, velocity command and previous action.
[`booster_deploy`](https://github.com/BoosterRobotics/booster_deploy) tasks
only observe robot state and a velocity command.

### Suggested path

1. **Screen checkpoints in simulation** with `tools/skate_sim2sim.sh` (same
   task, board and observation pipeline as training).
2. **Board state estimation.** Options: a fiducial marker (for example an
   AprilTag) on the deck tracked by an onboard or external RGB/RGB-D camera,
   motion capture, or a board-mounted IMU combined with a pose estimator.
   Velocities come from filtering and differentiating the pose, tilt from the
   orientation, and board contact from foot force sensing plus foot and board
   geometry. The actor was trained with observation noise and a 1-3 step
   delay, but it has never seen a real estimator.
3. **Build a deploy task** in `booster_deploy` that rebuilds the exact actor
   observation vector in the same order and scaling as
   `params/env.yaml` (`observations.actor`). The ONNX file in each run
   directory is the exported actor.
4. **Deployment sim2sim:** run
   `booster_deploy/scripts/deploy.py --task <skate-task> --mujoco` with that
   observation builder before touching hardware.
5. **System identification and domain randomisation** for deck compliance,
   caster friction, board mass and sensing latency. The current
   randomisation covers PD gains, joint damping and friction, board friction
   and board mass only.
6. **Hardware**, only with a support harness, a low command range, an E-stop
   and conservative action limits. Falls, unexpected contact forces and a
   rolling board can damage actuators, links and sensors.

### Useful upstream repositories

* [`BoosterRobotics/booster_assets`](https://github.com/BoosterRobotics/booster_assets): K1 URDF/MJCF and meshes (source of the asset in this repo)
* [`BoosterRobotics/booster_train`](https://github.com/BoosterRobotics/booster_train): Booster's training code (source of the K1 actuator parameters)
* [`BoosterRobotics/booster_deploy`](https://github.com/BoosterRobotics/booster_deploy): deployment framework
* Booster K1 instruction manual (from Booster)
