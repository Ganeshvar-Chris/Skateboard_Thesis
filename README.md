# K1 Skate: Reference-Free Humanoid Skateboarding via Termination-Shaped RL

A Booster K1 humanoid learns to ride and propel a passive four-wheel board
in simulation (MuJoCo-Warp / [mjlab](https://github.com/mujocolab/mjlab)),
trained with PPO. It uses **no human demonstrations, motion references or
target joint trajectories**. The skill comes from task rewards combined with
a set of **exploit-blocking terminations**, whose changing prevalence during
training acts as an implicit curriculum: first plant the board foot, then
keep the push stance, then move the board.

This repository contains everything needed to continue the project: the task
code, the trained policies (selected policy, three seeds, walker and warm
start), the full training curves, the figures, and documentation of what was
tried and what failed.

> MSc Artificial Intelligence thesis project, Vrije Universiteit Amsterdam (2026).
> Accepted at IEEE-RAS Humanoids 2026 as *Reference-Free Humanoid Skateboarding
> via Termination-Shaped Reinforcement Learning*. See [Citation](#citation).

<p align="center">
  <img src="media/push_cycle_sideview.png" width="100%" alt="One push cycle of the learned policy: load, push, toe-off, lift, reposition, re-contact"><br>
  <em>Side view of one propulsive stepping cycle of a learned policy: load/contact, early push, toe-off, foot lift, repositioning, re-contact.</em>
</p>

<p align="center">
  <img src="media/trajectory_360s_overhead_oblique.png" width="100%" alt="Board trajectory with robot snapshots, overhead and oblique view"><br>
  <em>Selected policy: robot/board snapshots and board-centre trajectory (orange) from the start position (green).</em>
</p>

Video: [`media/k1_skate_rollout_1080p.mp4`](media/k1_skate_rollout_1080p.mp4)
(first 3.2 s of a rollout, slowed to 0.25x).

---

## Contents

- [Results at a glance](#results-at-a-glance)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Training](#training)
- [Monitoring and analysis](#monitoring-and-analysis)
- [Software environment (read this before upgrading anything)](#software-environment-read-this-before-upgrading-anything)
- [Included checkpoints](#included-checkpoints)
- [Method in one page](#method-in-one-page)
- [Known issues and gotchas](#known-issues-and-gotchas)
- [Where to go next](#where-to-go-next)
- [Citation](#citation)
- [Third-party components](#third-party-components)

Further documentation:

| Document | What it covers |
|---|---|
| [`docs/method.md`](docs/method.md) | Full task definition: scene, push-stance reset, observations, actions, domain randomisation, every reward and termination with weights/thresholds, PPO settings, walker warm start |
| [`docs/experiment_history.md`](docs/experiment_history.md) | Exploits found during development and how each was closed, the selected run, the three-seed replication (including the power-outage story), reproducibility caveats, all Stage 2 branches and lessons |
| [`docs/hardware_deployment_and_future_work.md`](docs/hardware_deployment_and_future_work.md) | Open research questions, and what is missing for a real K1 deployment |

---

## Results at a glance

Three independent seeds, each 20,000 PPO iterations from the same walker warm
start, 6144 parallel environments, on one RTX 5070 Ti (about 28.7 h per seed,
about 3.6 days in total). Final logged values:

| Run | Reward | Episode length (steps) | Board speed (m/s) | Push progress (m/s) | Trunk speed (m/s) | XOR stance rate | Board out-of-bounds per iteration |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seed 0 | 305.96 | 479.96 | 0.359 | 0.394 | 0.405 | 0.981 | 5.83 |
| Seed 1 | 352.45 | 582.92 | 0.185 | 0.210 | 0.216 | 0.982 | 2.63 |
| Seed 2 | 280.71 | 433.49 | 0.267 | 0.287 | 0.304 | 0.966 | 4.83 |
| **Mean +/- std** | 313.04 +/- 36.39 | 498.79 +/- 76.47 | **0.270 +/- 0.087** | 0.297 +/- 0.092 | **0.308 +/- 0.095** | **0.976 +/- 0.009** | 4.43 +/- 1.64 |

*XOR stance* = one foot on the deck and the other on the ground beside it.
The commanded board speed is sampled from 0.2-0.6 m/s. Source:
[`results/stage1_multiseed/final_summary_by_seed.csv`](results/stage1_multiseed/final_summary_by_seed.csv).

**Qualitatively**, the skating is recognisable but conservative. The robot keeps
a planted deck foot and propels the board by pushing on the ground, but the
off-board foot only lifts slightly (a small lift-and-replant shuffle rather
than a full swing). Occasionally the ground leg rotates inward or pushes with
the side of the foot and the gait stalls. Why this happens, and what to try
next, is in [Where to go next](#where-to-go-next).

<p align="center">
  <img src="results/stage1_multiseed/01_progress_mean_std.png" width="49%" alt="Reward and episode length, mean and std over three seeds">
  <img src="results/stage1_multiseed/02_skate_metrics_grid.png" width="49%" alt="Board speed, push progress, trunk speed and XOR stance rate over training">
</p>
<p align="center">
  <img src="results/stage1_multiseed/03_terminations_grid.png" width="80%" alt="Termination causes over training: board-foot displacement first, board out-of-bounds later">
  <br><em>The termination-shaped curriculum: <code>board_foot_displaced</code> dominates early, and <code>board_out_of_bounds</code> takes over once the policy actually moves the board.</em>
</p>

<p align="center">
  <img src="media/correct_front_view.png" height="230" alt="Learned push stance, front view">
  <img src="media/correct_back_view.png" height="230" alt="Learned push stance, back view">
  &nbsp;&nbsp;
  <img src="media/split_foot_propulsion.png" height="230" alt="Split exploit">
  <img src="media/back_and_forth_forwards_force.png" height="230" alt="Rocking exploit">
  <br><em>Left: the learned push stance. Right: two of the reward-farming exploits that the terminations were designed to remove.</em>
</p>

---

## Repository layout

```
.
├── Dockerfile                  # builds the "k1-mjlab" image (pinned mjlab base + overlay)
├── train.sh                    # start / resume / stop / status / play / summary / plot / warmstart / tensorboard
├── mjlab_overlay/              # all project code, laid out exactly like the mjlab repository
│   ├── src/mjlab/asset_zoo/robots/booster_k1/     # K1 MJCF, meshes, actuator constants
│   ├── src/mjlab/asset_zoo/robots/__init__.py     # registers K1 (only modified upstream file)
│   ├── src/mjlab/asset_zoo/objects/transport_roller/  # the board
│   ├── src/mjlab/tasks/skate/                     # THE SKATE TASK (env cfg, rewards, terminations, ...)
│   ├── src/mjlab/tasks/velocity/config/k1/        # K1 walker task (warm-start source)
│   └── tests/test_skate_task.py
├── scripts/setup_mjlab.sh      # local mjlab checkout at the pinned commit + overlay (for code browsing)
├── tools/                      # analysis, plotting, rendering, warm-start and launch utilities (own uv project)
├── logs/rsl_rl/                # curated checkpoints + exact run configs (same layout train.sh expects)
├── results/
│   ├── scalars/                # FULL TensorBoard scalar history of the 5 key runs (step,tag,value .csv.gz)
│   ├── stage1_multiseed/       # thesis figures + mean/std CSVs + per-seed summary + run/segment registry
│   ├── stage1_selected_policy/ # training plots of the selected 20k run
│   ├── stage1_trajectory_360s/ # 360 s rollout: cached states, trajectory CSV, figures, seed sweep
│   ├── stage2_branches/        # Stage 2 branch metrics, termination breakdown, branch tree
│   └── experiment_registry.csv # all important runs, their purpose and verdict
├── media/                      # pictures, exploit examples, video
└── docs/                       # method, experiment history, future work / hardware notes
```

The task lives inside mjlab's package (`mjlab.tasks.skate`) because mjlab
discovers tasks there. The repository therefore stores only the files added to
or changed in mjlab (the *overlay*). The Dockerfile copies them on top of a
pinned mjlab image.

---

## Quick start

### Prerequisites

* Linux, or Windows with WSL2 (the project was developed on WSL2 + Docker Desktop)
* NVIDIA GPU with recent drivers (developed on an RTX 5070 Ti, 16 GB)
* Docker with GPU support (NVIDIA Container Toolkit / Docker Desktop WSL2
  integration). `train.sh` calls `docker run --runtime=nvidia --gpus all`.
* `tmux` (training runs in a detached tmux session)
* [`uv`](https://docs.astral.sh/uv/) (only for the analysis tools in `tools/`)

### 1. Build the image

```bash
git clone https://github.com/Ganeshvar-Chris/Skateboard_Thesis.git
cd Skateboard_Thesis
docker build -t k1-mjlab .
```

The first build pulls the pinned mjlab base image (about 20 GB).

### 2. Sanity check

```bash
docker run --rm --gpus all --entrypoint bash k1-mjlab -c \
  "cd /app && uv run --no-sync python -m pytest -q tests/test_skate_task.py"
# expected: 5 passed
```

### 3. Watch a trained policy

```bash
# selected policy (the one in the figures/video)
tools/skate_sim2sim.sh 2026-04-26_17-22-19 20000

# the three seeds
tools/skate_sim2sim.sh 2026-05-09_18-29-29 19999   # seed 0
tools/skate_sim2sim.sh 2026-05-13_14-43-22 19999   # seed 1
tools/skate_sim2sim.sh 2026-05-14_18-47-48 19600   # seed 2
```

Then open <http://localhost:8081> (viser viewer, change it with `VISER_PORT=...`).
The play configuration uses the training command range (0.2-0.6 m/s forward)
and an unlimited episode length.

---

## Training

All training goes through `train.sh`, which runs the `k1-mjlab` container
inside a tmux session and writes to `logs/rsl_rl/<experiment>/<timestamp>/`.
Hyper-parameters are changed with **environment variables**, so no rebuild is
needed:

| Variable | Default | Meaning |
|---|---|---|
| `MAX_ITERS` | 40000 (config) | iteration cap. **All thesis runs used 20000** |
| `SKATE_NUM_ENVS` | 4096 (code) | parallel envs. **All thesis runs used 6144** |
| `SKATE_SEED` | 42 | PPO / env seed |
| `SKATE_BOARD_DISTANCE_WEIGHT` | 40 | main propulsion reward |
| `SKATE_GROUNDED_BODY_PROGRESS_WEIGHT` | 15 | trunk progress while in XOR stance |
| `SKATE_XOR_STANCE_BONUS_WEIGHT` | 5 | XOR stance bonus |
| `SKATE_ANY_FOOT_GROUND_WEIGHT` | 4 | off-board foot near the ground (suspected cause of the shuffle) |
| `SKATE_ACTION_RATE_WEIGHT` | -0.01 | action-rate penalty |
| `SKATE_BOARD_FOOT_ALIGNMENT_WEIGHT`, `SKATE_OFFBOARD_FOOT_YAW_WEIGHT`, `SKATE_OFFBOARD_FOOT_FLAT_WEIGHT`, `SKATE_OFFBOARD_FOOT_RECOVERY_WEIGHT` | 0 | Stage 2 shaping terms |
| `SKATE_LEARNING_RATE` | 1e-3 | PPO learning rate |
| `SKATE_LOAD_RUN`, `SKATE_LOAD_CHECKPOINT` | | start from another checkpoint (Stage 2 fine-tunes) |
| `MODE` | `skate` | `walk` selects the walker task / `logs/rsl_rl/k1_walk` |

### Reproduce the Stage 1 setup (one seed)

```bash
MAX_ITERS=20000 SKATE_NUM_ENVS=6144 SKATE_SEED=0 \
SKATE_BOARD_DISTANCE_WEIGHT=40 SKATE_GROUNDED_BODY_PROGRESS_WEIGHT=15 \
SKATE_XOR_STANCE_BONUS_WEIGHT=5 SKATE_ANY_FOOT_GROUND_WEIGHT=4 \
SKATE_BOARD_FOOT_ALIGNMENT_WEIGHT=0 SKATE_OFFBOARD_FOOT_YAW_WEIGHT=0 \
SKATE_OFFBOARD_FOOT_RECOVERY_WEIGHT=0 SKATE_OFFBOARD_FOOT_FLAT_WEIGHT=0 \
SKATE_ACTION_RATE_WEIGHT=-0.01 \
./train.sh start
```

`./train.sh start` automatically resumes from the shipped walker warm start
`logs/rsl_rl/k1_skate/walk_warmstart/model_0.pt` into a new run directory.
To run several seeds one after another, use
`MAX_ITERS=20000 tools/launch_stage1_multiseed.sh 0 1 2`, which also appends to
`results/stage1_multiseed/runs.csv`. Budget about 29 h per seed on a
16 GB RTX 5070 Ti.

Other commands: `./train.sh stop`, `./train.sh resume [run]` (see the resume
caveat in [gotchas](#known-issues-and-gotchas)), `./train.sh play [iter]`
(latest run), `./train.sh bench-envs 4096 6144 8192`.

### Retrain the walker / rebuild the warm start

```bash
MODE=walk ./train.sh start        # Mjlab-Walk-Flat-Booster-K1, arms/head locked
MODE=walk ./train.sh play         # check it walks
./train.sh warmstart              # pads the walker actor into a skate checkpoint
```

`./train.sh warmstart` takes the **latest** `k1_walk` run and **deletes and
replaces** `logs/rsl_rl/k1_skate/walk_warmstart/`. The shipped warm start was
built from `k1_walk/2026-04-14_19-13-49/model_5100.pt`. Keep a copy if you want
to stay comparable with the thesis runs.

---

## Monitoring and analysis

```bash
./train.sh status         # follow container logs, filtered to the useful lines
./train.sh summary        # latest scalar summary of the newest run(s)  (--compare 5)
./train.sh compare        # newest run vs the selected 20k baseline at the same iteration
./train.sh tensorboard    # http://localhost:6006
```

**Look at `Episode_Metrics/*`, not `Episode_Reward/*`.** Metrics are true
per-step means in physical units. The most informative are
`board_forward_speed_mps`, `grounded_body_progress_mps`, `xor_stance_rate`,
`offboard_foot_near_ground_rate`, `offboard_foot_height_m` and
`robot_board_yaw_diff_abs`, plus the `Episode_Termination/*` breakdown.

Analysis tools (run from the repo root; `uv` installs their small
dependency set from `tools/pyproject.toml`):

| Tool | Purpose |
|---|---|
| `tools/plot_training.py <run> --out <dir>` | full per-run plot set + `scalars.csv` |
| `tools/plot_stage1_multiseed.py <runs or csv.gz...> --out <dir>` | mean/std, 95% CI and per-seed plots + final summary |
| `tools/replot_thesis_grids.py` | re-renders the 2-row thesis grids from `results/stage1_multiseed/*.csv.gz` |
| `tools/compare_stage1_baseline.py [run]` | run vs selected baseline table |
| `tools/skate_summary.py` | terminal summary (`./train.sh summary`) |
| `tools/skate_thesis_report.py` | Stage 2 branch report from `results/experiment_registry.csv` (needs the branches' raw event files) |
| `tools/plot_experiment_tree.py` | branch diagram |
| `tools/best_checkpoint.py` | best checkpoint by mean reward |
| `tools/skate_sim2sim.sh` | viser playback of any run/checkpoint |
| `tools/stage1_trajectory_figure.sh`, `tools/capture_stage1_trajectory.py` | deterministic long rollout + fixed-camera trajectory figures (in Docker) |
| `tools/stage1_seed_sweep.sh`, `tools/sweep_stage1_trajectory_seeds.py` | rank rollout seeds by survival/distance |
| `tools/render_paper_video.py` | render a video from cached rollout states (no physics re-run) |
| `tools/pose_editor.py` | interactive MuJoCo editor used to design the push-stance spawn pose |
| `tools/warmstart_skate.py` | walker to skate actor surgery (`./train.sh warmstart`) |
| `tools/warmstart_skate_stage2.py` | actor-only warm start for fine-tuning under a new reward |

Example: regenerate the three-seed figures **without any raw logs**, straight
from the shipped CSVs:

```bash
uv run --project tools tools/plot_stage1_multiseed.py \
  results/scalars/stage1_seed{0,1,2}_*.csv.gz --out outputs/stage1_multiseed
```

`results/scalars/*.csv.gz` contain **every** scalar logged at **every**
iteration for the walker, the selected policy and the three seeds (step, tag,
value; `pandas.read_csv` reads them directly). Tags ending in `/time` use
wall-clock seconds as the step. The raw TensorBoard event files (about
100 MB each) are not in the repository.

---

## Software environment (read this before upgrading anything)

Every run used the **same pinned base image**. Do not change it casually.

| Component | Version |
|---|---|
| mjlab | 1.1.1, upstream commit [`e3600613`](https://github.com/mujocolab/mjlab/commit/e36006133b385eb3ac947433be1c8698df583aad) (2026-02-25) |
| Base image | `ghcr.io/mujocolab/mjlab@sha256:839578a88c72ab26c120edd7250ea9a38c94f96f3e6d75cd445e020eef86849d` |
| mujoco / mujoco-warp | 3.5.1.dev870253531 / 3.5.0 |
| warp-lang | 1.12.0.dev20260206 |
| rsl-rl-lib | 4.0.1 |
| torch | 2.9.0+cu128 (CUDA 12.8), Python 3.13 |

* The Dockerfile pins this image **by digest**, so `docker build` gives the
  thesis environment as long as GHCR keeps that image. **Keep a copy:**
  `docker save k1-mjlab | gzip > k1-mjlab.tar.gz` on lab storage is cheap
  insurance.
* A plain local install of that mjlab commit **no longer works**: its
  `uv.lock` pins a nightly MuJoCo wheel that py.mujoco.org has since removed
  (HTTP 404). `scripts/setup_mjlab.sh` still creates a correct checkout with
  the overlay applied, which is useful for reading, editing and diffing the
  code, but run things in Docker.
* Moving to a newer mjlab is possible but is a **port**: newer releases ship
  rsl-rl 5.x and API changes, and a different MuJoCo changes the contact
  dynamics. Expect to re-tune and retrain, and do not compare numbers across
  versions without re-running the baseline.

---

## Included checkpoints

All under `logs/rsl_rl/`, each with the exact `params/env.yaml` and
`params/agent.yaml` it was trained with, plus the trainer's ONNX actor export.

| Path | What it is |
|---|---|
| `k1_walk/2026-04-14_19-13-49/model_5100.pt` | omnidirectional walker (warm-start source) |
| `k1_skate/walk_warmstart/model_0.pt` | walker actor padded to the skate observation space. **Every skate run starts here** |
| `k1_skate/2026-04-26_17-22-19/model_20000.pt` | **selected policy** (seed 42; figures, video, 360 s rollout) |
| `k1_skate/2026-04-26_17-22-19/model_15400.pt` | same run, earlier checkpoint (also visually validated) |
| `k1_skate/2026-05-09_18-29-29/model_19999.pt` | seed 0, final |
| `k1_skate/2026-05-09_18-29-29/model_13800.pt` | seed 0, good qualitative example |
| `k1_skate/2026-05-13_14-43-22/model_19999.pt` | seed 1, final |
| `k1_skate/2026-05-14_18-47-48/model_19600.pt` | seed 2, last saved (run stopped at 19,791) |
| `k1_skate/2026-04-2*/…`, `2026-05-05_*` (params only) | Stage 2 branch configs (see [experiment history](docs/experiment_history.md#4-stage-2-trying-to-get-a-fuller-stroke-all-failed-configs-in-repo)) |

`logs/` is git-ignored apart from these files, so new runs stay local. Add a
checkpoint deliberately with `git add -f`.

---

## Method in one page

* **Task** `Mjlab-Skate-Flat-Booster-K1`: K1 (22 DoF, arm and head actions
  locked at scale 0) on a 590 x 390 mm free-caster board on flat ground. 50 Hz
  policy, 200 Hz physics, 20 s episodes. Every episode starts in a **push
  stance** (one foot on the deck, one on the ground) with the board at rest.
* **Command:** forward board velocity 0.2-0.6 m/s in the **board** frame.
* **Observations:** proprioception plus board pose, velocity and tilt
  relative to the robot, and per-foot board contact. The actor gets noise and
  a 1-3 step delay; the critic gets clean values (asymmetric actor-critic).
* **Rewards:** upright (12), trunk height (15), **board distance travelled
  while upright** (40), **trunk progress while in XOR stance** (15), XOR
  stance (5), off-board foot near the ground (4), penalties for idling on the
  deck (-10), board moving the wrong way (-4), action rate and self-collision.
  No velocity-tracking reward, no reference motion.
* **Terminations** (the core idea): board foot displaced > 5 cm in the board
  frame, both feet on the deck, robot-board yaw > 0.4 rad, trunk < 0.40 m,
  board out of bounds, robot far from board, board inverted, spinning,
  tilt > 50°. Each one removes an exploit that appeared during development.
* **PPO** (rsl_rl): MLP (512, 256, 128), 24 steps x 6144 envs per
  iteration, 20k iterations, actor warm-started from a 5.1k-iteration walker.

Details and justification for every term: [`docs/method.md`](docs/method.md).

---

## Known issues and gotchas

1. **The skill is conservative.** The off-board foot stays near the ground
   about 92% of the time. Higher "speed" in TensorBoard does not mean better
   skating. Every Stage 2 branch that raised speed looked worse in the viewer.
   **Always inspect checkpoints visually** (`tools/skate_sim2sim.sh`).
2. **Long rollouts stall.** In play mode the selected policy often stops
   making progress after a few seconds. Training episodes are only 20 s.
3. **Not bitwise reproducible.** The same seed and config give similar but
   not identical runs (GPU parallel simulation). The selected April policy was
   trained with an earlier state of the code and cannot be regenerated
   exactly. The seeds were trained with exactly the code in this repository.
4. **Resuming after an interruption collapsed a run.** After a power outage,
   resuming seed 1 from checkpoint 12,200 collapsed immediately. Prefer
   uninterrupted runs, disable sleep and screen lock on Windows/WSL hosts,
   and test resume behaviour before relying on it.
5. **`Episode_Reward/*` is scaled** (`mean(weight * reward * dt) / episode_length_s`).
   Do not read it as a per-step rate; use `Episode_Metrics/*`.
6. **Arm and head actions are ignored** (scale 0) to match the walker. If you
   unlock them, the warm-started actor's outputs for those joints are
   untrained.
7. **`./train.sh warmstart` overwrites the shipped warm start** (see above).
8. **TensorBoard needs `setuptools<81`** (it imports `pkg_resources`), which
   is pinned in `tools/pyproject.toml`.
9. `rewards.py` contains many **legacy reward functions** from earlier
   attempts. Only the terms registered in `skate_env_cfg.py` are active.
10. `tools/skate_thesis_report.py` and `tools/plot_experiment_tree.py` were
    written against the full local logs. The Stage 2 branch event files are
    not in the repository, so their outputs are pre-computed in
    `results/stage2_branches/`.

---

## Where to go next

In order of expected value (details in
[`docs/hardware_deployment_and_future_work.md`](docs/hardware_deployment_and_future_work.md)):

1. **Test the near-ground hypothesis.** Reduce or anneal
   `SKATE_ANY_FOOT_GROUND_WEIGHT` and add the existing recovery-height reward,
   to see whether a real lift-and-recover stroke emerges. The planned "Stage
   2g" fine-tune is the cheapest first experiment.
2. **Termination ablations** to show which terminations actually matter.
3. **More seeds** for tighter confidence intervals.
4. A **small style prior** (AMP-like) on top of the task rewards and
   terminations, if rewards alone stay insufficient.
5. **Mounting the board**, **steering**, and longer-horizon stability.
6. **Hardware:** the policy needs board pose, velocity, tilt and contact
   observations, which the real robot does not provide. That needs a
   board-tracking pipeline (for example an AprilTag on the deck), a
   `booster_deploy` task and system identification first.

---

## Citation

If you build on this work, please cite:

```bibtex
@inproceedings{soenessardien2026k1skate,
  title     = {Reference-Free Humanoid Skateboarding via Termination-Shaped Reinforcement Learning},
  author    = {Soenessardien, Ganeshvar and Przystupa, Michael and Luck, Kevin},
  booktitle = {IEEE-RAS International Conference on Humanoid Robots (Humanoids)},
  year      = {2026}
}
```

MSc thesis: G. Soenessardien, *Reference-Free Humanoid Skateboarding via
Termination-Shaped Reinforcement Learning*, MSc Artificial Intelligence,
Vrije Universiteit Amsterdam, 2026.

## Third-party components

* **mjlab** ([mujocolab/mjlab](https://github.com/mujocolab/mjlab), Apache-2.0):
  the framework this project extends. The overlay files follow its structure,
  and `asset_zoo/robots/__init__.py` is a modified copy of the upstream file.
* **Booster K1 model** (`mjlab_overlay/src/mjlab/asset_zoo/robots/booster_k1/`):
  MJCF adapted and meshes copied from
  [BoosterRobotics/booster_assets](https://github.com/BoosterRobotics/booster_assets)
  (BSD-3-Clause, see `LICENSE.booster_assets` in that folder). Actuator
  parameters follow
  [BoosterRobotics/booster_train](https://github.com/BoosterRobotics/booster_train).
* **rsl_rl** (BSD-3-Clause) for PPO, used through mjlab.
