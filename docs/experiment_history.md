# Experiment history

This is a record of what was tried, what worked, what failed, and why. It is
meant to save the next person from repeating dead ends. Run directories refer
to `logs/rsl_rl/k1_skate/<run>`. Only the runs marked "in repo" have
checkpoints in this repository. For the Stage 2 branches only `params/` (the
exact saved configs) are included.

Machine-readable versions:
[`results/experiment_registry.csv`](../results/experiment_registry.csv),
[`results/stage1_multiseed/runs.csv`](../results/stage1_multiseed/runs.csv),
[`results/stage1_multiseed/segments.csv`](../results/stage1_multiseed/segments.csv).

## 0. Before Stage 1: exploit hunting (April 2026)

Roughly 40 short skate runs (2026-04-18 to 2026-04-26) iterated on the reward
and termination design. The recurring lesson was that **every shaping reward
that can be collected without propelling the board will be collected without
propelling the board**. Exploits found along the way, and the fix that closed
each one:

| Exploit | What the policy did | Fix |
|---|---|---|
| Free momentum | rode the initial board velocity given at reset | board starts at rest |
| Drift-at-target-speed | stood on the deck and leaned so the board drifted at the commanded speed | removed Gaussian speed tracking; reward forward **distance** instead (`board_distance_gated`) |
| Parallel stance | both feet on the deck, no propulsion | `both_feet_on_board` termination plus push-stance spawn for every env |
| Foot swinging | swung the off-board foot backward through the air (`directional_push` rewarded foot velocity, not body progress) | reward **trunk** progress while in XOR stance (`grounded_body_progress`) |
| Clip-through / hop | deck foot sank into the board or hopped | `board_foot_displaced` (5 cm in the board frame) |
| Helicopter spin | spun on the board ([`media/helicopter_stance.png`](../media/helicopter_stance.png)) | `spinning_out` termination |
| Split / sculling | deep split: the extended off-board leg sculls the board while the trunk collapses ([`media/split_foot_propulsion.png`](../media/split_foot_propulsion.png)) | `trunk_too_low`, `board_foot_displaced`, trunk-height gate on the distance reward |
| Back-and-forth rocking | rocked forwards and backwards with both feet on the deck ([`media/back_and_forth_*.png`](../media/)) | `both_feet_on_board` termination, `standing_still_on_board` penalty, non-negative distance reward |
| Push-off / side launch / board kick | pushed off the deck so the board shot backwards, twisted and launched sideways, or flipped the board | `board_wrong_way` penalty, `robot_board_yaw_misaligned`, `board_inverted` |
| Phase clock | with a phase observation and reference pose, learned the pose but not the push | phase observation disabled |
| Velocity curriculum | a timed curriculum to faster speeds destroyed a fragile drift strategy (peak reward 82 at iteration 7150, 36 by 18,700) | single fixed command range (0.2-0.6 m/s) |

Other bugs fixed in this period: the board-frame vs body-frame command bug in
`_cmd_world_xy`, position-based on-board checks that were too loose (`z_b > 0`
counted feet hovering beside the deck), and reading `Episode_Reward/*` as
per-step rates (see [method](method.md#9-metrics)).

## 1. Stage 1: the selected policy (in repo)

* **Run:** `2026-04-26_17-22-19`, seed 42, 6144 envs, warm-started from
  `walk_warmstart/model_0.pt`, trained to 20,000 iterations.
* **Checkpoints in repo:** `model_20000.pt` (selected; it is the policy in the
  figures and video) and `model_15400.pt` (also visually checked).
* **Behaviour:** reliable XOR push stance, real ground-stroke propulsion,
  upright for hundreds of steps. Conservative: small knee bend, small backward
  sweeps, and the off-board foot rarely lifts clear of the ground. Occasionally
  the ground leg rotates inward or pushes with the side of the foot, and the
  gait stalls.
* **Around iteration 20k:** board about 0.27-0.28 m/s, trunk about
  0.31-0.32 m/s, XOR stance about 98%, off-board foot near the ground about
  92%, robot-board yaw difference about 0.10 rad.
* **Long rollout:** see
  [`results/stage1_trajectory_360s/`](../results/stage1_trajectory_360s/). A
  14-seed sweep of deterministic 360 s rollouts at a 0.4 m/s command gave 3
  seeds that survived the full 360 s (`completed_seed_comparison.csv`).
  Rollouts tend to **stall**: in the rendered seed the board covers about
  2.1 m in the first 3 s and then makes very little further progress (about
  2.7 m after 360 s), even though the command stays constant. The video in
  `media/` therefore only shows the first 3.2 s, slowed to 0.25x.

**Important:** this exact policy cannot be regenerated bit-for-bit (see
section 3). Treat it as the empirical result, and treat the seeds as evidence
that the *setup* reliably produces the skill.

## 2. Stage 1 three-seed replication (in repo)

Same setup as the selected run but with explicit seeds 0, 1 and 2, all
starting from the same walker warm start (**not** from the selected skate
policy), 20,000 iterations each, 6144 envs, on one RTX 5070 Ti. That is about
5.1-5.3 s per iteration, about 28.7 h per seed, and about 3.6 days in total.

| Run | Seed | Final checkpoint | Notes |
|---|---|---|---|
| `2026-05-09_18-29-29` | 0 | `model_19999.pt` | Complete. `model_13800.pt` (also in repo) was visually checked as a good qualitative example |
| `2026-05-13_14-43-22` | 1 | `model_19999.pt` | Complete, clean restart (see below) |
| `2026-05-14_18-47-48` | 2 | `model_19600.pt` | Stopped at 19,791/20,000 iterations (1% short); scalars logged to 19,791. Treated as complete |

**Seed 1 history:** the first seed-1 run (`2026-05-10_23-36-54`) was healthy
until a power outage after checkpoint 12,200. Resuming from that checkpoint
(`2026-05-12_14-51-51`) **collapsed immediately**, so it was excluded. A clean
redo (`2026-05-12_15-02-56`) was interrupted again at about 9,100 iterations
when Windows locked and WSL/Docker stopped. The third attempt
(`2026-05-13_14-43-22`) is the one used. Interrupted segments were never
stitched together. Two accidental resume directories (`2026-05-12_14-42-12`,
`2026-05-12_14-47-33`) are irrelevant.

> **Lesson:** resuming PPO from a checkpoint after an interruption was not
> reliable here. The critic, optimiser and normaliser state interact with the
> resume path. Prefer uninterrupted runs, or test resume behaviour on a short
> run before relying on it.

Final values per seed and across seeds:
[`results/stage1_multiseed/final_summary_by_seed.csv`](../results/stage1_multiseed/final_summary_by_seed.csv)
and the README results table.

## 3. Reproducibility caveats

* A **seeded replay** of the selected run (`2026-05-06_18-33-34`, seed 42,
  identical saved settings) produced a similar but **not identical** policy.
  The first saved checkpoints of the two runs already differ:
  * original `2026-04-26_17-22-19/model_0.pt` actor digest
    `73aec1bcab1b11bd0228f68397f35ca29fee5156add61dc0d03614bab81e38bc`
  * replay `2026-05-06_18-33-34/model_0.pt` actor digest
    `7e0cb566634a300d46d35c564202383e16d47a025a1026088463809f2133c84d`
* The saved `params/env.yaml` records reward function **names and
  parameters**, not the source code. Code edited between 2026-04-26 and the
  May runs (the extra zero-weight Stage 2 terms and metrics) is not visible in
  the YAML. The code in this repository is byte-identical to the image used
  for the three seeds; the selected April run used an earlier state of the
  same files.
* Parallel GPU simulation (MuJoCo-Warp) is not bitwise deterministic. Two
  launches with the same seed and config (interrupted seed 1 vs the seed-1
  redo) diverged slightly from the first iterations: at iteration 100,
  reward 25.03 vs 24.51 and board speed 0.431 vs 0.379 m/s.

## 4. Stage 2: trying to get a fuller stroke (all failed, configs in repo)

Goal: keep Stage 1 mechanics but get a clear push-and-recover cycle instead of
the low shuffle. All branches are fine-tunes (actor-only warm start via
`tools/warmstart_skate_stage2.py`). The Stage 1 values were: distance 40,
progress 15, XOR 5, near-ground 4, all Stage 2 terms 0, action rate -0.01,
learning rate 1e-3.

| Branch | Run | Source | Changes vs Stage 1 | LR | Outcome |
|---|---|---|---|---|---|
| 2a speed/confidence | `2026-04-28_18-03-55` | Stage 1 20k | distance 50, XOR 3, near-ground 1, actor std 0.15 | 2e-4 | Faster on paper (board about 0.52 m/s) but still a tiny shuffle; episodes about halved |
| 2b board-foot alignment | `2026-04-29_14-25-15` | Stage 1 20k | distance 45, XOR 3, near-ground 0.5, on-board foot yaw -2 | 1e-4 | More upright and stable but more conservative; speed fell, foot yaw stayed high |
| 2c confident strokes | `2026-04-29_20-44-31` | **2b** model_4400 | distance 55, XOR 1, near-ground 0, on-board yaw -4, action rate -0.003 | 7.5e-5 | Fast, but pushed with the **side edge** of the foot and then stalled; diagnostic only |
| 2d flat foot | `2026-04-30_15-23-07` | Stage 1 20k | distance 45, off-board flatness -6 | 1e-4 | Side-edge contact went down; the policy compensated by turning the feet outward and side-stepping |
| 2e diagnostic | `2026-05-05_15-01-33` | Stage 1 20k | none (Stage 1 weights), new foot-yaw and knee-velocity metrics | 1e-4 | Knee is **not** frozen (about 2.6-3.2 rad/s); the problem is foot orientation (yaw about 0.5-0.7 rad) |
| 2f foot-yaw control | `2026-05-05_22-05-01` | Stage 1 20k | on-board yaw -4, off-board yaw -8 | 1e-4 | Helped briefly, then regressed by about 800-1800 iterations to high speed with large foot yaw and board out-of-bounds |
| 2g recovery cycle | (not run) | Stage 1 20k | distance 35, progress 12, XOR 1.5, near-ground 0.5, recovery-height +3, yaw -2/-2, action rate -0.02 | 2e-5 | Planned only. This is the most direct test of the near-ground hypothesis |

Branch diagram: [`results/stage2_branches/stage_branch_tree.png`](../results/stage2_branches/stage_branch_tree.png).
Latest metrics per branch: [`results/stage2_branches/branch_latest_metrics.csv`](../results/stage2_branches/branch_latest_metrics.csv).

Exact launch commands follow the pattern below. Build the actor-only warm
start first, then train with the branch's environment variables:

```bash
# 1. Make a fresh 1-iteration skate template (any short run works), then:
docker run --rm --gpus all -v "$PWD/logs":/app/logs -v "$PWD/tools":/tools k1-mjlab \
  uv run python /tools/warmstart_skate_stage2.py \
    --source-ckpt   /app/logs/rsl_rl/k1_skate/2026-04-26_17-22-19/model_20000.pt \
    --template-ckpt /app/logs/rsl_rl/k1_skate/<template_run>/model_0.pt \
    --output        /app/logs/rsl_rl/k1_skate/my_branch_warmstart/model_0.pt \
    --target-std 0.8
cp -r logs/rsl_rl/k1_skate/<template_run>/params logs/rsl_rl/k1_skate/my_branch_warmstart/

# 2. Train the branch (example: the planned Stage 2g)
SKATE_LOAD_RUN=my_branch_warmstart SKATE_LOAD_CHECKPOINT=model_0.pt \
SKATE_NUM_ENVS=6144 SKATE_BOARD_DISTANCE_WEIGHT=35 SKATE_GROUNDED_BODY_PROGRESS_WEIGHT=12 \
SKATE_XOR_STANCE_BONUS_WEIGHT=1.5 SKATE_ANY_FOOT_GROUND_WEIGHT=0.5 \
SKATE_OFFBOARD_FOOT_RECOVERY_WEIGHT=3 SKATE_BOARD_FOOT_ALIGNMENT_WEIGHT=-2 \
SKATE_OFFBOARD_FOOT_YAW_WEIGHT=-2 SKATE_OFFBOARD_FOOT_FLAT_WEIGHT=0 \
SKATE_ACTION_RATE_WEIGHT=-0.02 SKATE_LEARNING_RATE=2e-5 MAX_ITERS=2000 \
./train.sh start
```

### Lessons from Stage 2

1. **Branch from the validated policy, not from other failed branches.**
   Stacking continuations (2b, then 2c) inherited artefacts and produced
   exploit-like contact strategies.
2. **Higher scalar speed did not mean better skating.** Every "faster" branch
   was visually worse. Always inspect checkpoints in the viewer before
   trusting a metric.
3. **Penalising one symptom moves the problem.** Flatness led to toe-out, and
   yaw penalties led to out-of-bounds runs. Orientation penalties alone did
   not produce a stroke.
4. Fine-tuning with a new objective needs a fresh critic, a low learning rate
   and reduced exploration noise. Otherwise the 20k skill is destroyed within
   a few hundred iterations.

## 5. Things that did not make it into the thesis

* Real-robot deployment: planned, not done (see
  [hardware deployment](hardware_deployment_and_future_work.md)).
* An earlier attempt used MJX and RL-X on a separate code base and was
  abandoned in favour of mjlab (MuJoCo-Warp + rsl_rl); nothing from it is
  needed to use this repository.
