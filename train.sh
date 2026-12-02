#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# K1 Training — start / stop / resume / status / play / plot
#
# MODE env var selects the task (default: skate):
#   MODE=skate  → Mjlab-Skate-Flat-Booster-K1  (logs/rsl_rl/k1_skate)
#   MODE=walk   → Mjlab-Walk-Flat-Booster-K1   (logs/rsl_rl/k1_walk)
#
#   ./train.sh start        Start fresh training in a tmux session
#   ./train.sh resume       Resume from the latest checkpoint
#   ./train.sh stop         Gracefully stop training
#   ./train.sh status       Show live training logs
#   ./train.sh play         Launch viser viewer with latest checkpoint
#   ./train.sh sim2sim      Launch explicit skate sim2sim viewer for any run/ckpt
#   ./train.sh summary      Print latest scalar summary from TensorBoard logs
#   ./train.sh compare      Compare latest run against original 20k baseline
#   ./train.sh bench-envs   Quick throughput benchmark for different env counts
#   ./train.sh plot         Generate thesis plots from latest run
#   ./train.sh tensorboard  Launch tensorboard on port 6006
#   ./train.sh help         Show this help
#
# Walking pretrain + skating warm-start flow:
#   MODE=walk ./train.sh start      # train omnidirectional walker
#   MODE=walk ./train.sh play       # verify walker
#   ./train.sh start                # skating (eventually warm-started from walker)
# ──────────────────────────────────────────────────────────────────────────────
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
# MODE controls which experiment/task we're operating on: skate (default) or walk.
MODE="${MODE:-skate}"
case "$MODE" in
    skate)
        EXPERIMENT="k1_skate"
        TASK_ID="Mjlab-Skate-Flat-Booster-K1"
        CONTAINER_NAME="k1-skate-train"
        TMUX_SESSION="k1-train"
        ;;
    walk)
        EXPERIMENT="k1_walk"
        TASK_ID="Mjlab-Walk-Flat-Booster-K1"
        CONTAINER_NAME="k1-walk-train"
        TMUX_SESSION="k1-walk-train"
        ;;
    *)
        echo "Unknown MODE: $MODE (expected: skate, walk)" >&2
        exit 1
        ;;
esac
LOG_BASE="$PROJECT_DIR/logs/rsl_rl/$EXPERIMENT"
PLOT_DIR="$PROJECT_DIR/plots/$EXPERIMENT"
IMAGE="k1-mjlab"

# ── Helpers ──────────────────────────────────────────────────────────────────

_latest_run() {
    local latest
    latest=$(ls -1d "$LOG_BASE"/20* 2>/dev/null | sort | tail -1)
    if [[ -z "$latest" ]]; then
        echo "No runs found under $LOG_BASE" >&2
        return 1
    fi
    echo "$latest"
}

_latest_checkpoint() {
    local run_dir="$1"
    ls -1 "$run_dir"/model_*.pt 2>/dev/null \
        | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' \
        | sort -n | tail -1 | awk '{print $2}'
}

_run_dir_name() {
    basename "$(_latest_run)"
}

_is_running() {
    docker ps --filter "name=$CONTAINER_NAME" --format '{{.Names}}' | grep -q "$CONTAINER_NAME"
}

_docker_env_args() {
    local keys=(
        SKATE_NUM_ENVS
        SKATE_SEED
        SKATE_BOARD_DISTANCE_WEIGHT
        SKATE_GROUNDED_BODY_PROGRESS_WEIGHT
        SKATE_XOR_STANCE_BONUS_WEIGHT
        SKATE_ANY_FOOT_GROUND_WEIGHT
        SKATE_BOARD_FOOT_ALIGNMENT_WEIGHT
        SKATE_OFFBOARD_FOOT_YAW_WEIGHT
        SKATE_ACTION_RATE_WEIGHT
        SKATE_OFFBOARD_FOOT_RECOVERY_WEIGHT
        SKATE_OFFBOARD_FOOT_FLAT_WEIGHT
        SKATE_LEARNING_RATE
    )
    local key
    for key in "${keys[@]}"; do
        if [[ -n "${!key:-}" ]]; then
            printf -- "-e%s=%s\n" "$key" "${!key}"
        fi
    done
}

_tmux_env_prefix() {
    local keys=(
        MODE
        MAX_ITERS
        SKATE_SEED
        SKATE_LOAD_RUN
        SKATE_LOAD_CHECKPOINT
        SKATE_NUM_ENVS
        SKATE_BOARD_DISTANCE_WEIGHT
        SKATE_GROUNDED_BODY_PROGRESS_WEIGHT
        SKATE_XOR_STANCE_BONUS_WEIGHT
        SKATE_ANY_FOOT_GROUND_WEIGHT
        SKATE_BOARD_FOOT_ALIGNMENT_WEIGHT
        SKATE_OFFBOARD_FOOT_YAW_WEIGHT
        SKATE_ACTION_RATE_WEIGHT
        SKATE_OFFBOARD_FOOT_RECOVERY_WEIGHT
        SKATE_OFFBOARD_FOOT_FLAT_WEIGHT
        SKATE_LEARNING_RATE
    )
    local key
    for key in "${keys[@]}"; do
        if [[ -n "${!key:-}" ]]; then
            printf "%q=%q " "$key" "${!key}"
        fi
    done
}

_docker_run() {
    local extra_env=()
    while IFS= read -r line; do
        [[ -n "$line" ]] && extra_env+=("$line")
    done < <(_docker_env_args)
    docker run --rm --runtime=nvidia --gpus all \
        --name "$CONTAINER_NAME" \
        -v "$PROJECT_DIR/logs":/app/logs \
        -e WANDB_MODE=disabled \
        "${extra_env[@]}" \
        "$IMAGE" \
        "$@"
}

# ── Commands ─────────────────────────────────────────────────────────────────

cmd_start() {
    if _is_running; then
        echo "Training is already running (container: $CONTAINER_NAME)"
        echo "Use './train.sh status' to watch logs, or './train.sh stop' to stop."
        exit 1
    fi

    echo "Starting fresh training in tmux session '$TMUX_SESSION'..."
    local tmux_cmd
    tmux_cmd="$(_tmux_env_prefix)$(printf "%q" "$PROJECT_DIR/train.sh") _train_fresh"
    tmux new-session -d -s "$TMUX_SESSION" \
        "$tmux_cmd"
    echo ""
    echo "Training started!"
    echo "  Watch logs:   ./train.sh status"
    echo "  Stop:         ./train.sh stop"
    echo "  Attach tmux:  tmux attach -t $TMUX_SESSION"
}

cmd_resume() {
    if _is_running; then
        echo "Training is already running (container: $CONTAINER_NAME)"
        exit 1
    fi

    local run_dir
    if [[ -n "${1:-}" ]]; then
        if [[ -d "$1" ]]; then
            run_dir="$1"
        elif [[ -d "$LOG_BASE/$1" ]]; then
            run_dir="$LOG_BASE/$1"
        else
            echo "Run not found: $1"
            exit 1
        fi
    else
        run_dir=$(_latest_run) || exit 1
    fi
    local run_name
    run_name=$(basename "$run_dir")

    local ckpt
    ckpt=$(_latest_checkpoint "$run_dir")
    if [[ -z "$ckpt" ]]; then
        echo "No checkpoints found in $run_dir"
        exit 1
    fi

    local iter
    iter=$(basename "$ckpt" | sed 's/model_\([0-9]*\)\.pt/\1/')
    echo "Resuming from: $run_name / model_${iter}.pt"

    local tmux_cmd
    tmux_cmd="$(_tmux_env_prefix)$(printf "%q" "$PROJECT_DIR/train.sh") _train_resume $(printf "%q" "$run_name")"
    tmux new-session -d -s "$TMUX_SESSION" \
        "$tmux_cmd"
    echo ""
    echo "Training resumed!"
    echo "  Watch logs:   ./train.sh status"
    echo "  Stop:         ./train.sh stop"
    echo "  Attach tmux:  tmux attach -t $TMUX_SESSION"
}

cmd_stop() {
    if ! _is_running; then
        echo "No training is running."
        # Clean up tmux if lingering
        tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true
        exit 0
    fi

    echo "Stopping training (waiting for current iteration to finish)..."
    docker stop -t 30 "$CONTAINER_NAME" 2>/dev/null || true
    tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true
    echo "Stopped."

    local run_dir
    run_dir=$(_latest_run 2>/dev/null) || true
    if [[ -n "$run_dir" ]]; then
        local ckpt
        ckpt=$(_latest_checkpoint "$run_dir")
        if [[ -n "$ckpt" ]]; then
            local iter
            iter=$(basename "$ckpt" | sed 's/model_\([0-9]*\)\.pt/\1/')
            echo "Latest checkpoint: model_${iter}.pt"
            echo "Resume with: ./train.sh resume"
        fi
    fi
}

cmd_status() {
    if ! _is_running; then
        echo "No training is currently running."
        local run_dir
        run_dir=$(_latest_run 2>/dev/null) || true
        if [[ -n "$run_dir" ]]; then
            local ckpt
            ckpt=$(_latest_checkpoint "$run_dir")
            if [[ -n "$ckpt" ]]; then
                local iter
                iter=$(basename "$ckpt" | sed 's/model_\([0-9]*\)\.pt/\1/')
                echo "Last run: $(basename "$run_dir"), checkpoint: model_${iter}.pt"
            fi
        fi
        exit 0
    fi

    echo "Attaching to training logs (Ctrl+C to detach)..."
    echo "─────────────────────────────────────────────────"
    docker logs -f "$CONTAINER_NAME" 2>&1 | grep --line-buffered -E \
        "Learning iteration|Mean reward|Mean episode length|ETA|upright|trunk_height|board_distance_gated|grounded_body_progress|xor_stance_bonus|any_foot_near_ground|onboard_foot_yaw_alignment|offboard_foot_yaw_alignment|offboard_foot_recovery_height|offboard_foot_flatness|Episode_Metrics/board_forward_speed_mps|Episode_Metrics/grounded_body_progress_mps|Episode_Metrics/trunk_forward_velocity_mps|Episode_Metrics/xor_stance_rate|Episode_Metrics/offboard_foot_near_ground_rate|Episode_Metrics/offboard_foot_height_m|Episode_Metrics/offboard_foot_recovery_rate|Episode_Metrics/offboard_foot_swing_clearance_m|Episode_Metrics/offboard_foot_trailing_distance_m|Episode_Metrics/offboard_foot_lateral_offset_m|Episode_Metrics/offboard_foot_flatness_error|Episode_Metrics/offboard_foot_yaw_error_abs|Episode_Metrics/offboard_ground_knee_velocity_abs|Episode_Metrics/board_contact_rate|Episode_Metrics/ground_contact_rate|Episode_Metrics/robot_board_yaw_diff_abs|Episode_Metrics/board_lateral_speed_mps|Episode_Metrics/board_yaw_rate_abs|standing_still_on_board|board_wrong_way|fell_over|robot_far_from_board|trunk_too_low|spinning_out|board_foot_displaced|robot_board_yaw_misaligned|both_feet_on_board"
}

cmd_summary() {
    (cd "$PROJECT_DIR" && UV_CACHE_DIR=/tmp/uv-cache uv run --project tools tools/skate_summary.py "$@")
}

cmd_compare() {
    (cd "$PROJECT_DIR" && UV_CACHE_DIR=/tmp/uv-cache uv run --project tools tools/compare_stage1_baseline.py "$@")
}

cmd_bench_envs() {
    local counts=("$@")
    if [[ ${#counts[@]} -eq 0 ]]; then
        counts=(4096 6144 8192)
    fi
    local bench_iters="${BENCH_ITERS:-12}"

    echo "Benchmarking env counts: ${counts[*]}"
    echo "Iterations per test: $bench_iters"
    echo ""
    printf "%10s | %12s | %10s | %10s\n" "num_envs" "steps_per_s" "collect_s" "iter_s"
    printf "%s\n" "--------------------------------------------------------"

    local num_envs
    for num_envs in "${counts[@]}"; do
        local bench_name="${EXPERIMENT}_bench_${num_envs}"
        local tmp_log
        tmp_log="$(mktemp)"
        echo "Running $bench_name ..."
        docker run --rm --runtime=nvidia --gpus all \
            --name "${CONTAINER_NAME}-bench-${num_envs}" \
            -v "$PROJECT_DIR/logs":/app/logs \
            -e WANDB_MODE=disabled \
            -e SKATE_NUM_ENVS="$num_envs" \
            "$IMAGE" \
            uv run train "$TASK_ID" \
            --agent.experiment-name "$bench_name" \
            --agent.max-iterations "$bench_iters" \
            --agent.upload-model False \
            --agent.logger tensorboard > "$tmp_log" 2>&1

        awk -v envs="$num_envs" '
            /Steps per second:/ { sps += $NF; n_sps += 1 }
            /Collection time:/  { ct = $NF; sub(/s$/, "", ct); csum += ct; n_ct += 1 }
            /Iteration time:/   { it = $NF; sub(/s$/, "", it); isum += it; n_it += 1 }
            END {
                if (n_sps == 0) {
                    printf "%10s | %12s | %10s | %10s\n", envs, "FAILED", "-", "-"
                } else {
                    printf "%10s | %12.0f | %10.3f | %10.3f\n",
                        envs, sps / n_sps, csum / n_ct, isum / n_it
                }
            }
        ' "$tmp_log"
        rm -f "$tmp_log"
    done
}

cmd_play() {
    local requested_ckpt="${1:-}"
    local run_dir
    run_dir=$(_latest_run) || exit 1
    local ckpt
    if [[ -n "$requested_ckpt" ]]; then
        if [[ "$requested_ckpt" =~ ^[0-9]+$ ]]; then
            requested_ckpt="model_${requested_ckpt}.pt"
        fi
        ckpt="$run_dir/$requested_ckpt"
    else
        ckpt=$(_latest_checkpoint "$run_dir")
    fi
    if [[ -z "$ckpt" ]]; then
        echo "No checkpoints found."
        exit 1
    fi
    if [[ ! -f "$ckpt" ]]; then
        echo "Checkpoint not found: $ckpt"
        exit 1
    fi

    local iter
    iter=$(basename "$ckpt" | sed 's/model_\([0-9]*\)\.pt/\1/')
    local container_ckpt="/app/logs/rsl_rl/$EXPERIMENT/$(basename "$run_dir")/model_${iter}.pt"

    echo "Playing checkpoint: model_${iter}.pt"
    echo "Open http://localhost:8081 in your browser"
    echo "Press Ctrl+C to stop."
    echo ""

    docker run --rm --runtime=nvidia --gpus all \
        --name k1-skate-play \
        -p 8081:8080 \
        -v "$PROJECT_DIR/logs":/app/logs \
        -e WANDB_MODE=disabled \
        "$IMAGE" \
        uv run play $TASK_ID \
        --checkpoint-file "$container_ckpt" \
        --viewer viser \
        --num-envs 1
}

cmd_sim2sim() {
    "$PROJECT_DIR/tools/skate_sim2sim.sh" "$@"
}

cmd_plot() {
    local run_dir
    run_dir=$(_latest_run) || exit 1

    echo "Generating thesis plots..."
    (cd "$PROJECT_DIR" && uv run --project tools tools/plot_training.py "$run_dir" --out "$PLOT_DIR")
    echo ""
    echo "Plots saved to: $PLOT_DIR/"
    ls -1 "$PLOT_DIR"/*.png 2>/dev/null | while read -r f; do echo "  $(basename "$f")"; done
}

cmd_warmstart() {
    # Build a skate-compatible warm-start checkpoint from the latest walker run.
    if [[ "$MODE" != "skate" ]]; then
        echo "warmstart must be run in skate mode (default). Current MODE=$MODE"
        exit 1
    fi

    local walker_run
    walker_run=$(ls -1d "$PROJECT_DIR/logs/rsl_rl/k1_walk"/20* 2>/dev/null | sort | tail -1)
    if [[ -z "$walker_run" ]]; then
        echo "No walker run found under logs/rsl_rl/k1_walk/"
        exit 1
    fi
    local walker_ckpt
    walker_ckpt=$(ls -1 "$walker_run"/model_*.pt 2>/dev/null \
        | sed 's/.*model_\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | awk '{print $2}')
    if [[ -z "$walker_ckpt" ]]; then
        echo "No walker checkpoint in $walker_run"
        exit 1
    fi
    echo "Using walker checkpoint: $walker_ckpt"

    local warmstart_dir="$LOG_BASE/walk_warmstart"
    local template_dir="$warmstart_dir/_template"
    rm -rf "$warmstart_dir"
    mkdir -p "$template_dir"

    # Step 1: generate a fresh skate checkpoint (iter 0) to use as a template
    #         for the correct shapes/keys.
    echo "Step 1/2: generating fresh skate template checkpoint (iter 0)..."
    docker run --rm --runtime=nvidia --gpus all \
        --name "${CONTAINER_NAME}-tmpl" \
        -v "$PROJECT_DIR/logs":/app/logs \
        -e WANDB_MODE=disabled \
        "$IMAGE" \
        uv run train "$TASK_ID" \
        --agent.experiment-name "${EXPERIMENT}/walk_warmstart/_template" \
        --agent.max-iterations 1 \
        --agent.save-interval 1 \
        --agent.upload-model False \
        --agent.logger tensorboard 2>&1 | tail -30

    # The fresh run writes into logs/rsl_rl/k1_skate/walk_warmstart/_template/<timestamp>/
    local fresh_run
    fresh_run=$(ls -1d "$template_dir"/20* 2>/dev/null | sort | tail -1)
    local template_ckpt="$fresh_run/model_0.pt"
    if [[ ! -f "$template_ckpt" ]]; then
        echo "Template generation failed — no model_0.pt at $template_ckpt"
        exit 1
    fi

    # Step 2: surgery.
    echo "Step 2/2: warm-starting actor from walker..."
    docker run --rm --runtime=nvidia --gpus all \
        -v "$PROJECT_DIR/logs":/app/logs \
        -v "$PROJECT_DIR/tools":/tools \
        -e WANDB_MODE=disabled \
        "$IMAGE" \
        uv run python /tools/warmstart_skate.py \
        --walker-ckpt "/app/logs/rsl_rl/k1_walk/$(basename "$walker_run")/$(basename "$walker_ckpt")" \
        --skate-template-ckpt "/app/logs/rsl_rl/k1_skate/walk_warmstart/_template/$(basename "$fresh_run")/model_0.pt" \
        --output "/app/logs/rsl_rl/k1_skate/walk_warmstart/model_0.pt"

    # Copy the template's params/ so rsl_rl can resume (it reads env.yaml / agent.yaml).
    cp -r "$fresh_run/params" "$warmstart_dir/"

    echo ""
    echo "Warm-start ready: $warmstart_dir/model_0.pt"
    echo "Start skate training with:"
    echo "  ./train.sh start"
}

cmd_tensorboard() {
    echo "Starting TensorBoard at http://localhost:6006"
    echo "Press Ctrl+C to stop."
    (cd "$PROJECT_DIR" && uv run --project tools tensorboard --logdir "$LOG_BASE" --port 6006 --bind_all)
}

# ── Internal (called by tmux) ────────────────────────────────────────────────

_train_fresh() {
    echo "═══════════════════════════════════════════════════════════════"
    echo "  K1 Training — $(date)"
    echo "  Experiment: $EXPERIMENT"
    echo "  Task: $TASK_ID"
    echo "  Press Ctrl+C or run './train.sh stop' to stop"
    echo "═══════════════════════════════════════════════════════════════"
    echo ""
    # Optional iteration cap for debug runs: MAX_ITERS=500 ./train.sh start
    local iter_args=()
    if [[ -n "${MAX_ITERS:-}" ]]; then
        iter_args=(--agent.max-iterations "$MAX_ITERS")
        echo "Debug run: max iterations = $MAX_ITERS"
    fi
    local seed_args=()
    if [[ -n "${SKATE_SEED:-}" ]]; then
        seed_args=(--agent.seed "$SKATE_SEED")
        echo "Seed override: $SKATE_SEED"
    fi
    # Stage 2 / curriculum warmstart via env vars: explicitly load weights
    # from a previous skate run's checkpoint into a fresh run dir. Higher
    # priority than the walk_warmstart fallback. New run dir is created
    # under the standard $EXPERIMENT path; the load-run/load-checkpoint
    # only specify where initial weights come from.
    if [[ -n "${SKATE_LOAD_RUN:-}" && -n "${SKATE_LOAD_CHECKPOINT:-}" ]]; then
        echo "Stage-2 warmstart — loading $SKATE_LOAD_CHECKPOINT from $SKATE_LOAD_RUN."
        _docker_run uv run train $TASK_ID \
            --agent.experiment-name "$EXPERIMENT" \
            --agent.resume True \
            --agent.load-run "$SKATE_LOAD_RUN" \
            --agent.load-checkpoint "$SKATE_LOAD_CHECKPOINT" \
            --agent.upload-model False \
            --agent.logger tensorboard \
            "${seed_args[@]}" \
            "${iter_args[@]}"
        return
    fi

    # In skate mode, if a walk_warmstart checkpoint exists, resume from it.
    local warmstart_ckpt="$LOG_BASE/walk_warmstart/model_0.pt"
    if [[ "$MODE" == "skate" && -f "$warmstart_ckpt" ]]; then
        echo "Found walk_warmstart checkpoint — resuming from walker weights."
        _docker_run uv run train $TASK_ID \
            --agent.experiment-name "$EXPERIMENT" \
            --agent.resume True \
            --agent.load-run walk_warmstart \
            --agent.load-checkpoint "model_0.pt" \
            --agent.upload-model False \
            --agent.logger tensorboard \
            "${seed_args[@]}" \
            "${iter_args[@]}"
    else
        _docker_run uv run train $TASK_ID \
            --agent.experiment-name "$EXPERIMENT" \
            --agent.upload-model False \
            --agent.logger tensorboard \
            "${seed_args[@]}" \
            "${iter_args[@]}"
    fi
}

_train_resume() {
    local run_name="$1"
    echo "═══════════════════════════════════════════════════════════════"
    echo "  K1 Skate Training (RESUMED) — $(date)"
    echo "  Experiment: $EXPERIMENT"
    echo "  Run: $run_name"
    echo "  Press Ctrl+C or run './train.sh stop' to stop"
    echo "═══════════════════════════════════════════════════════════════"
    echo ""
    local iter_args=()
    if [[ -n "${MAX_ITERS:-}" ]]; then
        iter_args=(--agent.max-iterations "$MAX_ITERS")
        echo "Resume continuation iterations = $MAX_ITERS"
    fi
    local seed_args=()
    if [[ -n "${SKATE_SEED:-}" ]]; then
        seed_args=(--agent.seed "$SKATE_SEED")
        echo "Seed override: $SKATE_SEED"
    fi
    _docker_run uv run train $TASK_ID \
        --agent.experiment-name "$EXPERIMENT" \
        --agent.resume True \
        --agent.load-run "$run_name" \
        --agent.upload-model False \
        --agent.logger tensorboard \
        "${seed_args[@]}" \
        "${iter_args[@]}"
}

# ── Dispatch ─────────────────────────────────────────────────────────────────

cmd="${1:-help}"
case "$cmd" in
    start)       cmd_start ;;
    resume)      shift; cmd_resume "${1:-}" ;;
    stop)        cmd_stop ;;
    status)      cmd_status ;;
    play)        shift; cmd_play "${1:-}" ;;
    sim2sim)     shift; cmd_sim2sim "$@" ;;
    plot)        cmd_plot ;;
    summary)     shift; cmd_summary "$@" ;;
    compare)     shift; cmd_compare "$@" ;;
    bench-envs)  shift; cmd_bench_envs "$@" ;;
    warmstart)   cmd_warmstart ;;
    tensorboard) cmd_tensorboard ;;
    _train_fresh)  _train_fresh ;;
    _train_resume) _train_resume "$2" ;;
    help|--help|-h)
        head -12 "$0" | tail -10
        ;;
    *)
        echo "Unknown command: $cmd"
        head -12 "$0" | tail -10
        exit 1
        ;;
esac
