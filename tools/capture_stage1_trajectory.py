#!/usr/bin/env python3
"""Capture a reproducible Stage 1 rollout and render publication-ready figures.

The rollout is simulated once and stored as ``rollout_states.npz``.  Every camera
view is then rendered from those exact cached MuJoCo states, so overhead and
oblique figures depict the same motion rather than merely sharing a random seed.

Run through ``tools/stage1_trajectory_figure.sh`` so the project Docker image and
GPU renderer are configured consistently.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import OffscreenRenderer, ViewerConfig


TASK_ID = "Mjlab-Skate-Flat-Booster-K1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    ROOT / "logs" / "rsl_rl" / "k1_skate" / "2026-04-26_17-22-19" / "model_20000.pt"
)
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "stage1_trajectory"

ORANGE = (230, 95, 20, 255)
GREEN = (28, 170, 83, 255)
CHARCOAL = (37, 45, 55, 255)
WHITE = (255, 255, 255, 245)
MUTED = (84, 96, 109, 255)
MAX_TRAJECTORY_RENDER_POINTS = 301


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Stage 1 skate policy once, cache its MuJoCo states, and "
            "render a fixed-camera trajectory figure plus sampled frames."
        )
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--duration", type=float, default=36.0, help="Rollout seconds")
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=6.0,
        help="Seconds between exported individual frames",
    )
    parser.add_argument(
        "--snapshot-spacing",
        type=float,
        default=0.62,
        help="Minimum board-center spacing in metres between composite snapshots",
    )
    parser.add_argument(
        "--max-spatial-snapshots",
        type=int,
        default=18,
        help="Maximum number of spatially separated poses in the main overlay",
    )
    parser.add_argument(
        "--trajectory-smoothing-seconds",
        type=float,
        default=1.0,
        help=(
            "Width in seconds of the centered Hann filter applied only to the "
            "displayed board-center trajectory; 0 disables smoothing"
        ),
    )
    parser.add_argument(
        "--command-speed",
        type=float,
        default=0.4,
        help="Fixed forward command in m/s (inside the 0.2--0.6 training range)",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--view-name", default="overhead")
    parser.add_argument("--azimuth", type=float, default=90.0)
    parser.add_argument(
        "--elevation",
        type=float,
        default=-89.0,
        help="MuJoCo camera elevation in degrees; -89 is near-vertical overhead",
    )
    parser.add_argument("--fovy", type=float, default=42.0)
    parser.add_argument("--width", type=int, default=2400)
    parser.add_argument("--height", type=int, default=1350)
    parser.add_argument(
        "--camera-padding",
        type=float,
        default=1.65,
        help="Multiplier applied to the automatically fitted camera distance",
    )
    parser.add_argument(
        "--force-rollout",
        action="store_true",
        help="Discard a compatible cached rollout and simulate again",
    )
    parser.add_argument(
        "--no-frames",
        action="store_true",
        help="Only create the composite figure, not individual sampled frames",
    )
    parser.add_argument(
        "--continue-after-termination",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable termination resets and always simulate the requested duration",
    )
    parser.add_argument(
        "--keep-failure-terminations",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "For long-horizon evaluation, keep posture/contact failure checks "
            "while removing only time_out and board_out_of_bounds"
        ),
    )
    parser.add_argument(
        "--timeline-strip",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Append contact-qualified time snapshots below the spatial trajectory "
            "overlay; their interval is controlled by --sample-interval"
        ),
    )
    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("--duration must be positive")
    if args.sample_interval <= 0:
        parser.error("--sample-interval must be positive")
    if args.snapshot_spacing <= 0:
        parser.error("--snapshot-spacing must be positive")
    if args.max_spatial_snapshots < 2:
        parser.error("--max-spatial-snapshots must be at least 2")
    if args.trajectory_smoothing_seconds < 0:
        parser.error("--trajectory-smoothing-seconds cannot be negative")
    if args.keep_failure_terminations and not args.continue_after_termination:
        parser.error(
            "--keep-failure-terminations requires --continue-after-termination"
        )
    if args.width < 320 or args.height < 240:
        parser.error("--width/--height are too small for an annotated figure")
    if not -89.9 <= args.elevation <= 89.9:
        parser.error("--elevation must be between -89.9 and 89.9 degrees")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_view_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._")
    return name or "view"


def configure_env(args: argparse.Namespace, *, for_render: bool) -> Any:
    """Return the play config with all experiment controls made explicit."""

    env_cfg = load_env_cfg(TASK_ID, play=True)
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = 1

    twist = env_cfg.commands["twist"]
    if not isinstance(twist, UniformVelocityCommandCfg):
        raise TypeError("Expected the skate task's twist command to be uniform velocity")
    twist.ranges.lin_vel_x = (args.command_speed, args.command_speed)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    twist.resampling_time_range = (args.duration + 60.0, args.duration + 60.0)

    # Remove reset-position jitter.  The seeded push-side choice remains part of
    # the policy's normal play reset and is captured exactly in the state cache.
    reset_cfg = env_cfg.events["reset_skate_scene"]
    reset_cfg.params["board_yaw_range"] = (0.0, 0.0)
    reset_cfg.params["robot_xy_offset_range"] = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
    }
    reset_cfg.params["robot_yaw_delta_range"] = (0.0, 0.0)
    reset_cfg.params["board_init_vel_range"] = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
    }

    if args.continue_after_termination:
        if args.keep_failure_terminations:
            env_cfg.terminations.pop("time_out", None)
            # The 1.4 m arena boundary is useful during training but would reject
            # successful long-distance motion in this stability experiment.
            env_cfg.terminations.pop("board_out_of_bounds", None)
        else:
            env_cfg.terminations = {}

    if for_render:
        env_cfg.viewer.origin_type = ViewerConfig.OriginType.WORLD
        env_cfg.viewer.env_idx = 0
        env_cfg.viewer.max_extra_envs = 0
        env_cfg.viewer.width = args.width
        env_cfg.viewer.height = args.height
        env_cfg.viewer.azimuth = args.azimuth
        env_cfg.viewer.elevation = args.elevation
        env_cfg.viewer.fovy = args.fovy
        env_cfg.viewer.enable_reflections = False
        # Transparent ghost meshes can still cast opaque-looking MuJoCo shadows.
        # Disable them for a clean analytical figure; geometry/state is unchanged.
        env_cfg.viewer.enable_shadows = False
    return env_cfg


def state_from_env(env: ManagerBasedRlEnv) -> dict[str, np.ndarray]:
    robot = env.scene["robot"]
    board = env.scene["transport_roller"]
    board_contact_sensor = env.scene["feet_on_board"]
    if board_contact_sensor.data.found is None:
        raise RuntimeError("feet_on_board sensor does not expose contact state")
    return {
        "qpos": env.sim.data.qpos[0].detach().cpu().numpy().copy(),
        "qvel": env.sim.data.qvel[0].detach().cpu().numpy().copy(),
        "pelvis_xyz": robot.data.root_link_pos_w[0].detach().cpu().numpy().copy(),
        "board_xyz": board.data.root_link_pos_w[0].detach().cpu().numpy().copy(),
        "feet_on_board": (board_contact_sensor.data.found[0] > 0)
        .detach()
        .cpu()
        .numpy()
        .copy(),
        "command": env.command_manager.get_command("twist")[0]
        .detach()
        .cpu()
        .numpy()
        .copy(),
    }


def capture_rollout(
    args: argparse.Namespace, checkpoint_hash: str
) -> tuple[dict[str, np.ndarray], dict[str, Any], ManagerBasedRlEnv]:
    """Simulate one seeded rollout and return its exact MuJoCo states."""

    configure_torch_backends(allow_tf32=False, deterministic=True)
    env_cfg = configure_env(args, for_render=False)
    agent_cfg = load_rl_cfg(TASK_ID)
    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode=None)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)

    runner_cls = load_runner_cls(TASK_ID) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=args.device)
    runner.load(
        str(args.checkpoint),
        load_cfg={"actor": True},
        strict=True,
        map_location=args.device,
    )
    policy = runner.get_inference_policy(device=args.device)

    step_dt = float(raw_env.step_dt)
    requested_steps = max(1, int(round(args.duration / step_dt)))
    records: dict[str, list[np.ndarray]] = {
        "qpos": [],
        "qvel": [],
        "pelvis_xyz": [],
        "board_xyz": [],
        "feet_on_board": [],
        "command": [],
    }

    def append_state() -> None:
        state = state_from_env(raw_env)
        for key, value in state.items():
            records[key].append(value)

    append_state()
    obs = env.get_observations()
    termination_step: int | None = None
    termination_log: dict[str, float] = {}

    print(
        f"[capture] seed={args.seed}, duration={args.duration:.2f}s, "
        f"steps={requested_steps}, command={args.command_speed:.3f}m/s",
        flush=True,
    )
    progress_interval = max(1, requested_steps // 10)
    with torch.inference_mode():
        for step in range(1, requested_steps + 1):
            actions = policy(obs)
            obs, _reward, dones, extras = env.step(actions)
            if bool(dones[0].item()):
                termination_step = step
                termination_log = {
                    str(key): float(value)
                    for key, value in extras.get("log", {}).items()
                    if isinstance(value, (int, float))
                }
                print(f"[capture] termination observed at step {step}; stopping")
                break
            append_state()
            if step % progress_interval == 0 or step == requested_steps:
                print(
                    f"[capture] progress {100.0 * step / requested_steps:5.1f}% "
                    f"({step}/{requested_steps} steps)",
                    flush=True,
                )

    arrays = {key: np.stack(values) for key, values in records.items()}
    arrays["step"] = np.arange(len(arrays["qpos"]), dtype=np.int64)
    arrays["time_s"] = arrays["step"].astype(np.float64) * step_dt

    displacement = arrays["pelvis_xyz"][-1, :2] - arrays["pelvis_xyz"][0, :2]
    path_deltas = np.diff(arrays["pelvis_xyz"][:, :2], axis=0)
    path_length = float(np.linalg.norm(path_deltas, axis=1).sum())
    board_displacement = arrays["board_xyz"][-1, :2] - arrays["board_xyz"][0, :2]
    board_displacements_from_start = (
        arrays["board_xyz"][:, :2] - arrays["board_xyz"][0, :2]
    )
    board_distances_from_start = np.linalg.norm(
        board_displacements_from_start, axis=1
    )
    max_board_distance_idx = int(np.argmax(board_distances_from_start))
    board_path_deltas = np.diff(arrays["board_xyz"][:, :2], axis=0)
    board_path_length = float(np.linalg.norm(board_path_deltas, axis=1).sum())
    any_foot_on_board = arrays["feet_on_board"].any(axis=1)
    both_feet_on_board = arrays["feet_on_board"].all(axis=1)
    metadata: dict[str, Any] = {
        "task_id": TASK_ID,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "seed": args.seed,
        "command_speed_mps": args.command_speed,
        "requested_duration_s": args.duration,
        "actual_duration_s": float(arrays["time_s"][-1]),
        "step_dt_s": step_dt,
        "num_states": int(len(arrays["qpos"])),
        "termination_step": termination_step,
        "termination_log": termination_log,
        "terminations_disabled": bool(
            args.continue_after_termination and not args.keep_failure_terminations
        ),
        "failure_terminations_enabled": bool(args.keep_failure_terminations),
        "termination_mode": (
            "failure_only"
            if args.keep_failure_terminations
            else ("disabled" if args.continue_after_termination else "standard")
        ),
        "robot_position_definition": "robot root link (K1 Trunk), used as pelvis proxy",
        "start_pelvis_xyz_m": arrays["pelvis_xyz"][0].tolist(),
        "end_pelvis_xyz_m": arrays["pelvis_xyz"][-1].tolist(),
        "net_xy_displacement_m": displacement.tolist(),
        "net_xy_distance_m": float(np.linalg.norm(displacement)),
        "xy_path_length_m": path_length,
        "start_board_xyz_m": arrays["board_xyz"][0].tolist(),
        "end_board_xyz_m": arrays["board_xyz"][-1].tolist(),
        "net_board_xy_displacement_m": board_displacement.tolist(),
        "net_board_xy_distance_m": float(np.linalg.norm(board_displacement)),
        "max_board_xy_distance_m": float(
            board_distances_from_start[max_board_distance_idx]
        ),
        "max_board_xy_distance_time_s": float(
            arrays["time_s"][max_board_distance_idx]
        ),
        "max_board_forward_displacement_m": float(
            board_displacements_from_start[:, 0].max()
        ),
        "board_xy_path_length_m": board_path_length,
        "states_with_any_foot_on_board": int(any_foot_on_board.sum()),
        "states_with_both_feet_on_board": int(both_feet_on_board.sum()),
        "any_foot_on_board_rate": float(any_foot_on_board.mean()),
        "final_any_foot_on_board": bool(any_foot_on_board[-1]),
        "snapshot_contact_rule": "at least one foot has measured board contact",
        "reproducibility_note": (
            "Camera variants are exact because they replay this cached state array. "
            "The initial simulation is seeded, but MuJoCo Warp does not guarantee "
            "bitwise determinism across all software/hardware versions."
        ),
    }
    return arrays, metadata, raw_env


def cache_is_compatible(
    cache_path: Path,
    metadata_path: Path,
    args: argparse.Namespace,
    checkpoint_hash: str,
) -> bool:
    if args.force_rollout or not cache_path.is_file() or not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    checks = (
        metadata.get("checkpoint_sha256") == checkpoint_hash,
        metadata.get("seed") == args.seed,
        math.isclose(
            float(metadata.get("command_speed_mps", math.nan)),
            args.command_speed,
            abs_tol=1e-12,
        ),
        math.isclose(
            float(metadata.get("requested_duration_s", math.nan)),
            args.duration,
            abs_tol=1e-12,
        ),
        bool(metadata.get("terminations_disabled", False))
        == bool(args.continue_after_termination and not args.keep_failure_terminations),
        bool(metadata.get("failure_terminations_enabled", False))
        == bool(args.keep_failure_terminations),
    )
    return all(checks)


def save_rollout(
    arrays: dict[str, np.ndarray],
    metadata: dict[str, Any],
    cache_path: Path,
    metadata_path: Path,
    csv_path: Path,
) -> None:
    np.savez_compressed(cache_path, **arrays)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    fieldnames = [
        "step",
        "time_s",
        "pelvis_x_m",
        "pelvis_y_m",
        "pelvis_z_m",
        "board_x_m",
        "board_y_m",
        "board_z_m",
        "command_vx_mps",
        "command_vy_mps",
        "command_yaw_rps",
        "left_foot_on_board",
        "right_foot_on_board",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for idx in range(len(arrays["step"])):
            writer.writerow(
                {
                    "step": int(arrays["step"][idx]),
                    "time_s": f'{arrays["time_s"][idx]:.6f}',
                    "pelvis_x_m": f'{arrays["pelvis_xyz"][idx, 0]:.9f}',
                    "pelvis_y_m": f'{arrays["pelvis_xyz"][idx, 1]:.9f}',
                    "pelvis_z_m": f'{arrays["pelvis_xyz"][idx, 2]:.9f}',
                    "board_x_m": f'{arrays["board_xyz"][idx, 0]:.9f}',
                    "board_y_m": f'{arrays["board_xyz"][idx, 1]:.9f}',
                    "board_z_m": f'{arrays["board_xyz"][idx, 2]:.9f}',
                    "command_vx_mps": f'{arrays["command"][idx, 0]:.9f}',
                    "command_vy_mps": f'{arrays["command"][idx, 1]:.9f}',
                    "command_yaw_rps": f'{arrays["command"][idx, 2]:.9f}',
                    "left_foot_on_board": int(arrays["feet_on_board"][idx, 0]),
                    "right_foot_on_board": int(arrays["feet_on_board"][idx, 1]),
                }
            )


def load_rollout(
    cache_path: Path, metadata_path: Path
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(cache_path) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return arrays, metadata


def choose_time_indices(
    time_s: np.ndarray, interval_s: float, eligible: np.ndarray
) -> np.ndarray:
    """Choose evenly spaced exported frames satisfying the contact rule."""

    eligible_indices = np.flatnonzero(eligible)
    if len(eligible_indices) < 2:
        raise RuntimeError(
            "Fewer than two states have foot-board contact; cannot make an "
            "on-board start/end sequence."
        )
    eligible_times = time_s[eligible_indices]
    targets = np.arange(
        float(eligible_times[0]),
        float(eligible_times[-1]) + interval_s * 0.5,
        interval_s,
    )
    indices = [
        int(eligible_indices[np.argmin(np.abs(eligible_times - target))])
        for target in targets
    ]
    indices.extend([int(eligible_indices[0]), int(eligible_indices[-1])])
    return np.asarray(sorted(set(indices)), dtype=np.int64)


def choose_spatial_snapshot_indices(
    board_xyz: np.ndarray,
    eligible: np.ndarray,
    spacing_m: float,
    max_count: int,
) -> np.ndarray:
    """Choose readable, spatially separated board/robot snapshots.

    A conservative policy can remain nearly stationary for many seconds.  Time-only
    sampling would stack those poses on top of one another and imply more visible
    states than the figure can actually distinguish.  This selector keeps the first
    and final eligible states while requiring meaningful XY separation in between.
    """

    eligible_indices = np.flatnonzero(eligible)
    if len(eligible_indices) < 2:
        raise RuntimeError(
            "Fewer than two states have foot-board contact; cannot make an "
            "on-board start/end sequence."
        )

    first_idx = int(eligible_indices[0])
    final_idx = int(eligible_indices[-1])
    selected = [first_idx]
    for state_idx in eligible_indices[1:-1]:
        candidate_xy = board_xyz[int(state_idx), :2]
        distance_to_selected = min(
            np.linalg.norm(candidate_xy - board_xyz[chosen_idx, :2])
            for chosen_idx in selected
        )
        distance_to_final = np.linalg.norm(
            candidate_xy - board_xyz[final_idx, :2]
        )
        if distance_to_selected >= spacing_m and distance_to_final >= spacing_m:
            selected.append(int(state_idx))

    if final_idx != selected[-1]:
        selected.append(final_idx)
    selected_array = np.asarray(sorted(set(selected)), dtype=np.int64)
    if len(selected_array) > max_count:
        positions = np.rint(
            np.linspace(0, len(selected_array) - 1, max_count)
        ).astype(np.int64)
        selected_array = selected_array[np.unique(positions)]
    return selected_array


def fit_camera(
    cfg: ViewerConfig, pelvis_xyz: np.ndarray, args: argparse.Namespace
) -> dict[str, Any]:
    points = pelvis_xyz.copy()
    center = 0.5 * (points.min(axis=0) + points.max(axis=0))
    center[2] = max(0.35, float(np.median(points[:, 2]) * 0.55))

    half_fov = math.radians(args.fovy) / 2.0
    if abs(args.elevation) >= 75.0:
        # For a top-down view, fit the path independently to the horizontal and
        # vertical fields of view.  This is much tighter than a bounding sphere,
        # especially for long, nearly straight trajectories on a 16:9 canvas.
        azimuth = math.radians(args.azimuth)
        screen_x = np.array([math.sin(azimuth), -math.cos(azimuth)])
        screen_y = np.array([math.cos(azimuth), math.sin(azimuth)])
        centered_xy = points[:, :2] - center[:2]
        projected_x = centered_xy @ screen_x
        projected_y = centered_xy @ screen_y
        subject_half_width = 0.72
        half_width = float(np.abs(projected_x).max()) + subject_half_width
        half_height = float(np.abs(projected_y).max()) + subject_half_width
        tan_v = max(math.tan(half_fov), 1e-6)
        tan_h = tan_v * (args.width / args.height)
        distance = args.camera_padding * max(half_width / tan_h, half_height / tan_v)
        distance = max(2.45, distance)
    else:
        # A bounding sphere remains robust for arbitrary oblique views.
        radius = float(np.linalg.norm(points - center, axis=1).max()) + 0.72
        distance = args.camera_padding * radius / max(math.sin(half_fov), 1e-6)
        distance = max(2.8, distance)

    cfg.lookat = tuple(float(value) for value in center)
    cfg.distance = float(distance)
    return {
        "lookat_xyz_m": [float(value) for value in center],
        "distance_m": float(distance),
        "azimuth_deg": float(args.azimuth),
        "elevation_deg": float(args.elevation),
        "vertical_fov_deg": float(args.fovy),
        "width_px": int(args.width),
        "height_px": int(args.height),
        "static_camera": True,
    }


def smooth_display_trajectory(
    trajectory: np.ndarray, *, step_dt_s: float, window_s: float
) -> np.ndarray:
    """Smooth displayed XY coordinates without changing cached measurements."""

    smoothed = trajectory.copy()
    if window_s <= 0.0 or len(smoothed) < 3:
        return smoothed

    window_samples = max(3, int(round(window_s / step_dt_s)))
    if window_samples % 2 == 0:
        window_samples += 1
    window_samples = min(window_samples, len(smoothed) | 1)
    if window_samples > len(smoothed):
        window_samples -= 2
    if window_samples < 3:
        return smoothed

    kernel = np.hanning(window_samples)
    kernel /= kernel.sum()
    pad = window_samples // 2
    for axis in (0, 1):
        padded = np.pad(smoothed[:, axis], (pad, pad), mode="edge")
        smoothed[:, axis] = np.convolve(padded, kernel, mode="valid")

    # Preserve the exact measured start and end positions used by the marker
    # and by the displacement annotations.
    smoothed[0, :2] = trajectory[0, :2]
    smoothed[-1, :2] = trajectory[-1, :2]
    return smoothed


def set_sim_state(
    env: ManagerBasedRlEnv, qpos: np.ndarray, qvel: np.ndarray
) -> None:
    qpos_tensor = torch.as_tensor(qpos, dtype=env.sim.data.qpos.dtype, device=env.device)
    qvel_tensor = torch.as_tensor(qvel, dtype=env.sim.data.qvel.dtype, device=env.device)
    env.sim.data.qpos[0] = qpos_tensor
    env.sim.data.qvel[0] = qvel_tensor
    env.sim.forward()


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for name in names:
        path = Path(name)
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def add_frame_label(image: np.ndarray, time_s: float, step: int) -> Image.Image:
    canvas = Image.fromarray(image).convert("RGBA")
    draw = ImageDraw.Draw(canvas, "RGBA")
    margin = max(20, canvas.width // 80)
    text = f"t = {time_s:.2f} s   |   step {step}"
    label_font = font(max(22, canvas.width // 75), bold=True)
    box = draw.textbbox((0, 0), text, font=label_font)
    box_w = box[2] - box[0] + 2 * margin
    box_h = box[3] - box[1] + margin
    draw.rounded_rectangle(
        (margin, margin, margin + box_w, margin + box_h),
        radius=12,
        fill=(255, 255, 255, 225),
        outline=(60, 68, 76, 170),
        width=2,
    )
    draw.text(
        (2 * margin, margin + margin // 3),
        text,
        font=label_font,
        fill=CHARCOAL,
    )
    return canvas.convert("RGB")


def annotate_composite(
    image: np.ndarray,
    args: argparse.Namespace,
    metadata: dict[str, Any],
    sample_count: int,
) -> Image.Image:
    canvas = Image.fromarray(image).convert("RGBA")
    draw = ImageDraw.Draw(canvas, "RGBA")
    scale = max(1.0, canvas.width / 2400.0)
    margin = int(42 * scale)
    title_font = font(int(44 * scale), bold=True)
    subtitle_font = font(int(30 * scale))
    legend_font = font(int(28 * scale))
    small_font = font(int(27 * scale))

    title = "Stage 1 policy displacement sequence"
    termination_mode = metadata.get("termination_mode", "standard")
    if termination_mode == "failure_only":
        run_kind = "extended stability run (failure checks active)"
    elif metadata.get("terminations_disabled", False):
        run_kind = "extended rollout (termination checks disabled)"
    else:
        run_kind = "standard episode"
    seed_selection = metadata.get("seed_selection")
    selection_text = ""
    if isinstance(seed_selection, dict):
        tested_seeds = seed_selection.get("tested_seeds", [])
        if isinstance(tested_seeds, list) and tested_seeds:
            selection_text = f" | best contact-valid displacement of {len(tested_seeds)} seeds"
    subtitle = (
        f"Fixed {args.view_name} camera | spatial overlay | {run_kind} | "
        f"seed {args.seed}{selection_text} | command {args.command_speed:.2f} m/s"
    )
    title_box = draw.textbbox((0, 0), title, font=title_font)
    sub_box = draw.textbbox((0, 0), subtitle, font=subtitle_font)
    panel_w = max(title_box[2], sub_box[2]) + int(40 * scale)
    panel_h = int(128 * scale)
    draw.rounded_rectangle(
        (margin, margin, margin + panel_w, margin + panel_h),
        radius=int(14 * scale),
        fill=WHITE,
        outline=(72, 80, 88, 120),
        width=max(1, int(2 * scale)),
    )
    draw.text(
        (margin + int(20 * scale), margin + int(12 * scale)),
        title,
        font=title_font,
        fill=CHARCOAL,
    )
    draw.text(
        (margin + int(20 * scale), margin + int(76 * scale)),
        subtitle,
        font=subtitle_font,
        fill=MUTED,
    )

    entries = [
        ("circle", GREEN, "Starting position"),
        ("line", ORANGE, "Board-center trajectory"),
        ("ghost", (100, 110, 120, 150), f"Robot + board snapshots (n={sample_count})"),
    ]
    legend_w = int(430 * scale)
    legend_h = int(172 * scale)
    legend_x = canvas.width - margin - legend_w
    legend_y = margin
    draw.rounded_rectangle(
        (legend_x, legend_y, legend_x + legend_w, legend_y + legend_h),
        radius=int(14 * scale),
        fill=WHITE,
        outline=(72, 80, 88, 120),
        width=max(1, int(2 * scale)),
    )
    for row, (kind, color, label) in enumerate(entries):
        cy = legend_y + int((39 + row * 46) * scale)
        x0 = legend_x + int(26 * scale)
        if kind == "circle":
            radius = int(9 * scale)
            draw.ellipse((x0 - radius, cy - radius, x0 + radius, cy + radius), fill=color)
        elif kind == "line":
            draw.line((x0 - int(12 * scale), cy, x0 + int(12 * scale), cy), fill=color, width=max(3, int(5 * scale)))
        else:
            draw.rectangle(
                (x0 - int(10 * scale), cy - int(8 * scale), x0 + int(10 * scale), cy + int(8 * scale)),
                fill=color,
                outline=(70, 78, 86, 180),
            )
        draw.text(
            (x0 + int(28 * scale), cy - int(17 * scale)),
            label,
            font=legend_font,
            fill=CHARCOAL,
        )

    distance = float(metadata["net_board_xy_distance_m"])
    path_length = float(metadata["board_xy_path_length_m"])
    duration = float(metadata["actual_duration_s"])
    note = (
        f"Board XY displacement: {distance:.2f} m   |   board path length: {path_length:.2f} m   |   "
        f"duration: {duration:.2f} s   |   each snapshot has measured foot-board contact"
    )
    note_box = draw.textbbox((0, 0), note, font=small_font)
    note_w = note_box[2] - note_box[0] + int(36 * scale)
    note_h = int(64 * scale)
    note_x = margin
    note_y = canvas.height - margin - note_h
    draw.rounded_rectangle(
        (note_x, note_y, note_x + note_w, note_y + note_h),
        radius=int(12 * scale),
        fill=WHITE,
        outline=(72, 80, 88, 100),
        width=max(1, int(2 * scale)),
    )
    draw.text(
        (note_x + int(18 * scale), note_y + int(16 * scale)),
        note,
        font=small_font,
        fill=CHARCOAL,
    )
    return canvas.convert("RGB")


def append_timeline_strip(
    composite: Image.Image,
    frames: list[tuple[Image.Image, float]],
    metadata: dict[str, Any],
) -> Image.Image:
    """Append non-overlapping small multiples for contact-qualified time samples."""

    if not frames:
        return composite

    scale = max(1.0, composite.width / 2400.0)
    margin = int(42 * scale)
    gap = int(12 * scale)
    header_h = int(82 * scale)
    label_h = int(42 * scale)
    panel_w = (composite.width - 2 * margin - gap * (len(frames) - 1)) // len(frames)
    panel_h = max(1, int(round(panel_w * composite.height / composite.width)))
    strip_h = header_h + panel_h + label_h + int(28 * scale)
    canvas = Image.new("RGB", (composite.width, composite.height + strip_h), (245, 247, 249))
    canvas.paste(composite, (0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    title_font = font(int(31 * scale), bold=True)
    label_font = font(int(27 * scale), bold=True)
    note_font = font(int(23 * scale))
    y0 = composite.height

    draw.text(
        (margin, y0 + int(14 * scale)),
        f"Temporal snapshots (n={len(frames)}; fixed-camera crop; nearest measured foot-board contact state)",
        font=title_font,
        fill=CHARCOAL,
    )
    if metadata.get("terminations_disabled", False):
        draw.text(
            (margin, y0 + int(50 * scale)),
            "Extended diagnostic rollout: task termination checks disabled; no resets or pose repositioning.",
            font=note_font,
            fill=MUTED,
        )

    panel_y = y0 + header_h
    for ordinal, (frame, time_s) in enumerate(frames):
        x = margin + ordinal * (panel_w + gap)
        # Use one identical central crop for every timestamp.  This magnifies the
        # robot without panning the camera or altering relative pose/board scale.
        crop_fraction = 0.60
        crop_w = int(frame.width * crop_fraction)
        crop_h = int(frame.height * crop_fraction)
        crop_left = (frame.width - crop_w) // 2
        crop_top = (frame.height - crop_h) // 2
        fixed_crop = frame.crop(
            (crop_left, crop_top, crop_left + crop_w, crop_top + crop_h)
        )
        thumb = fixed_crop.resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        canvas.paste(thumb, (x, panel_y))
        draw.rectangle(
            (x, panel_y, x + panel_w - 1, panel_y + panel_h - 1),
            outline=(72, 80, 88, 180),
            width=max(1, int(2 * scale)),
        )
        label = f"t = {time_s:.2f} s"
        label_box = draw.textbbox((0, 0), label, font=label_font)
        label_x = x + (panel_w - (label_box[2] - label_box[0])) // 2
        draw.text(
            (label_x, panel_y + panel_h + int(8 * scale)),
            label,
            font=label_font,
            fill=CHARCOAL,
        )
    return canvas


def render_outputs(
    args: argparse.Namespace,
    arrays: dict[str, np.ndarray],
    metadata: dict[str, Any],
    raw_env: ManagerBasedRlEnv | None,
) -> dict[str, Any]:
    """Render the cached rollout from one fixed camera."""

    if raw_env is None:
        env_cfg = configure_env(args, for_render=True)
        raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode=None)
        raw_env.reset(seed=args.seed)
    else:
        render_cfg = configure_env(args, for_render=True).viewer
        raw_env.cfg.viewer = render_cfg

    camera_metadata = fit_camera(raw_env.cfg.viewer, arrays["pelvis_xyz"], args)
    renderer = OffscreenRenderer(raw_env.sim.mj_model, raw_env.cfg.viewer, raw_env.scene)
    renderer.initialize()
    view_name = safe_view_name(args.view_name)
    contact_eligible = arrays["feet_on_board"].any(axis=1)
    frame_indices = choose_time_indices(
        arrays["time_s"], args.sample_interval, contact_eligible
    )
    snapshot_indices = choose_spatial_snapshot_indices(
        arrays["board_xyz"],
        contact_eligible,
        args.snapshot_spacing,
        args.max_spatial_snapshots,
    )

    frames_dir = args.output_dir / f"frames_{view_name}"
    timeline_frames: list[tuple[Image.Image, float]] = []
    if not args.no_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)
        for stale_frame in frames_dir.glob("frame_*.png"):
            stale_frame.unlink()
        print(f"[render] exporting {len(frame_indices)} contact-qualified frames")
    if not args.no_frames or args.timeline_strip:
        for ordinal, state_idx in enumerate(frame_indices):
            set_sim_state(raw_env, arrays["qpos"][state_idx], arrays["qvel"][state_idx])
            renderer.update(raw_env.sim.data)
            raw_frame = Image.fromarray(renderer.render()).convert("RGB")
            time_s = float(arrays["time_s"][state_idx])
            if args.timeline_strip:
                timeline_frames.append((raw_frame.copy(), time_s))
            if not args.no_frames:
                frame = add_frame_label(
                    np.asarray(raw_frame),
                    time_s,
                    int(arrays["step"][state_idx]),
                )
                frame.save(
                    frames_dir / f"frame_{ordinal:03d}_t{time_s:06.2f}s.png",
                    dpi=(300, 300),
                )

    final_idx = int(snapshot_indices[-1])
    set_sim_state(raw_env, arrays["qpos"][final_idx], arrays["qvel"][final_idx])
    model = raw_env.sim.mj_model
    robot_geom_mask = np.zeros(model.ngeom, dtype=bool)
    board_geom_mask = np.zeros(model.ngeom, dtype=bool)
    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        robot_geom_mask[geom_id] = body_name.startswith("robot/")
        board_geom_mask[geom_id] = body_name.startswith("transport_roller/")

    def add_trajectory_scene(visualizer) -> None:
        original_rgba = model.geom_rgba.copy()
        try:
            ghost_indices = [int(index) for index in snapshot_indices[:-1]]
            for order, state_idx in enumerate(ghost_indices):
                fraction = order / max(1, len(ghost_indices) - 1)
                alpha = 0.12 + 0.16 * fraction
                if order == 0:
                    alpha = 0.58
                model.geom_rgba[:, 3] = 0.0
                model.geom_rgba[robot_geom_mask, 3] = (
                    original_rgba[robot_geom_mask, 3] * alpha
                )
                model.geom_rgba[board_geom_mask, 3] = (
                    original_rgba[board_geom_mask, 3] * min(0.72, alpha * 1.45)
                )
                visualizer.add_ghost_mesh(
                    arrays["qpos"][state_idx],
                    model,
                    alpha=alpha,
                    label=f"t={arrays['time_s'][state_idx]:.2f}s",
                )
        finally:
            model.geom_rgba[:] = original_rgba

        # Track the board center and raise the path just above the deck so the
        # markers are visibly attached to the skateboard rather than the torso.
        full_trajectory = arrays["board_xyz"][
            int(snapshot_indices[0]) : int(snapshot_indices[-1]) + 1
        ].copy()
        full_trajectory = smooth_display_trajectory(
            full_trajectory,
            step_dt_s=float(metadata["step_dt_s"]),
            window_s=float(args.trajectory_smoothing_seconds),
        )
        # Keep every recorded state in the cache/CSV, but bound the number of
        # MuJoCo cylinders used to draw very long trajectories.
        if len(full_trajectory) > MAX_TRAJECTORY_RENDER_POINTS:
            render_offsets = np.rint(
                np.linspace(
                    0,
                    len(full_trajectory) - 1,
                    MAX_TRAJECTORY_RENDER_POINTS,
                )
            ).astype(np.int64)
            trajectory = full_trajectory[np.unique(render_offsets)]
        else:
            trajectory = full_trajectory
        trajectory[:, 2] += 0.13
        line_radius = max(0.012, 0.0025 * float(raw_env.cfg.viewer.distance))
        for start, end in zip(trajectory[:-1], trajectory[1:], strict=False):
            visualizer.add_cylinder(
                start,
                end,
                radius=line_radius,
                color=tuple(channel / 255.0 for channel in ORANGE),
            )
        # Use a fixed physical radius across camera views.  Scaling this by the
        # fitted camera distance made the oblique marker physically larger than
        # the overhead marker and weakened cross-view comparability.
        marker_radius = 0.045
        visualizer.add_sphere(
            trajectory[0],
            radius=marker_radius,
            color=tuple(channel / 255.0 for channel in GREEN),
        )

    renderer.update(raw_env.sim.data, debug_vis_callback=add_trajectory_scene)
    composite = annotate_composite(
        renderer.render(), args, metadata, len(snapshot_indices)
    )
    if args.timeline_strip:
        composite = append_timeline_strip(composite, timeline_frames, metadata)
    png_path = args.output_dir / f"trajectory_{view_name}.png"
    pdf_path = args.output_dir / f"trajectory_{view_name}.pdf"
    composite.save(png_path, dpi=(300, 300))
    composite.save(pdf_path, "PDF", resolution=300.0)
    renderer.close()

    camera_metadata.update(
        {
            "view_name": view_name,
            "frame_interval_s": float(args.sample_interval),
            "frame_indices": frame_indices.tolist(),
            "snapshot_spacing_m": float(args.snapshot_spacing),
            "max_spatial_snapshots": int(args.max_spatial_snapshots),
            "snapshot_indices": snapshot_indices.tolist(),
            "snapshot_contact_rule": "at least one foot has measured board contact",
            "snapshot_left_foot_on_board": arrays["feet_on_board"][
                snapshot_indices, 0
            ]
            .astype(int)
            .tolist(),
            "snapshot_right_foot_on_board": arrays["feet_on_board"][
                snapshot_indices, 1
            ]
            .astype(int)
            .tolist(),
            "timeline_strip": bool(args.timeline_strip),
            "timeline_indices": frame_indices.tolist() if args.timeline_strip else [],
            "timeline_times_s": (
                arrays["time_s"][frame_indices].astype(float).tolist()
                if args.timeline_strip
                else []
            ),
            "seed_selection": metadata.get("seed_selection"),
            "trajectory_recorded_points": int(
                snapshot_indices[-1] - snapshot_indices[0] + 1
            ),
            "trajectory_render_points": int(
                min(
                    MAX_TRAJECTORY_RENDER_POINTS,
                    snapshot_indices[-1] - snapshot_indices[0] + 1,
                )
            ),
            "trajectory_smoothing_method": "centered Hann filter on displayed XY",
            "trajectory_smoothing_seconds": float(
                args.trajectory_smoothing_seconds
            ),
            "composite_png": str(png_path),
            "composite_pdf": str(pdf_path),
            "frames_dir": None if args.no_frames else str(frames_dir),
        }
    )
    return camera_metadata


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = sha256_file(args.checkpoint)
    cache_path = args.output_dir / "rollout_states.npz"
    metadata_path = args.output_dir / "rollout_metadata.json"
    csv_path = args.output_dir / "trajectory.csv"
    raw_env: ManagerBasedRlEnv | None = None

    # Importing tasks populates the task registry.
    import mjlab.tasks  # noqa: F401

    if cache_is_compatible(cache_path, metadata_path, args, checkpoint_hash):
        print(f"[cache] reusing exact rollout states from {cache_path}")
        arrays, metadata = load_rollout(cache_path, metadata_path)
    else:
        arrays, metadata, raw_env = capture_rollout(args, checkpoint_hash)
        save_rollout(arrays, metadata, cache_path, metadata_path, csv_path)
        print(f"[capture] wrote {cache_path}")
        print(f"[capture] wrote {csv_path}")

    camera_metadata = render_outputs(args, arrays, metadata, raw_env)
    camera_path = args.output_dir / f"camera_{safe_view_name(args.view_name)}.json"
    camera_path.write_text(
        json.dumps(camera_metadata, indent=2) + "\n", encoding="utf-8"
    )

    if raw_env is not None:
        raw_env.close()

    print(f"[done] {camera_metadata['composite_png']}")
    print(f"[done] {camera_metadata['composite_pdf']}")
    print(f"[done] {camera_path}")


if __name__ == "__main__":
    main()
