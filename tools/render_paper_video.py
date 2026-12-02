#!/usr/bin/env python3
"""Render a paper video from cached simulation states, without rerunning physics.

Only presentation (camera, lighting, floor, and annotations) is changed. The
robot and board joint configurations are copied verbatim from the state cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "results/stage1_trajectory_360s"
DEFAULT_OUTPUT = ROOT / "outputs/rollout_video"


def build_model(width: int, height: int) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(ROOT / "mjlab/src/mjlab/scene/scene.xml"))
    paths = (
        ("robot/", "robots/booster_k1/xmls/k1.xml"),
        ("transport_roller/", "objects/transport_roller/xmls/transport_roller.xml"),
    )
    for prefix, relative in paths:
        child = mujoco.MjSpec.from_file(str(ROOT / "mjlab/src/mjlab/asset_zoo" / relative))
        for key in list(child.keys):
            child.delete(key)
        spec.attach(child, prefix=prefix, frame=spec.worldbody.add_frame())
    spec.worldbody.add_light(
        name="key", pos=[3, 4, 5], dir=[-0.4, -0.5, -1],
        diffuse=[0.55, 0.55, 0.55], ambient=[0.12, 0.12, 0.12],
        specular=[0.1, 0.1, 0.1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    spec.worldbody.add_light(
        name="fill", pos=[-2, -3, 4], dir=[0.3, 0.4, -1],
        diffuse=[0.25, 0.25, 0.25], ambient=[0.05, 0.05, 0.05],
        specular=[0, 0, 0], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False,
    )
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        width=512, height=3072, rgb1=[0.30, 0.34, 0.39], rgb2=[0.10, 0.11, 0.13],
    )
    spec.add_texture(
        name="floor-grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        width=1024, height=1024,
        rgb1=[0.36, 0.39, 0.43], rgb2=[0.31, 0.34, 0.38],
    )
    material = spec.add_material(name="floor", texrepeat=[1, 1], reflectance=0.08)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor-grid"
    spec.worldbody.add_geom(
        name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.1], material="floor", rgba=[1, 1, 1, 1],
    )
    model = spec.compile()
    # K1 duplicates its visual meshes as group-0 collision geoms; drawing both
    # z-fights. The board's only geoms are group 0, so keep those visible.
    for g in range(model.ngeom):
        body = model.body(model.geom_bodyid[g]).name
        if model.geom_group[g] == 0 and body.startswith("robot/"):
            model.geom_rgba[g, 3] = 0
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    model.vis.global_.fovy = 32
    model.vis.quality.shadowsize = 4096
    model.vis.quality.offsamples = 8
    model.vis.headlight.ambient[:] = 0.3
    model.vis.headlight.diffuse[:] = 0.35
    model.vis.headlight.specular[:] = 0
    model.stat.extent = 4
    return model


def set_state(model, data, arrays, index):
    data.qpos[:] = arrays["qpos"][index]
    data.qvel[:] = arrays["qvel"][index]
    data.time = float(arrays["time_s"][index])
    mujoco.mj_forward(model, data)


def smoothed_track(board_xyz: np.ndarray, window: int = 51) -> np.ndarray:
    """Centred moving average so the camera glides instead of jerking per stroke."""
    pad = window // 2
    padded = np.pad(board_xyz, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window) / window
    return np.stack([np.convolve(padded[:, k], kernel, "valid") for k in range(3)], 1)


def camera_for(view: str, target: np.ndarray, push_y: float) -> mujoco.MjvCamera:
    # The pushing foot is on the +push_y side of the board; MuJoCo places the
    # camera at lookat - distance * (cos az, sin az, ...), so az < 0 puts the
    # camera on +y when push_y = +1.
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if view == "front":
        cam.lookat[:] = [target[0], target[1] + push_y * 0.05, 0.46]
        cam.azimuth = -125 * push_y
        cam.elevation = -12
        cam.distance = 2.3
    elif view == "side":
        cam.lookat[:] = [target[0], target[1], 0.42]
        cam.azimuth = -90 * push_y
        cam.elevation = -5
        cam.distance = 2.05
    elif view == "rear":
        cam.lookat[:] = [target[0], target[1] + push_y * 0.1, 0.42]
        cam.azimuth = -45 * push_y
        cam.elevation = -14
        cam.distance = 2.1
    else:
        raise ValueError(view)
    return cam


# The recorded rollout pushes for ~3 s, then stalls (board stays near 2.1 m
# for the rest of the 360 s), so the video is an excerpt of the push only.
PUSH_END_S = 3.2

# Each segment: (view, description for metadata, start_s, end_s, playback speed).
SEGMENTS = (
    ("front", "front three-quarter, pushing side", 0.0, PUSH_END_S, 0.25),
    ("side", "side view, pushing side", 0.0, PUSH_END_S, 0.25),
    ("rear", "rear three-quarter, pushing side", 0.0, PUSH_END_S, 0.25),
)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cache_file = args.cache / "rollout_states.npz"
    arrays = dict(np.load(cache_file))
    metadata = json.loads((args.cache / "rollout_metadata.json").read_text())
    model = build_model(args.width, args.height)
    if (model.nq, model.nv) != (arrays["qpos"].shape[1], arrays["qvel"].shape[1]):
        raise ValueError("Model and cached state dimensions differ")
    data = mujoco.MjData(model)
    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot/Trunk")
    board = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                             "transport_roller/transport_roller")
    max_pose_error = 0.0
    for i in (0, 1, 100, 500, 1000):
        set_state(model, data, arrays, i)
        for name, body in (("pelvis_xyz", pelvis), ("board_xyz", board)):
            error = float(np.max(np.abs(data.xpos[body] - arrays[name][i])))
            max_pose_error = max(max_pose_error, error)
    if max_pose_error > 1e-5:
        raise ValueError(f"Replay root poses do not match recording: {max_pose_error}")
    push_y = 1 if arrays["pelvis_xyz"][0, 1] > arrays["board_xyz"][0, 1] else -1
    dt = float(metadata["step_dt_s"])
    track = smoothed_track((arrays["board_xyz"] + arrays["pelvis_xyz"]) / 2)
    option = mujoco.MjvOption()
    option.sitegroup[:] = 0

    def frame_at(renderer, view, label, t, speed):
        i = min(round(t / dt), len(arrays["qpos"]) - 1)
        set_state(model, data, arrays, i)
        renderer.update_scene(data, camera=camera_for(view, track[i], push_y),
                              scene_option=option)
        return renderer.render()

    with mujoco.Renderer(model, height=args.height, width=args.width) as renderer:
        if args.preview:
            tw, th = 640, 360
            sheet = Image.new("RGB", (tw * 3, th * len(SEGMENTS)), "white")
            for row, (view, label, *_ , speed) in enumerate(SEGMENTS):
                for col, t in enumerate((0.8, 1.8, 2.8)):
                    frame = Image.fromarray(frame_at(renderer, view, label, t, speed))
                    frame.save(args.output / f"preview_{view}_{col}.png")
                    sheet.paste(frame.resize((tw, th)), (col * tw, row * th))
            sheet.save(args.output / "camera_contact_sheet.jpg")
            print("Preview ready; maximum root-pose error:", max_pose_error, flush=True)
            return
        path = args.output / "k1_skate_paper_video_1080p.mp4"
        writer = imageio.get_writer(
            str(path), fps=args.fps, codec="libx264", pixelformat="yuv420p",
            macro_block_size=2, ffmpeg_log_level="error",
            output_params=["-crf", "20", "-preset", "slow", "-movflags", "+faststart"],
        )
        try:
            for view, label, start, end, speed in SEGMENTS:
                nframes = round((end - start) / speed * args.fps)
                for f in range(nframes):
                    t = start + f * speed / args.fps
                    writer.append_data(frame_at(renderer, view, label, t, speed))
                    if f % (5 * args.fps) == 0:
                        print(f"{view}: {f}/{nframes} frames", flush=True)
        finally:
            writer.close()
        provenance = {
            "source_cache": str(cache_file),
            "source_cache_sha256": hashlib.sha256(cache_file.read_bytes()).hexdigest(),
            "source_metadata": metadata,
            "segments": [
                {"view": v, "description": l, "simulation_interval_s": [a, b], "playback_speed": s}
                for v, l, a, b, s in SEGMENTS
            ],
            "fps": args.fps, "resolution": [args.width, args.height],
            "video": str(path), "max_root_pose_error_m": max_pose_error,
            "camera": "Follows a 1 s centred moving average of the midpoint between recorded trunk and board positions.",
            "motion": "Verbatim cached joint states; no new physics simulation, pose interpolation, or motion editing.",
            "excerpt": "Only the first 3.2 s are shown: in this rollout the board travels ~2.1 m in 3 s, then makes almost no progress (~2.7 m after 360 s) despite the constant 0.4 m/s command. No on-screen text: timestamps and the slow-motion factor are not drawn. At 0.25x each 50 Hz recorded state is held for 4 output frames (no interpolation).",
            "scope": "This is the saved July rollout, not a recovered 3-D reconstruction of the uploaded screen recording.",
            "evaluation": "Play configuration: actor observation corruption disabled; fixed command 0.4 m/s; reset jitter removed; time-out and arena-boundary termination disabled; posture/contact failure checks active.",
        }
        (args.output / "render_metadata.json").write_text(json.dumps(provenance, indent=2)+"\n")
        print("Video ready:", path, flush=True)


if __name__ == "__main__":
    main()
