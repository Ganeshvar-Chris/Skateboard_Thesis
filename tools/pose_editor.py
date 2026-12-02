"""Interactive pose editor for K1 skateboard spawn position.

Loads K1 + transport roller, opens MuJoCo's native interactive viewer.
Drag joints with Ctrl+click to sculpt the ideal push-stance spawn pose.
Press S to print and save joint angles.

Controls in the viewer:
    Ctrl + left-click + drag   Move a body
    Ctrl + right-click + drag  Rotate a body
    S                          Print + save current leg angles to pose.npy
    R                          Reset to the built-in push-stance defaults
    Q / Escape                 Quit

Usage (from project root):
    uv run --with "mujoco[viewer]" --with numpy python tools/pose_editor.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

# ── Paths ─────────────────────────────────────────────────────────────────────
_SRC_CANDIDATES = [
    Path("/app/src/mjlab"),
    Path(__file__).parents[1] / "mjlab" / "src" / "mjlab",
]
_MJLAB = next((p for p in _SRC_CANDIDATES if p.exists()), None)
if _MJLAB is None:
    print("ERROR: mjlab source not found.", file=sys.stderr)
    sys.exit(1)

_ROBOT_XML  = str(_MJLAB / "asset_zoo/robots/booster_k1/xmls/k1.xml")
_ROLLER_XML = str(_MJLAB / "asset_zoo/objects/transport_roller/xmls/transport_roller.xml")
_SAVE_DIR   = Path("/app/logs") if Path("/app/logs").exists() \
              else Path(__file__).parents[1] / "logs"
_SAVE_PATH  = _SAVE_DIR / "push_start_pose.npy"

_LEG_JOINTS = [
    "Left_Hip_Pitch",  "Left_Hip_Roll",  "Left_Hip_Yaw",
    "Left_Knee_Pitch", "Left_Ankle_Pitch","Left_Ankle_Roll",
    "Right_Hip_Pitch", "Right_Hip_Roll",  "Right_Hip_Yaw",
    "Right_Knee_Pitch","Right_Ankle_Pitch","Right_Ankle_Roll",
]

_DEFAULTS: dict[str, float] = {
    "Left_Hip_Pitch":    -0.10,
    "Left_Knee_Pitch":    0.30,
    "Left_Ankle_Pitch":   0.15,
    "Left_Ankle_Roll":    0.00,
    "Right_Hip_Pitch":   -0.10,
    "Right_Hip_Roll":    -0.35,
    "Right_Knee_Pitch":   0.55,
    "Right_Ankle_Pitch":  0.20,
}


def _build_model() -> mujoco.MjModel:
    world = mujoco.MjSpec()
    world.option.gravity = [0, 0, 0]  # off — pose editor, not physics sim
    world.option.timestep = 0.002

    floor = world.worldbody.add_geom()
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [5, 5, 0.1]
    floor.friction = [0.8, 0.005, 0.0001]

    roller_spec = mujoco.MjSpec.from_file(_ROLLER_XML)
    roller_frame = world.worldbody.add_frame()
    roller_frame.pos = [0, 0, 0.111]
    world.attach(roller_spec, prefix="roller/", suffix="", frame=roller_frame)

    robot_spec = mujoco.MjSpec.from_file(_ROBOT_XML)
    robot_frame = world.worldbody.add_frame()
    robot_frame.pos = [0, 0.13, 0.45]
    world.attach(robot_spec, prefix="robot/", suffix="", frame=robot_frame)

    return world.compile()


def _apply_defaults(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_resetData(model, data)
    for name, val in _DEFAULTS.items():
        jid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{name}"
        )
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val
    mujoco.mj_forward(model, data)


def _print_and_save(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    pose: dict[str, float] = {}
    print("\n── Leg joint angles (radians) ───────────────────────────────")
    for name in _LEG_JOINTS:
        jid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{name}"
        )
        if jid < 0:
            continue
        angle = float(data.qpos[model.jnt_qposadr[jid]])
        pose[name] = angle
        print(f"  {name:<26}  {angle:+.4f} rad")
    print("─────────────────────────────────────────────────────────────")

    # Also store the trunk z so training can match the editor spawn height
    pose["_trunk_z"] = float(data.qpos[2])  # root z in world frame

    _SAVE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(_SAVE_PATH, pose)
    print(f"Saved → {_SAVE_PATH} (trunk_z={pose['_trunk_z']:.3f})")


def main() -> None:
    print("=" * 60)
    print("  K1 Skate Pose Editor — MuJoCo 3.x")
    print("=" * 60)
    print("  Ctrl + left-drag   →  move body")
    print("  Ctrl + right-drag  →  rotate body")
    print("  S                  →  save current pose")
    print("  R                  →  reset to defaults")
    print("  Q / Esc            →  quit")
    print("=" * 60)
    print("Building scene...")

    model = _build_model()
    # Damping high enough to resist ragdoll, low enough that drag works
    model.dof_damping[:] = 50.0
    data  = mujoco.MjData(model)

    # Load saved pose if it exists, otherwise fall back to built-in defaults
    if _SAVE_PATH.exists():
        mujoco.mj_resetData(model, data)
        saved = np.load(_SAVE_PATH, allow_pickle=True).item()
        for name, val in saved.items():
            jid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{name}"
            )
            if jid >= 0:
                data.qpos[model.jnt_qposadr[jid]] = val
        mujoco.mj_forward(model, data)
        print(f"Loaded saved pose from {_SAVE_PATH}")
    else:
        _apply_defaults(model, data)

    print(f"Scene ready — {model.njnt} joints, {model.nq} qpos dims")
    print("Opening viewer window...")

    def on_key(keycode: int) -> None:
        char = chr(keycode).upper() if keycode < 128 else ""
        if char == "S":
            _print_and_save(model, data)
        elif char == "R":
            _apply_defaults(model, data)
            print("Reset to default push-stance pose.")

    _last_qpos = data.qpos.copy()

    with mujoco.viewer.launch_passive(
        model, data, key_callback=on_key
    ) as viewer:
        viewer.cam.distance  = 2.8
        viewer.cam.elevation = -18
        viewer.cam.azimuth   = 140
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            # Auto-save whenever joints change (drag moved something)
            if not np.allclose(data.qpos, _last_qpos, atol=1e-4):
                _print_and_save(model, data)
                _last_qpos = data.qpos.copy()


if __name__ == "__main__":
    main()
