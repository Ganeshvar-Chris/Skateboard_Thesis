# K1 skateboarding image ("k1-mjlab").
#
# Starts from the official mjlab image and overlays the K1 robot, the transport
# roller and the skate/walk tasks from mjlab_overlay/.
#
#   docker build -t k1-mjlab .
#
# The base image is pinned by digest to the exact image used for every thesis
# run: mjlab 1.1.1 at upstream commit e36006133b385eb3ac947433be1c8698df583aad
# (2026-02-25), with mujoco 3.5.1.dev870253531, mujoco-warp 3.5.0,
# warp-lang 1.12.0.dev20260206, rsl-rl-lib 4.0.1 and torch 2.9.0+cu128.
# Do not switch to :latest unless you are prepared to port the overlay to a
# newer mjlab / rsl-rl API (see README, "Software environment").
ARG BASE_IMAGE=ghcr.io/mujocolab/mjlab@sha256:839578a88c72ab26c120edd7250ea9a38c94f96f3e6d75cd445e020eef86849d
FROM ${BASE_IMAGE}

# Robot asset (Booster K1 MJCF + meshes) and the robot registry entry.
COPY mjlab_overlay/src/mjlab/asset_zoo/robots/booster_k1 /app/src/mjlab/asset_zoo/robots/booster_k1
COPY mjlab_overlay/src/mjlab/asset_zoo/robots/__init__.py /app/src/mjlab/asset_zoo/robots/__init__.py

# Passive transport-roller board.
COPY mjlab_overlay/src/mjlab/asset_zoo/objects /app/src/mjlab/asset_zoo/objects

# Tasks: K1 walker (velocity) and K1 skateboarding.
COPY mjlab_overlay/src/mjlab/tasks/velocity/config/k1 /app/src/mjlab/tasks/velocity/config/k1
COPY mjlab_overlay/src/mjlab/tasks/skate /app/src/mjlab/tasks/skate

# Skate task unit tests.
COPY mjlab_overlay/tests/test_skate_task.py /app/tests/test_skate_task.py

# Re-sync so the package picks up the overlaid sources.
RUN uv sync --frozen 2>/dev/null || uv pip install -e /app
