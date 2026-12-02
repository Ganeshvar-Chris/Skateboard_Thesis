#!/usr/bin/env bash
# Create a local mjlab checkout at the exact upstream commit used for the thesis
# runs, with the K1 skateboarding overlay applied on top. Useful for reading,
# editing and diffing the code outside Docker.
#
# Usage (from the repository root):
#   scripts/setup_mjlab.sh                 # clone into ./mjlab and apply overlay
#   scripts/setup_mjlab.sh --overlay-only  # re-apply overlay to existing ./mjlab
#
# Env:
#   MJLAB_DIR     target directory (default: ./mjlab, git-ignored)
#   MJLAB_COMMIT  upstream commit (default: the thesis commit below)
#
# NOTE: training/playback is done in Docker (see README). At this commit,
# mjlab's uv.lock pins a nightly MuJoCo wheel (3.5.1.dev870253531) that has
# since been removed from py.mujoco.org, so a plain `uv sync` in this checkout
# fails. The pinned Docker base image still contains that exact environment.

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MJLAB_DIR="${MJLAB_DIR:-$PROJECT_DIR/mjlab}"
MJLAB_COMMIT="${MJLAB_COMMIT:-e36006133b385eb3ac947433be1c8698df583aad}"
MJLAB_REPO="https://github.com/mujocolab/mjlab.git"

overlay_only=false
for arg in "$@"; do
  case "$arg" in
    --overlay-only) overlay_only=true ;;
    -h|--help) sed -n 2,17p "$0"; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

if [[ "$overlay_only" == false ]]; then
  if [[ -d "$MJLAB_DIR/.git" ]]; then
    echo "Using existing checkout at $MJLAB_DIR"
  else
    git clone "$MJLAB_REPO" "$MJLAB_DIR"
  fi
  git -C "$MJLAB_DIR" fetch --quiet origin
  git -C "$MJLAB_DIR" checkout --quiet "$MJLAB_COMMIT"
  echo "mjlab checked out at $(git -C "$MJLAB_DIR" rev-parse --short HEAD)"
fi

if [[ ! -d "$MJLAB_DIR/src/mjlab" ]]; then
  echo "No mjlab checkout found at $MJLAB_DIR" >&2
  exit 1
fi

echo "Applying overlay from mjlab_overlay/ ..."
cp -r "$PROJECT_DIR/mjlab_overlay/." "$MJLAB_DIR/"
echo "Done. Files added/changed relative to upstream:"
git -C "$MJLAB_DIR" status --short
