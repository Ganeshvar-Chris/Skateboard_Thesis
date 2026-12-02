"""Transport roller — passive prop for K1 skateboarding thesis.

Simple plywood board (590×390×18 mm) with 4 free-swivel TPE casters.
No actuators — the roller is pushed around by the robot.
"""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.entity import EntityCfg

ROLLER_XML: Path = (
  MJLAB_SRC_PATH
  / "asset_zoo"
  / "objects"
  / "transport_roller"
  / "xmls"
  / "transport_roller.xml"
)
assert ROLLER_XML.exists(), f"Roller MJCF not found at {ROLLER_XML}"


def get_roller_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(ROLLER_XML))


# Initial state: 1.0 m in front of robot, board centre at z = 0.111 m
# (puts wheel centres at z = 0.0375 m, just touching the ground plane).
ROLLER_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(1.0, 0.0, 0.111),
  rot=(1.0, 0.0, 0.0, 0.0),  # no initial rotation
  joint_pos={".*": 0.0},
  joint_vel={".*": 0.0},
)


def get_roller_cfg() -> EntityCfg:
  """Return a fresh EntityCfg for the transport roller."""
  return EntityCfg(
    init_state=ROLLER_INIT_STATE,
    spec_fn=get_roller_spec,
    # No actuators — all joints (swivel + roll) are passive.
  )
