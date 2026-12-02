"""Booster K1 constants.

Robot configuration for the Booster K1 22-DOF humanoid robot,
adapted for use with mjlab's manager-based API.

Joint mapping (22 DOFs total):
  Head (2): AAHead_yaw, Head_pitch
  Arms (8): {A}Left/Right_Shoulder_Pitch, Left/Right_Shoulder_Roll,
             Left/Right_Elbow_Pitch, Left/Right_Elbow_Yaw
  Legs (12): Left/Right_Hip_Pitch, Left/Right_Hip_Roll, Left/Right_Hip_Yaw,
             Left/Right_Knee_Pitch, Left/Right_Ankle_Pitch, Left/Right_Ankle_Roll

Actuator specs are from booster_train's actuator.py (BoosterJointCfg classes).
"""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

K1_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "booster_k1" / "xmls" / "k1.xml"
)
assert K1_XML.exists(), f"K1 MJCF not found at {K1_XML}"


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(K1_XML))


##
# Actuator config.
#
# Mapped from booster_train actuator specs:
#   E6408 -> Hip Pitch (effort=68, vel=14.66, armature=0.0478125)
#   E4315 -> Hip Roll (effort=76, vel=12.57, armature=0.0339552)
#   E4310 -> Hip Yaw (effort=38.3, vel=17.59, armature=0.0282528)
#   E6416 -> Knee (effort=112, vel=12.57, armature=0.095625)
#   E4310 -> Ankle (parallel, x2 armature) (effort=38.3, vel=17.59, arm=0.0565056)
#   R14   -> Arms (effort=14, vel=33.51, armature=0.001)
#   HT4438 -> Head (effort=6, vel=7.85, armature=0.001)
##

import math

NATURAL_FREQ_HZ = 4.0  # Booster uses 4Hz natural freq for legs
NATURAL_FREQ = NATURAL_FREQ_HZ * 2.0 * math.pi
DAMPING_RATIO = 1.5  # Booster default

NATURAL_FREQ_KNEE_HZ = 4.0
NATURAL_FREQ_KNEE = NATURAL_FREQ_KNEE_HZ * 2.0 * math.pi
DAMPING_RATIO_KNEE = 1.0

# Head/Arms use default 10Hz
NATURAL_FREQ_ARM_HZ = 10.0
NATURAL_FREQ_ARM = NATURAL_FREQ_ARM_HZ * 2.0 * math.pi
DAMPING_RATIO_ARM = 2.0

# --- Hip Pitch (E6408) ---
ARMATURE_HIP_PITCH = 0.0478125
STIFFNESS_HIP_PITCH = ARMATURE_HIP_PITCH * NATURAL_FREQ**2
DAMPING_HIP_PITCH = 2.0 * DAMPING_RATIO * ARMATURE_HIP_PITCH * NATURAL_FREQ

# --- Hip Roll (E4315) ---
ARMATURE_HIP_ROLL = 0.0339552
STIFFNESS_HIP_ROLL = ARMATURE_HIP_ROLL * NATURAL_FREQ**2
DAMPING_HIP_ROLL = 2.0 * DAMPING_RATIO * ARMATURE_HIP_ROLL * NATURAL_FREQ

# --- Hip Yaw (E4310) ---
ARMATURE_HIP_YAW = 0.0282528
STIFFNESS_HIP_YAW = ARMATURE_HIP_YAW * NATURAL_FREQ**2
DAMPING_HIP_YAW = 2.0 * DAMPING_RATIO * ARMATURE_HIP_YAW * NATURAL_FREQ

# --- Knee (E6416) ---
ARMATURE_KNEE = 0.095625
STIFFNESS_KNEE = ARMATURE_KNEE * NATURAL_FREQ_KNEE**2
DAMPING_KNEE = 2.0 * DAMPING_RATIO_KNEE * ARMATURE_KNEE * NATURAL_FREQ_KNEE

# --- Ankle (E4310 parallel, 2x armature for parallel linkage) ---
ARMATURE_ANKLE = 0.0282528 * 2  # Parallel joint wrapper ratio = 2.0
STIFFNESS_ANKLE = ARMATURE_ANKLE * NATURAL_FREQ**2
DAMPING_ANKLE = 2.0 * DAMPING_RATIO * ARMATURE_ANKLE * NATURAL_FREQ

# --- Arms (R14) ---
ARMATURE_ARM = 0.001
STIFFNESS_ARM = ARMATURE_ARM * NATURAL_FREQ_ARM**2
DAMPING_ARM = 2.0 * DAMPING_RATIO_ARM * ARMATURE_ARM * NATURAL_FREQ_ARM

# --- Head (HT4438) ---
ARMATURE_HEAD = 0.001
STIFFNESS_HEAD = ARMATURE_HEAD * NATURAL_FREQ_ARM**2
DAMPING_HEAD = 2.0 * DAMPING_RATIO_ARM * ARMATURE_HEAD * NATURAL_FREQ_ARM


K1_ACTUATOR_HIP_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_Hip_Pitch",),
  stiffness=STIFFNESS_HIP_PITCH,
  damping=DAMPING_HIP_PITCH,
  effort_limit=68.0,
  armature=ARMATURE_HIP_PITCH,
)

K1_ACTUATOR_HIP_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_Hip_Roll",),
  stiffness=STIFFNESS_HIP_ROLL,
  damping=DAMPING_HIP_ROLL,
  effort_limit=76.0,
  armature=ARMATURE_HIP_ROLL,
)

K1_ACTUATOR_HIP_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_Hip_Yaw",),
  stiffness=STIFFNESS_HIP_YAW,
  damping=DAMPING_HIP_YAW,
  effort_limit=38.3,
  armature=ARMATURE_HIP_YAW,
)

K1_ACTUATOR_KNEE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_Knee_Pitch",),
  stiffness=STIFFNESS_KNEE,
  damping=DAMPING_KNEE,
  effort_limit=112.0,
  armature=ARMATURE_KNEE,
)

K1_ACTUATOR_ANKLE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_Ankle_Pitch", ".*_Ankle_Roll"),
  stiffness=STIFFNESS_ANKLE,
  damping=DAMPING_ANKLE,
  effort_limit=38.3,  # E4310 per motor
  armature=ARMATURE_ANKLE,
)

K1_ACTUATOR_ARM = BuiltinPositionActuatorCfg(
  target_names_expr=(
    "A.*_Shoulder_Pitch",
    ".*_Shoulder_Roll",
    ".*_Elbow_Pitch",
    ".*_Elbow_Yaw",
  ),
  stiffness=STIFFNESS_ARM,
  damping=DAMPING_ARM,
  effort_limit=14.0,
  armature=ARMATURE_ARM,
)

K1_ACTUATOR_HEAD = BuiltinPositionActuatorCfg(
  target_names_expr=("AAHead_yaw", "Head_pitch"),
  stiffness=STIFFNESS_HEAD,
  damping=DAMPING_HEAD,
  effort_limit=6.0,
  armature=ARMATURE_HEAD,
)


##
# Keyframe config.
##

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, 0.57),
  joint_pos={
    "Left_Shoulder_Roll": -1.3,
    "Right_Shoulder_Roll": 1.3,
  },
  joint_vel={".*": 0.0},
)


##
# Collision config.
##

# K1 uses box/cylinder collision geoms already defined in the MJCF.
# We enable all existing collision geoms with appropriate contact dimensions.
K1_COLLISION = CollisionCfg(
  geom_names_expr=(".*",),
  condim=3,
  priority=0,
  friction=(0.6,),
)


##
# Final config.
##

K1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    K1_ACTUATOR_HIP_PITCH,
    K1_ACTUATOR_HIP_ROLL,
    K1_ACTUATOR_HIP_YAW,
    K1_ACTUATOR_KNEE,
    K1_ACTUATOR_ANKLE,
    K1_ACTUATOR_ARM,
    K1_ACTUATOR_HEAD,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_k1_robot_cfg() -> EntityCfg:
  """Get a fresh K1 robot configuration instance.

  Returns a new EntityCfg instance each time to avoid mutation issues when
  the config is shared across multiple places.
  """
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(K1_COLLISION,),
    spec_fn=get_spec,
    articulation=K1_ARTICULATION,
  )


K1_ACTION_SCALE: dict[str, float] = {}
for a in K1_ARTICULATION.actuators:
  assert isinstance(a, BuiltinPositionActuatorCfg)
  e = a.effort_limit
  s = a.stiffness
  names = a.target_names_expr
  assert e is not None
  for n in names:
    K1_ACTION_SCALE[n] = 0.25 * e / s


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_k1_robot_cfg())

  viewer.launch(robot.spec.compile())
