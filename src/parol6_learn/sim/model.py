"""The one place the PAROL6 model is built from the vendored MJCF.

    spec = load_spec()          # mujoco.MjSpec of the robot scene, with our fixes; add task bodies, then compile
    model = load_model()        # compiled robot-only model (arm, gripper, floor)

Never compile assets/parol6/*.xml directly: the shipped file is missing a contact exclusion (see EXTRA_EXCLUDES).
All angles are radians, lengths metres.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[3]
SCENE = REPO / "assets" / "parol6" / "scene_msg.xml"

ARM_JOINTS = ("base_joint", "shoulder_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
FINGER_JOINTS = ("left_finger_joint", "right_finger_joint")
ARM_ACTUATORS = ("base_actuator", "shoulder_actuator", "elbow_actuator", "wrist_1_actuator", "wrist_2_actuator",
                 "wrist_3_actuator")
GRIPPER_ACTUATOR = "gripper_actuator"
ARM_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
              "msg_gripper_link", "tcp_link", "left_finger_link", "right_finger_link")
TCP_SITE = "tcp"
CAMERA = "msg_camera"
FINGER_TRAVEL = 0.0525  # m per finger; left_finger_joint runs 0 (open) .. -FINGER_TRAVEL (closed)

# The shipped MJCF excludes contact between "world" and shoulder_link, but the base mesh belongs to the fixed
# body base_link, so the exclusion does not apply and the two meshes collide permanently (about 9 mm overlap).
# The vendored file stays untouched; the missing exclusion is added here when the model is compiled.
EXTRA_EXCLUDES = (("base_link", "shoulder_link"),)


# The shipped gripper actuator is a soft position servo (100 N/m), which squeezes a 14 mm part with about 0.6 N.
# The real MSG is force-controlled and rated at 31 to 76 N (Source Robotics MSG README). With grip_force set, the
# actuator becomes a stiff position servo whose force is capped at that value, like commanding a grip force.
GRIPPER_KP = 2000.0  # N/m
DEFAULT_GRIP_FORCE = 5.0  # N; gentle, for light printed parts. Not measured on hardware.


def load_spec(*, as_shipped: bool = False, gravity_feedforward: bool = False,
              grip_force: float | None = None) -> mujoco.MjSpec:
    """The robot scene as an editable spec.

    as_shipped: compile exactly what is vendored (no fixes); only for checking the upstream files.
    gravity_feedforward: cancel gravity on the arm and gripper bodies, standing in for the controller's gravity
        feedforward. Without it the shipped position gains sag by up to 0.011 rad (measured in M0).
    grip_force: cap on the gripper actuator force [N], with a stiff position gain. None keeps the shipped servo.
    """
    spec = mujoco.MjSpec.from_file(str(SCENE))
    if as_shipped:
        return spec
    for a, b in EXTRA_EXCLUDES:
        spec.add_exclude(name=f"{a}__{b}", bodyname1=a, bodyname2=b)
    if gravity_feedforward:
        for name in ARM_BODIES:
            spec.body(name).gravcomp = 1.0
    if grip_force is not None:
        act = spec.actuator(GRIPPER_ACTUATOR)
        gain, bias = np.array(act.gainprm), np.array(act.biasprm)
        gain[0], bias[1] = GRIPPER_KP, -GRIPPER_KP
        act.gainprm, act.biasprm = gain, bias
        act.forcerange = [-grip_force, grip_force]
    return spec


def load_model(**kwargs) -> mujoco.MjModel:
    return load_spec(**kwargs).compile()


def arm_qpos_adr(model: mujoco.MjModel) -> np.ndarray:
    return np.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])


def arm_dof_adr(model: mujoco.MjModel) -> np.ndarray:
    return np.array([model.jnt_dofadr[model.joint(j).id] for j in ARM_JOINTS])
