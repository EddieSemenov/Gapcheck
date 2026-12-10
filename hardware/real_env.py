"""The real arm behind the same Env protocol as the simulator, so eval/live.py can run a policy on it.

What differs from the sim env:
- there is no ground truth and no success test: `done` is never set and `info` is empty. The episode ends when
  the policy says it is finished, and Eddie judges the outcome;
- joint readings are what the controller reports (believed to be step counts), and the TCP pose is the forward
  kinematics of those readings;
- there is no camera image yet.

UNTESTED: written without the arm and never executed (hard rule 1). Not known yet: whether the status query is
fast enough to call every 50 ms, and whether the jaw position it reports is 0 = open to 1 = closed. The scripted
policy's grasp check reads that position, so a wrong scale there shows up as "grasp failed" on a good grasp.
"""

from __future__ import annotations

import mujoco
import numpy as np

from hardware.arm import ArmError, Parol6Arm
from vaucanson.control.kinematics import Kinematics
from vaucanson.sim.env import DT, Action, Observation, StepResult, Task

GRIPPER_DEADBAND = 0.01  # a new jaw command is sent only when the target moves by more than this


class RealArmEnv:
    def __init__(self, arm: Parol6Arm, instruction: str, max_seconds: float = 60.0, kin: Kinematics | None = None):
        self.arm, self.instruction = arm, instruction
        self.max_steps = int(round(max_seconds / DT))
        self.kin = kin if kin is not None else Kinematics(limits_file=None)
        self.step_count = 0

    def _obs(self, q: np.ndarray, vel: np.ndarray, gripper: float) -> Observation:
        pos, rot = self.kin.tcp(q)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rot.ravel())
        return Observation(step=self.step_count, instruction=self.instruction, joint_pos=q, joint_vel=vel,
                           joint_cmd=self.q_cmd.copy(), gripper=gripper, gripper_cmd=self.g_cmd, ee_pos=pos,
                           ee_quat=quat, image=None, truth=None)

    def reset(self, task: Task, seed: int, *, privileged: bool = False) -> Observation:
        """Starts from wherever the arm stands; it does not move. `task` and `seed` are not used."""
        if privileged:
            raise ArmError("there is no ground truth on the real arm")
        q, gripper = self.arm.read_all()
        if gripper is None:
            raise ArmError("the controller reports no jaw position; the grasp check needs one. Is the MSG selected?")
        self.q_cmd, self._last_q = q.copy(), q.copy()
        self.g_cmd, self._g_sent = gripper, None
        self.arm.last_target = q.copy()
        self.step_count = 0
        return self._obs(q, np.zeros(6), gripper)

    def step(self, action: Action) -> StepResult:
        target = self.q_cmd + np.asarray(action.joint_delta, dtype=np.float64).reshape(6)
        self.arm.servo(target)  # refuses anything outside the limits; eval/live.py then stops the arm
        self.q_cmd = target
        g = float(np.clip(action.gripper, 0.0, 1.0))
        if self._g_sent is None or abs(g - self._g_sent) > GRIPPER_DEADBAND:
            self.arm.gripper(g)
            self._g_sent = g
        self.g_cmd = g
        q, gripper = self.arm.read_all()
        vel, self._last_q = (q - self._last_q) / DT, q
        self.step_count += 1
        return StepResult(self._obs(q, vel, self.g_cmd if gripper is None else gripper), False, {})

    def stop(self) -> None:
        self.arm.stop()

    def state_hash(self) -> str:
        return ""
