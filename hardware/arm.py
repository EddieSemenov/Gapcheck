"""A thin, slow, cautious wrapper around the official PAROL6 Python API for bring-up.

It connects to a controller that is ALREADY RUNNING (`parol6-server`, started by Eddie, who gives it the
serial port). This file never opens a serial port itself. Without `real=True` it switches the controller to
its built-in simulator, so every script here can be rehearsed with the arm unplugged.

Bring-up only: planned joint moves at a capped speed, one at a time, each checked against the limits first.
There is no 20 Hz streaming here yet; that comes with the trial runner, after the jog check passes.

API: PCrnjak/PAROL6-python-API at commit 6f17f41 (`from parol6 import RobotClient`). It is GPL-3.0. This repo
only calls it and does not include or install it; installing it is Eddie's decision (hard rule 3).

UNTESTED: written from the API's source without the arm and never executed (hard rule 1). Expect to fix
things on first contact. Every call into the API is in this file so there is one place to fix.
"""

from __future__ import annotations

import time

import numpy as np

from hardware.joint_map import JointMap

SPEED_CAP = 0.2  # fraction of the controller's full speed; planned bring-up moves never ask for more
SERVO_SPEED = 0.5  # speed and acceleration fraction given with each streamed target. The speed of a streamed
#                    run is set by the policy's plan (speed_scale), which must stay well under this
SERVO_MAX_JUMP = 0.1  # rad; a streamed target further than this from the previous one is refused
GRIPPER_CURRENT = 0.3  # fraction of the MSG's current range; raise only if pawns slip
DEFAULT_SPEED = 0.1
MAX_MOVE = float(np.radians(20.0))  # a single move larger than this on any joint needs allow_large=True
CONFIRM_PHRASE = "the arm is clear"


class ArmError(RuntimeError):
    pass


class Parol6Arm:
    def __init__(self, host: str = "127.0.0.1", port: int = 5001, *, real: bool = False,
                 speed: float = DEFAULT_SPEED, joint_map: JointMap | None = None):
        self.host, self.port, self.real = host, port, real
        self.speed = min(float(speed), SPEED_CAP)
        self.map = joint_map if joint_map is not None else JointMap()
        self.client = None
        self.last_target: np.ndarray | None = None  # MJCF rad, the last target sent; read by the trial logger

    # -- connection ------------------------------------------------------------------------------------
    def connect(self) -> None:
        from parol6 import RobotClient  # imported here so the rest of the repo never needs the package

        self.client = RobotClient(host=self.host, port=self.port)
        if not self.client.wait_ready(timeout=5.0):
            raise ArmError(f"no controller answers at {self.host}:{self.port}. Start parol6-server first.")
        if not self.real:
            self.client.simulator(True)
            if not self.client.is_simulator():
                raise ArmError("asked for the simulator but the controller did not switch to it; stopping")
            print("Connected in SIMULATOR mode. The real arm will not move.")
            return
        if self.client.is_simulator():
            raise ArmError("real=True but the controller is in simulator mode; switch it off there first")
        ping = self.client.ping()
        if ping is None or not ping.hardware_connected:
            raise ArmError("the controller reports no hardware connected")
        print("REAL ARM. Checklist: workspace clear, e-stop within reach, speed capped at "
              f"{SPEED_CAP:.0%} of full, you are watching the arm.")
        if input(f'Type "{CONFIRM_PHRASE}" to continue: ').strip().lower() != CONFIRM_PHRASE:
            raise ArmError("not confirmed")

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None

    def __enter__(self) -> "Parol6Arm":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type is not None and self.client is not None:
                self.client.stop()  # anything went wrong: cancel motion, keep holding position
        finally:
            self.close()

    def _need(self):
        if self.client is None:
            raise ArmError("not connected")
        return self.client

    # -- reading ---------------------------------------------------------------------------------------
    def read(self) -> np.ndarray:
        """Reported joint angles, MJCF radians. On this arm these are believed to be step counts, not encoder
        readings (to confirm at bring-up): they say where the motors were told to be."""
        angles = self._need().angles()
        if angles is None:
            raise ArmError("the controller did not answer a joint-angle query")
        return self.map.from_api_deg(angles)

    def read_mean(self, n: int = 5, pause: float = 0.05) -> np.ndarray:
        out = []
        for _ in range(n):
            out.append(self.read())
            time.sleep(pause)
        return np.mean(out, axis=0)

    # -- motion ----------------------------------------------------------------------------------------
    def move_to(self, q_mjcf: np.ndarray, *, speed: float | None = None, allow_large: bool = False,
                timeout: float = 30.0) -> np.ndarray:
        """One planned joint move, blocking. Returns the reported joints afterwards.

        Refuses a target outside the limits, and any joint moving more than MAX_MOVE unless allow_large."""
        client = self._need()
        q = np.asarray(q_mjcf, dtype=np.float64).reshape(6)
        problems = self.map.problems(q)
        if problems:
            raise ArmError("target refused: " + "; ".join(problems))
        here = self.read()
        biggest = float(np.abs(q - here).max())
        if biggest > MAX_MOVE and not allow_large:
            raise ArmError(f"a joint would move {np.degrees(biggest):.1f} deg in one go; pass allow_large=True "
                           "if that is intended")
        if client.is_estop_pressed():
            raise ArmError("e-stop is pressed")
        v = min(self.speed if speed is None else float(speed), SPEED_CAP)
        self.last_target = q.copy()
        index = client.move_j(self.map.to_api_deg(q), speed=v, accel=v, wait=True, timeout=timeout)
        if index is None or index < 0:
            raise ArmError("the controller rejected the move")
        if not client.wait_motion(timeout=timeout):
            client.stop()
            raise ArmError("the arm did not come to rest in time; motion cancelled")
        return self.read()

    def servo(self, q_mjcf: np.ndarray) -> None:
        """One streamed joint target; call at the control rate. Does not block. The controller stops the stream
        by itself about 0.25 s after the last target, so a crashed caller leaves the arm braking to rest."""
        q = np.asarray(q_mjcf, dtype=np.float64).reshape(6)
        problems = self.map.problems(q)
        if problems:
            raise ArmError("target refused: " + "; ".join(problems))
        if self.last_target is not None and float(np.abs(q - self.last_target).max()) > SERVO_MAX_JUMP:
            raise ArmError("streamed target jumps too far from the previous one")
        self._need().servo_j(self.map.to_api_deg(q), speed=SERVO_SPEED, accel=SERVO_SPEED)
        self.last_target = q.copy()

    def read_all(self) -> tuple[np.ndarray, float | None]:
        """Reported joints (MJCF rad) and the measured jaw position (0 = open, 1 = closed; None when the
        controller reports none), from one status query."""
        status = self._need().status()
        if status is None:
            raise ArmError("the controller did not answer a status query")
        positions = status.tool_status.positions
        return self.map.from_api_deg(status.angles), (float(positions[0]) if positions else None)

    # -- gripper (MSG) ---------------------------------------------------------------------------------
    def gripper_setup(self, variant: str = "150mm") -> None:
        """Select the MSG and calibrate it. Calibration moves the jaws through their travel.

        The sim's jaws travel 52.5 mm each; the API's 150 mm rail variant travels 51.4 mm, the nearest match.
        Check which rail is fitted. The API's positions run 0 = open to 1 = closed, the same as this repo's."""
        client = self._need()
        client.select_tool("MSG", variant)
        if input("  Jaws clear of everything? Enter to calibrate the gripper, s to skip: ").strip().lower() != "s":
            client.tool.calibrate()
            client.wait_motion(timeout=20.0)

    def gripper(self, closure: float) -> None:
        """Jaw target, 0 = open, 1 = closed. Does not block."""
        g = float(np.clip(closure, 0.0, 1.0))
        self._need().tool.set_position(g, speed=0.5, current=GRIPPER_CURRENT)

    def stop(self) -> None:
        """Cancel motion and hold position."""
        self._need().stop()

    def estop(self) -> None:
        """Software protective stop. The physical e-stop is the one to rely on."""
        self._need().estop()
