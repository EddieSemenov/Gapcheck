"""The one place where this repo's joint angles (MJCF, radians) become the PAROL6 API's (firmware zero, degrees).

firmware = sign * mjcf + offset, per joint, with the numbers in configs/firmware_joint_map.json. The mapping
was fitted from the URDF and the MJCF and has NOT been checked on the arm; hardware/jog_check.py is that check.

UNTESTED: written without the arm and never executed (hard rule 1).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MAP_FILE = REPO / "configs" / "firmware_joint_map.json"
LIMITS_FILE = REPO / "configs" / "parol6_limits.json"


class JointMap:
    def __init__(self, map_file: Path = MAP_FILE, limits_file: Path = LIMITS_FILE):
        m = json.loads(Path(map_file).read_text())
        lim = json.loads(Path(limits_file).read_text())
        self.joints: list[str] = m["joints"]
        self.sign = np.array(m["sign"], dtype=np.float64)
        self.offset = np.array(m["offset"], dtype=np.float64)
        self.firmware_min = np.array(m["firmware_min"], dtype=np.float64)
        self.firmware_max = np.array(m["firmware_max"], dtype=np.float64)
        self.standby_firmware = np.array(m["firmware_standby"], dtype=np.float64)
        self.mjcf_min = np.array(lim["position_min"], dtype=np.float64)
        self.mjcf_max = np.array(lim["position_max"], dtype=np.float64)

    def to_api_deg(self, q_mjcf: np.ndarray) -> list[float]:
        """MJCF radians -> the six angles the API takes, in degrees."""
        q = np.asarray(q_mjcf, dtype=np.float64).reshape(6)
        return np.degrees(self.sign * q + self.offset).tolist()

    def from_api_deg(self, angles_deg) -> np.ndarray:
        """The API's six angles in degrees -> MJCF radians."""
        fw = np.radians(np.asarray(angles_deg, dtype=np.float64).reshape(6))
        return (fw - self.offset) / self.sign

    def standby_mjcf(self) -> np.ndarray:
        return (self.standby_firmware - self.offset) / self.sign

    def problems(self, q_mjcf: np.ndarray, margin: float = 0.0) -> list[str]:
        """Why a target must not be sent: outside this repo's limits or the firmware's. Empty when it is fine."""
        q = np.asarray(q_mjcf, dtype=np.float64).reshape(6)
        fw = self.sign * q + self.offset
        out = []
        for i, name in enumerate(self.joints):
            if not self.mjcf_min[i] + margin <= q[i] <= self.mjcf_max[i] - margin:
                out.append(f"{name}: {q[i]:.4f} rad is outside [{self.mjcf_min[i]:.4f}, {self.mjcf_max[i]:.4f}]")
            elif not self.firmware_min[i] <= fw[i] <= self.firmware_max[i]:
                out.append(f"{name}: firmware angle {fw[i]:.4f} rad is outside the firmware range")
        if not np.isfinite(q).all():
            out.append("target is not finite")
        return out
