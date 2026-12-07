"""configs/firmware_joint_map.json stays consistent with itself and with configs/parol6_limits.json.

Data checks only: nothing here imports hardware/ or talks to the arm (hard rule 1).
"""

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MAP = json.loads((REPO / "configs" / "firmware_joint_map.json").read_text())
LIMITS = json.loads((REPO / "configs" / "parol6_limits.json").read_text())


def to_firmware(q):
    return np.asarray(MAP["sign"]) * np.asarray(q) + np.asarray(MAP["offset"])


def to_mjcf(q):
    return (np.asarray(q) - np.asarray(MAP["offset"])) / np.asarray(MAP["sign"])


def test_shapes_and_order():
    assert MAP["joints"] == ["base_joint", "shoulder_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
                             "wrist_3_joint"]
    for key in ("sign", "offset", "firmware_min", "firmware_max", "firmware_standby", "gear_ratio"):
        assert len(MAP[key]) == 6, key
    assert set(MAP["sign"]) <= {1, -1}
    assert np.all(np.asarray(MAP["firmware_min"]) < np.asarray(MAP["firmware_max"]))


def test_round_trip():
    q = np.array([0.3, -0.2, 0.5, -1.0, 1.2, 2.0])
    assert np.allclose(to_mjcf(to_firmware(q)), q)


def test_standby_is_mjcf_home_with_base_turned():
    # The commander standby pose is the MJCF zero pose with the base turned +pi/2.
    q = to_mjcf(MAP["firmware_standby"])
    q[5] = (q[5] + np.pi) % (2 * np.pi) - np.pi
    assert np.allclose(q, [np.pi / 2, 0, 0, 0, 0, 0], atol=1e-6)


def test_sim_outside_firmware_is_up_to_date():
    fw_lo = to_mjcf(MAP["firmware_min"])
    fw_hi = to_mjcf(MAP["firmware_max"])
    sim_lo, sim_hi = np.asarray(LIMITS["position_min"]), np.asarray(LIMITS["position_max"])
    low_side = np.round(np.maximum(0.0, fw_lo - sim_lo), 3)
    high_side = np.round(np.maximum(0.0, sim_hi - fw_hi), 3)
    computed = {name: [float(lo), float(hi)] for name, lo, hi in zip(MAP["joints"], low_side, high_side)
                if lo > 0 or hi > 0}
    listed = {k: v for k, v in MAP["sim_outside_firmware"].items() if not k.startswith("_")}
    assert listed == computed
