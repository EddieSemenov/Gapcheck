"""Scene estimates: what a policy believes about the board and the pawns.

The scripted policy plans only from a SceneEstimate. Where the estimate comes from is swappable: the oracle here
reads ground truth (optionally with noise added), a camera-based estimator replaces it in M2/M3.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vaucanson.sim.chess import BOARD_CENTRE, parse_square, square_centre
from vaucanson.sim.env import Observation

_FROM_SQUARE = re.compile(r"\bfrom\s+([a-f][1-6])\b", re.IGNORECASE)


@dataclass
class PawnEstimate:
    xy: np.ndarray  # world, m
    upright: bool


@dataclass
class SceneEstimate:
    board_xy: np.ndarray  # world, m
    board_yaw: float  # rad
    pawns: list[PawnEstimate]


class Estimator:
    def reset(self, seed: int) -> None:
        """Start of an episode."""

    def __call__(self, obs: Observation) -> SceneEstimate:
        raise NotImplementedError


class OracleEstimator(Estimator):
    """Ground truth, with optional Gaussian noise: pawn and board positions (sigma per axis, m) and board yaw
    (sigma, rad). The noise is redrawn at every look, like a fresh measurement."""

    privileged = True

    def __init__(self, noise_m: float = 0.0, noise_yaw: float = 0.0):
        self.noise_m, self.noise_yaw = float(noise_m), float(noise_yaw)
        self.rng = np.random.default_rng(0)

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng([int(seed), 0x0E57])

    def __call__(self, obs: Observation) -> SceneEstimate:
        if obs.truth is None:
            raise RuntimeError("OracleEstimator needs a privileged observation")
        t = obs.truth

        def n(size=None):
            return self.rng.normal(0.0, self.noise_m, size) if self.noise_m > 0 else 0.0

        yaw = t["board_yaw"] + (self.rng.normal(0.0, self.noise_yaw) if self.noise_yaw > 0 else 0.0)
        return SceneEstimate(
            board_xy=np.asarray(t["board_xy"]) + n(2),
            board_yaw=float(yaw),
            pawns=[PawnEstimate(np.asarray(p["xy"]) + n(2), bool(p["upright"])) for p in t["pawns"]],
        )


class KnownBoardEstimator(Estimator):
    """No perception at all: the board is where it was measured, and the pawn stands on the centre of the
    square the instruction names. This is what the arm can do before M2 exists, and the floor any perception
    has to beat. It reads no ground truth, and it cannot notice a pawn that is off-centre, missing or moved.

    board_xy, board_yaw: the board in the world frame (origin at the arm base). The defaults are the nominal
    board of the sim. On the real desk they come from the touch-point calibration: `from_touch_fit`.
    """

    privileged = False

    def __init__(self, board_xy=None, board_yaw: float = 0.0, table_z: float = 0.0):
        self.board_xy = np.array(BOARD_CENTRE if board_xy is None else board_xy, dtype=np.float64)
        self.board_yaw, self.table_z = float(board_yaw), float(table_z)

    @classmethod
    def from_touch_fit(cls, path: Path) -> "KnownBoardEstimator":
        """From the file calib/touch.py writes, when the touch log's reference frame was the board."""
        doc = json.loads(Path(path).read_text())
        if doc.get("frame") != "board":
            raise ValueError(f"{path}: the fit's reference frame is {doc.get('frame')!r}, not the board")
        if doc.get("weak") or not doc.get("converged", True):
            raise ValueError(f"{path}: the fit is not trustworthy (weak: {doc.get('weak')}); redo the touches")
        ref = doc["reference_in_base"]
        return cls(ref["xyz"][:2], ref["yaw"], table_z=ref["xyz"][2])

    def __call__(self, obs: Observation) -> SceneEstimate:
        m = _FROM_SQUARE.search(obs.instruction)
        pawns = []
        if m:
            pawns.append(PawnEstimate(square_centre(*parse_square(m.group(1)), self.board_xy, self.board_yaw), True))
        return SceneEstimate(board_xy=self.board_xy.copy(), board_yaw=self.board_yaw, pawns=pawns)
