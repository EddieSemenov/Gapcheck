"""Scene estimates: what a policy believes about the board and the pawns.

The scripted policy plans only from a SceneEstimate. Where the estimate comes from is swappable: the oracle here
reads ground truth (optionally with noise added), a camera-based estimator replaces it in M2/M3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from parol6_manipulation.sim.env import Observation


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
