"""Procedural textures for scenes, so the repo needs no third-party images.

    PYTHONPATH=src .venv/bin/python -m parol6_manipulation.scene.textures wood_floor assets/scenes/desk_v0/wood_floor.png

wood_floor: dark, rustic brown floorboards. One image covers TILE_METRES x TILE_METRES of floor and repeats
without a visible seam. Planks run along the image's x axis.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

TILE_METRES = 1.44  # floor covered by one copy of the image
PLANK_WIDTH = 0.12  # m
PIXELS = 768


def _periodic_noise(rng: np.random.Generator, shape: tuple[int, int], scale_x: float, scale_y: float) -> np.ndarray:
    """Smooth noise in [-1, 1] that wraps in both directions; scale_* are feature sizes in pixels."""
    spectrum = np.fft.fft2(rng.standard_normal(shape))
    fy = np.fft.fftfreq(shape[0])[:, None] * scale_y
    fx = np.fft.fftfreq(shape[1])[None, :] * scale_x
    noise = np.real(np.fft.ifft2(spectrum * np.exp(-(fx**2 + fy**2) * 18.0)))
    return noise / np.abs(noise).max()


def wood_floor(seed: int = 0, pixels: int = PIXELS) -> np.ndarray:
    """HxWx3 uint8 image of floorboards."""
    rng = np.random.default_rng(seed)
    n_planks = round(TILE_METRES / PLANK_WIDTH)
    rows = pixels // n_planks
    pixels = rows * n_planks
    px = np.arange(pixels)
    yy, xx = np.meshgrid(px, px, indexing="ij")
    plank = yy // rows
    across = (yy % rows) / rows  # 0..1 across a board

    # Each row of boards is cut into two or three boards whose ends are staggered between rows.
    board = np.zeros((pixels, pixels), dtype=np.int64)
    joint = np.zeros((pixels, pixels), dtype=bool)
    for r in range(n_planks):
        # two or three end joints per row, at least a fifth of the tile apart (also across the wrap)
        while True:
            cuts = np.sort(rng.choice(np.arange(8, pixels - 8, 16), size=rng.integers(2, 4), replace=False))
            if np.diff(np.append(cuts, cuts[0] + pixels)).min() >= pixels // 5:
                break
        seg = np.searchsorted(cuts, px, side="right") % len(cuts)  # wraps: last piece joins the first
        board[plank == r] = (r * 8 + seg)[xx[plank == r]]
        joint[r * rows:(r + 1) * rows, :] = np.isin(px, np.concatenate([cuts, cuts + 1]))[None, :]

    n_boards = int(board.max()) + 1
    tone = rng.uniform(0.72, 1.18, n_boards)[board]  # lighter and darker boards
    warmth = rng.uniform(-0.03, 0.03, n_boards)[board]
    shift = rng.uniform(0, 1, n_boards)[board]

    # Grain: fine lines along the board that wander a little, plus broad patches and a few darker streaks.
    wander = 0.06 * _periodic_noise(rng, (pixels, pixels), 260, 40)
    lines = np.sin(2 * np.pi * (across * rng.uniform(9, 15, n_boards)[board] + shift * 7 + wander * 9))
    fine = _periodic_noise(rng, (pixels, pixels), 90, 2.2)
    patches = _periodic_noise(rng, (pixels, pixels), 300, 120)
    streaks = np.clip(_periodic_noise(rng, (pixels, pixels), 420, 5) - 0.45, 0, None)
    value = tone * (1.0 + 0.045 * lines + 0.20 * fine + 0.14 * patches) - 0.9 * streaks

    base = np.array([0.30, 0.185, 0.115])  # dark rustic brown
    rgb = value[..., None] * base + warmth[..., None] * np.array([1.0, 0.2, -0.6])

    # Gaps between boards: a dark line along each long edge and at each end joint, with a soft shoulder.
    edge = np.minimum(across, 1 - across) * rows  # pixels to the nearest long edge
    gap = np.clip(1.0 - edge / 2.2, 0, 1)
    gap = np.maximum(gap, joint.astype(float))
    rgb = rgb * (1 - 0.8 * gap[..., None])
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


TEXTURES = {"wood_floor": wood_floor}


def main() -> int:
    from parol6_manipulation.sim.check_model import write_png

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("texture", choices=sorted(TEXTURES))
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    image = TEXTURES[args.texture](args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_png(Path(args.out), image)
    print(f"Wrote {args.out} ({image.shape[1]}x{image.shape[0]}, {Path(args.out).stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
