"""Chess piece shapes, from one profile each: the sim's collision geometry, its visual mesh, and a printable STL.

A piece is a solid of revolution described by (height, radius) points. From that one description come

- the collision shape: a stack of thin cylinders plus a sphere for the head (convex primitives, which MuJoCo
  handles faster and more reliably than a mesh, and a mesh would be replaced by its convex hull anyway);
- the visual mesh shown in renders (no contacts, no mass);
- an STL to print, so the piece on the real board is the piece in the sim.

The pawn here is drawn for this gripper rather than copied from a set. It keeps the old cylinder's footprint
and height (14 mm base, 40 mm tall), so it fits the same squares. Its collar and its head have the same radius,
so parallel jaws closing anywhere on the upper half touch it at two heights and it cannot swing in the grip.

    PYTHONPATH=src .venv/bin/python -m vaucanson.sim.pieces --stl assets/tasks/pawn.stl

Metres here; the STL is written in millimetres, which is what slicers expect.
"""

from __future__ import annotations

import argparse
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PLA_DENSITY = 1240.0  # kg/m^3, printed solid
SEGMENTS = 32  # around the axis, for the visual mesh and the STL


@dataclass(frozen=True)
class Piece:
    name: str
    profile: np.ndarray  # (N, 2) height above the base and radius, m; heights do not decrease
    head_centre: float  # m above the base
    head_radius: float  # m
    grip_radius: float  # m: what parallel jaws close onto on the upper half

    @property
    def height(self) -> float:
        return self.head_centre + self.head_radius

    @property
    def base_radius(self) -> float:
        return float(self.profile[0, 1])

    def radius_at(self, z: float) -> float:
        """Outer radius at height z above the base (stem profile or head, whichever is wider)."""
        stem = float(np.interp(z, self.profile[:, 0], self.profile[:, 1], right=0.0))
        d = z - self.head_centre
        head = float(np.sqrt(self.head_radius ** 2 - d * d)) if abs(d) < self.head_radius else 0.0
        return max(stem, head)

    def slices(self, step: float = 0.002) -> list[tuple[float, float, float]]:
        """The stem as cylinders: (centre height, half height, radius). The head is a separate sphere."""
        z = self.profile[:, 0]
        edges = sorted(set(np.round(np.concatenate([z, np.arange(z[0], z[-1], step)]), 6).tolist()))
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            if hi - lo > 1e-6:
                mid = (lo + hi) / 2
                out.append((mid, (hi - lo) / 2, float(np.interp(mid, z, self.profile[:, 1]))))
        return out

    def outline(self, head_points: int = 16) -> np.ndarray:
        """(M, 2) height and radius of the whole outer surface, base rim to the top of the head."""
        join = self.head_centre - np.sqrt(self.head_radius ** 2 - self.profile[-1, 1] ** 2)
        stem = self.profile[self.profile[:, 0] < join]
        a0 = np.arcsin((join - self.head_centre) / self.head_radius)
        angles = np.linspace(a0, np.pi / 2, head_points)[:-1]
        head = np.column_stack([self.head_centre + self.head_radius * np.sin(angles),
                                self.head_radius * np.cos(angles)])
        return np.vstack([stem, head])

    def mesh(self, origin_height: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Closed triangle mesh of the piece: vertices (V, 3) in metres with z measured from `origin_height`
        above the base, and faces (F, 3) wound outward."""
        ring = self.outline()
        n, s = len(ring), SEGMENTS
        theta = np.linspace(0.0, 2 * np.pi, s, endpoint=False)
        verts = [[r * np.cos(t), r * np.sin(t), z] for z, r in ring for t in theta]
        bottom, top = len(verts), len(verts) + 1
        verts += [[0.0, 0.0, ring[0, 0]], [0.0, 0.0, self.height]]
        faces = []
        for i in range(n - 1):
            for j in range(s):
                a, b = i * s + j, i * s + (j + 1) % s
                c, d = a + s, b + s
                faces += [[a, b, d], [a, d, c]]
        for j in range(s):
            k = (j + 1) % s
            faces.append([bottom, k, j])
            faces.append([top, (n - 1) * s + j, (n - 1) * s + k])
        v = np.array(verts, dtype=np.float64)
        v[:, 2] -= origin_height
        return v, np.array(faces, dtype=np.int32)

    def volume(self) -> float:
        v, f = self.mesh()
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _mm(points) -> np.ndarray:
    return np.array(points, dtype=np.float64) / 1000.0


# Base disc and bevel, a slightly tapered body, a collar, a neck, and a ball head.
PAWN = Piece(
    name="pawn",
    profile=_mm([(0.0, 7.0), (2.5, 7.0), (4.0, 6.0), (6.0, 5.0), (8.0, 4.5), (24.0, 4.0), (25.0, 5.5), (27.0, 5.5),
                 (28.0, 3.4), (31.0, 3.4)]),
    head_centre=0.0345, head_radius=0.0055, grip_radius=0.0055,
)

PIECES = {"pawn": PAWN}


def write_stl(piece: Piece, path: Path) -> int:
    """Binary STL in millimetres, standing on its base at z = 0. Returns the number of triangles."""
    v, f = piece.mesh()
    v = (v * 1000.0).astype(np.float32)
    tri = v[f]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        out.write(f"vaucanson {piece.name}, mm".encode().ljust(80, b" "))
        out.write(struct.pack("<I", len(f)))
        for n, t in zip(normals, tri):
            out.write(struct.pack("<12fH", *n, *t.ravel(), 0))
    return len(f)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--piece", default="pawn", choices=sorted(PIECES))
    ap.add_argument("--stl", required=True, help="where to write the printable STL")
    args = ap.parse_args()
    piece = PIECES[args.piece]
    n = write_stl(piece, Path(args.stl))
    print(f"{piece.name}: {1000 * piece.height:.1f} mm tall, base {2000 * piece.base_radius:.1f} mm across, "
          f"{1e6 * piece.volume():.2f} cm^3, {1000 * PLA_DENSITY * piece.volume():.1f} g printed solid in PLA. "
          f"Wrote {n} triangles to {args.stl}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
