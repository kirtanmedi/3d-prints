#!/usr/bin/env python3
r"""
Low-poly mountain range that holds two Rubik's cubes, each balanced on one corner.

Three faceted peaks are merged into one range, set out in a triangle: two at the
back and one in front, between them. Each back peak holds a cube where its summit
would be: the cube's bottom corner drops into a pocket and centers itself on its
three faces, long diagonal pointing straight up, and the slopes rise to meet it,
so the cube reads as the peak. The front peak is a whole mountain with a pointed
summit, the biggest of the three, and its base fills the gap between the back two.
A low ridge behind it (the saddle) joins the back peaks into one range.
The back peaks sit at slightly different heights (TIP_Z_LEFT and TIP_Z_RIGHT), so
the cubes are staggered like real summits.

The cubes stand CUBE_GAP apart (seen from the front), turned so their flat sides
face each other. That keeps the range as narrow as it can be.

Top view:                               Front view:

     ___           ___                    [cube]        [cube]
    /   \_________/   \                    \  /    /\    \  /
   | cube |       | cube|                 /\\/\   /  \   /\/\
    \___/  \     / \___/                 /    \  /    \ /    \
           |front|                      /  back \/front\/ back \
            \___/                      |_______________________|

How it's built: each peak is a low-poly height map on a polar grid (the same
method as rubiks_cube_mountain_stand_generator.py), with every point jittered so
the triangles come out irregular. The three are merged, then the two cube
pockets are cut. Every surface faces up, so it prints without supports. Change
SEED for a different range.

The pockets are the shape of a cube's corner, so they hold any cube up to
CUBE + 6 mm; CUBE also sets the spacing between the two.

Writes to stl-files/rubiks-cube-mountain-stand/:
  rubiks_cube_double_mountain_stand.stl   upright, ready to print, no supports

Needs: pip install manifold3d numpy
"""
import math
import os
import struct

import numpy as np
from manifold3d import Manifold, Mesh

# ---------------- parameters (mm) ----------------
CUBE        = 57.0    # cube edge length (standard 3x3); sets the spacing between the cubes
CUBE_GAP    = 15.0    # gap between the two cubes, seen from the front
TIP_Z_LEFT  = 27.0    # height of the left cube's bottom corner above the bed
TIP_Z_RIGHT = 33.0    # height of the right cube's bottom corner (different = staggered)
BACK_Y      = 10.0    # how far back the two cube peaks sit
BACK_R      = 46.0    # base radius of each cube peak
BACK_RISE   = 43.0    # how far above the cube's corner the back summits would be
FRONT_Y     = -34.0   # how far forward the front peak sits
FRONT_R     = 52.0    # base radius of the front peak (it fills the gap between the back two)
FRONT_Z     = 74.0    # height of the front peak's summit
SADDLE_Z    = 34.0    # height of the low ridge that joins the two back peaks behind the front one
SADDLE_R    = 42.0    # base radius of that ridge
SKIRT       = 2.0     # height of the vertical skirt around the base
RINGS       = 7       # rings of facets from summit to base (fewer = chunkier low-poly)
SPOKES      = 20      # facets around each peak
JITTER      = 0.35    # how irregular the facets are (0 = a regular grid)
SEED        = 11      # change for a different (but repeatable) range
YAW         = 0.0     # turn both cubes around their diagonals (0 = flat sides face each other)
COLLAR_Z    = 7.0     # each pocket is enclosed at least this high above the cube's corner
COLLAR_R    = 12.5    # collar radius at that height; keeps the pocket rim thick
OUT_DIR     = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            "..", "..", "stl-files", "rubiks-cube-mountain-stand"))
# -------------------------------------------------

# Cube on its corner, seen from the front: half its width is its hexagon's inradius
# (flat sides facing) at YAW = 0, so the axes sit one cube width plus the gap apart.
CUBE_HALF_W = CUBE * math.sqrt(2.0 / 3.0) * math.sqrt(3) / 2
BACK_X = CUBE_HALF_W + CUBE_GAP / 2
CUTTER = CUBE + 6.0      # pockets are cut with a slightly bigger cube, so bigger cubes fit too


def peak(cx, cy, base_r, peak_z, ridges, profile, ridge_up, rng):
    """Watertight low-poly mountain centered on (cx, cy), summit at peak_z."""
    ridge_ang = (np.arange(ridges) + rng.uniform(-0.3, 0.3, ridges)) * 2 * math.pi / ridges
    ridge_w = rng.uniform(0.18, 0.32, ridges)
    ridge_reach = rng.uniform(0.75, 1.0, ridges)

    def ridginess(theta):
        d = (theta - ridge_ang + math.pi) % (2 * math.pi) - math.pi
        return np.max(np.exp(-(d / ridge_w) ** 2) * ridge_reach)

    def height(u, theta):
        lift = 1 + ridge_up * (ridginess(theta) - 0.45) * math.sin(math.pi * min(u * 1.15, 1.0))
        return SKIRT + (peak_z - SKIRT) * (1 - u) ** profile * lift

    verts = [[cx, cy, peak_z]]
    rings = []
    for i in range(1, RINGS + 1):
        ids = []
        last = i == RINGS
        for j in range(SPOKES):
            du = 0.0 if last else rng.uniform(-JITTER, JITTER) * 0.5 / RINGS
            u = min(max((i / RINGS) ** 1.1 + du, 0.02), 1.0)
            th = (j + rng.uniform(-JITTER, JITTER) * 0.5) * 2 * math.pi / SPOKES
            r = u * base_r * (0.88 + 0.12 * ridginess(th))       # ridges push out at the base
            z = SKIRT if last else height(u, th) + rng.uniform(-1, 1) * base_r / 25 * (0.4 + u)
            ids.append(len(verts))
            verts.append([cx + r * math.cos(th), cy + r * math.sin(th), z])
        rings.append(ids)
    skirt = []
    for vid in rings[-1]:
        x, y, _ = verts[vid]
        skirt.append(len(verts))
        verts.append([x, y, 0.0])
    bottom = len(verts)
    verts.append([cx, cy, 0.0])

    n = SPOKES
    tris = [[0, rings[0][j], rings[0][(j + 1) % n]] for j in range(n)]
    for i in range(RINGS - 1):
        a, b = rings[i], rings[i + 1]
        for j in range(n):
            k = (j + 1) % n
            if rng.random() < 0.5:
                tris += [[a[j], b[j], b[k]], [a[j], b[k], a[k]]]
            else:
                tris += [[a[j], b[j], a[k]], [a[k], b[j], b[k]]]
    for j in range(n):
        k = (j + 1) % n
        tris += [[rings[-1][j], skirt[j], skirt[k]], [rings[-1][j], skirt[k], rings[-1][k]]]
        tris.append([bottom, skirt[k], skirt[j]])
    return Manifold(Mesh(vert_properties=np.array(verts, dtype=np.float32),
                         tri_verts=np.array(tris, dtype=np.uint32)))


def collar(cx, cy, tip_z, base_r, rng):
    """Faceted frustum around a pocket, so its rim never gets thin in a gully."""
    pts = []
    for r, z, n in ((COLLAR_R, tip_z + COLLAR_Z, 9), (base_r * 0.85, 0.0, 11)):
        for k in range(n):
            a = 2 * math.pi * (k + rng.uniform(-0.3, 0.3)) / n
            rr = r * (1 + rng.uniform(-0.08, 0.08))
            pts.append([cx + rr * math.cos(a), cy + rr * math.sin(a), z])
    return Manifold.hull_points(np.array(pts))


def cube_on_corner(size, x, y, tip_z):
    """A cube standing on one corner at (x, y, tip_z), long diagonal vertical."""
    e3 = np.array([1, 1, 1]) / math.sqrt(3)
    e1 = np.array([1, -1, 0]) / math.sqrt(2)
    e2 = np.cross(e3, e1)
    yaw = math.radians(YAW)
    rot = np.array([[math.cos(yaw), -math.sin(yaw), 0],
                    [math.sin(yaw), math.cos(yaw), 0],
                    [0, 0, 1]]) @ np.array([e1, e2, e3])
    return Manifold.cube([size] * 3).transform(np.hstack([rot, [[x], [y], [tip_z]]]))


CUBES = ((-BACK_X, BACK_Y, TIP_Z_LEFT), (BACK_X, BACK_Y, TIP_Z_RIGHT))


def build():
    rng = np.random.default_rng(SEED)
    parts = []
    for x, y, tip in CUBES:
        parts.append(peak(x, y, BACK_R, tip + BACK_RISE, 5, 1.25, 0.38, rng))
        parts.append(collar(x, y, tip, BACK_R, rng))
    front = peak(0.0, FRONT_Y, FRONT_R, FRONT_Z, 6, 1.1, 0.32, rng)
    saddle = peak(0.0, BACK_Y + 6.0, SADDLE_R, SADDLE_Z, 4, 1.6, 0.30, rng)
    cutters = [cube_on_corner(CUTTER, x, y, tip) for x, y, tip in CUBES]
    for name, m in (("front peak", front), ("saddle", saddle)):
        clash = sum((m ^ c).volume() for c in cutters)
        assert clash < 1.0, f"the {name} runs into a cube ({clash:.0f} mm^3); lower or move it"
    return Manifold.batch_boolean(parts + [front, saddle], 0) - Manifold.batch_boolean(cutters, 0)


def cubes():
    """The two cubes in place, for previews."""
    return [cube_on_corner(CUBE, x, y, tip) for x, y, tip in CUBES]


def write_stl(path, m, header):
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    t = np.asarray(mesh.tri_verts)
    tri = v[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    with open(path, "wb") as f:
        f.write(header.encode().ljust(80, b" "))
        f.write(struct.pack("<I", len(t)))
        for i in range(len(t)):
            f.write(struct.pack("<12fH", *n[i], *tri[i].ravel(), 0))


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    part = build()
    name = "rubiks_cube_double_mountain_stand.stl"
    write_stl(os.path.join(OUT_DIR, name), part, "Rubik's cube double mountain stand")
    lo, hi = part.bounding_box()[:3], part.bounding_box()[3:]
    size = " x ".join(f"{h - l:.1f}" for l, h in zip(lo, hi))
    print(f"wrote {name}: {size} mm, {part.volume() / 1000:.1f} cm^3, "
          f"genus {part.genus()}, {part.status()}")
    print(f"cube axes {2 * BACK_X:.1f} mm apart; corners at {TIP_Z_LEFT:.0f} and "
          f"{TIP_Z_RIGHT:.0f} mm; with {CUBE:.0f} mm cubes the tops are at "
          f"{TIP_Z_LEFT + CUBE * math.sqrt(3):.0f} and {TIP_Z_RIGHT + CUBE * math.sqrt(3):.0f} mm")
