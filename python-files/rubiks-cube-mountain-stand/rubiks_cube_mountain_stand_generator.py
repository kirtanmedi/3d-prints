#!/usr/bin/env python3
r"""
Low-poly mountain stand for a Rubik's cube, which balances on one corner at the summit.

The mountain is one steep, faceted peak with ridges running from the top down to
buttresses at the base, made of big flat triangles. The cube sits where the
summit would be: its bottom corner drops into a pocket in the peak and centers
itself on its three faces, with its long diagonal pointing straight up. The
mountain's slopes rise right up to meet the cube, so the cube reads as the
mountain's peak.

The pocket is the shape of the cube's corner, so it holds any size of cube: a
2x2, a 3x3 or a speedcube.

Side view:
                 /\
                /  \
               /cube\
               \    /
            /\  \  /  /\         <- slopes rise to meet the cube
           /  \/ \/ \/  \
          /  ridges and   \
         /    buttresses   \
        |____________________|    <- short vertical skirt at the base

How it's built: a low-poly height map on a polar grid (rings around the summit,
spokes down the slopes), with every point jittered so the triangles come out
irregular. Ridges along a few spokes stand proud, and the gullies between them
sink. Every surface faces up, so it prints without supports. Change SEED for a
different mountain.

Writes to stl-files/rubiks-cube-mountain-stand/:
  rubiks_cube_mountain_stand.stl   upright, ready to print, no supports

Needs: pip install manifold3d numpy
"""
import math
import os
import struct

import numpy as np
from manifold3d import Manifold, Mesh

# ---------------- parameters (mm) ----------------
CUBE      = 57.0    # cube edge length (standard 3x3); only used for the preview height
TIP_Z     = 27.0    # height of the cube's bottom corner above the bed
PEAK_Z    = 70.0    # where the summit would be without the cube (the cube replaces it)
BASE_R    = 28.0    # mountain radius at the base (56 mm across, about a cube's width)
SKIRT     = 2.0     # height of the vertical skirt around the base
PROFILE   = 1.25    # slope shape: higher = steeper summit and a wider, flatter foot
RIDGES    = 5       # number of main ridges running down from the summit
RIDGE_UP  = 0.38    # how far ridges stand out above the gullies (fraction of height)
RINGS     = 6       # rings of facets from summit to base (fewer = chunkier low-poly)
SPOKES    = 18      # facets around the mountain
JITTER    = 0.35    # how irregular the facets are (0 = a regular grid)
SEED      = 5       # change for a different (but repeatable) mountain
YAW       = 20.0    # turn the cube around its diagonal (degrees)
COLLAR_Z  = 7.0     # the pocket is enclosed at least this high above the cube's corner
COLLAR_R  = 12.5    # collar radius at that height; keeps the pocket rim thick
OUT_DIR   = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          "..", "..", "stl-files", "rubiks-cube-mountain-stand"))
# -------------------------------------------------

rng = np.random.default_rng(SEED)      # reseeded in build(), so every build matches
RIDGE_ANGLES = (np.arange(RIDGES) + rng.uniform(-0.3, 0.3, RIDGES)) * 2 * math.pi / RIDGES
RIDGE_WIDTH = rng.uniform(0.18, 0.32, RIDGES)          # radians
RIDGE_REACH = rng.uniform(0.75, 1.0, RIDGES)           # how far down each ridge runs


def ridginess(theta):
    """0 in a gully, about 1 on a ridge line."""
    d = (theta - RIDGE_ANGLES + math.pi) % (2 * math.pi) - math.pi
    return np.max(np.exp(-(d / RIDGE_WIDTH) ** 2) * RIDGE_REACH)


def base_radius(theta):
    """Ragged footprint: ridges push out into buttresses at the base."""
    return BASE_R * (0.88 + 0.12 * ridginess(theta))


def height(u, theta):
    """Height at fraction u (0 = summit axis, 1 = base edge) of the way down."""
    ridge = ridginess(theta)
    shape = (1 - u) ** PROFILE
    # ridges stand proud mid-slope and fade out near the top and at the foot
    lift = 1 + RIDGE_UP * (ridge - 0.45) * math.sin(math.pi * min(u * 1.15, 1.0))
    return SKIRT + (PEAK_Z - SKIRT) * shape * lift


def mountain():
    """Watertight low-poly mountain: jittered polar height map plus a flat bottom."""
    verts = [[0.0, 0.0, PEAK_Z]]                        # 0: summit
    ring_idx = []
    for i in range(1, RINGS + 1):
        ids = []
        for j in range(SPOKES):
            last = i == RINGS
            du = 0.0 if last else rng.uniform(-JITTER, JITTER) * 0.5 / RINGS
            u = min(max((i / RINGS) ** 1.1 + du, 0.02), 1.0)
            th = (j + rng.uniform(-JITTER, JITTER) * 0.5) * 2 * math.pi / SPOKES
            r = u * base_radius(th)
            z = SKIRT if last else height(u, th) + rng.uniform(-1.0, 1.0) * BASE_R / 25 * (0.4 + u)
            ids.append(len(verts))
            verts.append([r * math.cos(th), r * math.sin(th), z])
        ring_idx.append(ids)
    # skirt: the base ring again, dropped to the bed
    skirt = []
    for vid in ring_idx[-1]:
        x, y, _ = verts[vid]
        skirt.append(len(verts))
        verts.append([x, y, 0.0])
    bottom = len(verts)
    verts.append([0.0, 0.0, 0.0])

    tris = []
    n = SPOKES
    for j in range(n):                                   # summit fan
        tris.append([0, ring_idx[0][j], ring_idx[0][(j + 1) % n]])
    for i in range(RINGS - 1):                           # rings, split along random diagonals
        a, b = ring_idx[i], ring_idx[i + 1]
        for j in range(n):
            k = (j + 1) % n
            if rng.random() < 0.5:
                tris += [[a[j], b[j], b[k]], [a[j], b[k], a[k]]]
            else:
                tris += [[a[j], b[j], a[k]], [a[k], b[j], b[k]]]
    a, b = ring_idx[-1], skirt                           # vertical skirt
    for j in range(n):
        k = (j + 1) % n
        tris += [[a[j], b[j], b[k]], [a[j], b[k], a[k]]]
    for j in range(n):                                   # flat bottom
        tris.append([bottom, skirt[(j + 1) % n], skirt[j]])

    mesh = Mesh(vert_properties=np.array(verts, dtype=np.float32),
                tri_verts=np.array(tris, dtype=np.uint32))
    return Manifold(mesh)


def cube_on_corner(size):
    """The cube, standing on one corner at (0, 0, TIP_Z), long diagonal vertical."""
    e3 = np.array([1, 1, 1]) / math.sqrt(3)            # diagonal -> straight up
    e1 = np.array([1, -1, 0]) / math.sqrt(2)
    e2 = np.cross(e3, e1)
    yaw = math.radians(YAW)
    rot = np.array([[math.cos(yaw), -math.sin(yaw), 0],
                    [math.sin(yaw), math.cos(yaw), 0],
                    [0, 0, 1]]) @ np.array([e1, e2, e3])
    m = np.hstack([rot, [[0], [0], [TIP_Z]]])
    return Manifold.cube([size] * 3).transform(m)


def collar():
    """Faceted frustum around the summit, so the pocket rim never gets thin in a gully."""
    pts = []
    # runs down to the bed, steep enough to stay inside the slopes except in the gullies
    for r, z, n in ((COLLAR_R, TIP_Z + COLLAR_Z, 9), (BASE_R * 0.85, 0.0, 11)):
        for k in range(n):
            a = 2 * math.pi * (k + rng.uniform(-0.3, 0.3)) / n
            rr = r * (1 + rng.uniform(-0.08, 0.08))
            pts.append([rr * math.cos(a), rr * math.sin(a), z])
    return Manifold.hull_points(np.array(pts))


def build():
    global rng
    rng = np.random.default_rng(SEED + 1)
    # The pocket is cut with a big cube: only its corner matters, so it fits any cube.
    return (mountain() + collar()) - cube_on_corner(150.0)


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
    write_stl(os.path.join(OUT_DIR, "rubiks_cube_mountain_stand.stl"), part,
              "Rubik's cube mountain stand")
    lo, hi = part.bounding_box()[:3], part.bounding_box()[3:]
    size = " x ".join(f"{h - l:.1f}" for l, h in zip(lo, hi))
    print(f"wrote rubiks_cube_mountain_stand.stl: {size} mm, {part.volume() / 1000:.1f} cm^3, "
          f"genus {part.genus()}, {part.status()}")
    print(f"cube corner at {TIP_Z:.1f} mm; with a {CUBE:.0f} mm cube the top is at "
          f"{TIP_Z + CUBE * math.sqrt(3):.1f} mm")
