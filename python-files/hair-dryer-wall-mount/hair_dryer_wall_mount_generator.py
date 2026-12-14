#!/usr/bin/env python3
r"""
Wall cradle for the InfinitiPRO by Conair 1875W AC-motor hair dryer (Amazon B0CSLX3Z3F).

A shelf sticks out from a flat wall plate. It has a U-slot open at the front: drop
the handle into the slot and the dryer's barrel rests on top of the two arms. Two
side gussets under the shelf take the load and leave the middle open for the
handle and cord to hang straight down.

Side view (wall on the left):            Top view (wall at the bottom):

    |________________________                 ______          ______
    |________________________|  <- shelf     |      |  slot  |      |
    |  \ gusset                              |  arm |        |  arm |
    |    \                                   |      \________/      |
    |      \                                 |______________________|
    |________\                               wall plate
    |
    |_  <- wall plate (flat back for adhesive strips)

Every edge is rounded with the same radius (E_EDGE) by building each convex piece
shrunk by E_EDGE and then sweeping a sphere over it.

Conair doesn't publish handle sizes. The slot (SLOT_W) is sized to clear the top
of the handle, where it meets the body, but stay well narrower than the barrel. Print the
fit-test slice first and drop the handle into it. The handle should slide in
easily and the barrel should sit on both arms. If not, change SLOT_W.

Mounting: by default the back is plain and flat, for two Command large strips or
VHB tape. Set SCREWS = True to add two countersunk holes.

Writes to stl-files/hair-dryer-wall-mount/:
  hair_dryer_wall_mount.stl           the mount, lying on its flat back, ready to print
  hair_dryer_wall_mount_fit_test.stl  a 4 mm thin slice of the shelf, to test the slot

PLA is strong enough for a 2 lb dryer (peak stress about 1 MPa, over 10x margin). Use PETG or ASA
if the dryer will often go on the mount hot, because PLA softens at about 57 C.

Needs: pip install manifold3d numpy
"""
import math
import os
import struct

import numpy as np
from manifold3d import Manifold

# ---------------- parameters (mm) ----------------
# Installed coordinates: x along the wall, y out from the wall (wall face y = 0),
# z up (shelf top z = 0).
WIDTH     = 110.0   # shelf and plate width, along the wall
DEPTH     = 90.0    # how far the shelf sticks out from the wall
SLOT_W    = 48.0    # slot width; must clear the handle top but not the barrel (~80)
SLOT_BACK = 28.0    # wall face to the back of the slot; keeps the barrel off the wall
SHELF_T   = 10.0    # shelf thickness
PLATE_T   = 6.0     # wall plate thickness
PLATE_H   = 100.0   # wall plate height, measured down from the shelf top
GUSSET_T  = 9.0     # gusset thickness
GUSSET_L  = 75.0    # how far the gussets reach along the shelf underside
GUSSET_H  = 72.0    # how far the gussets reach down the wall plate
COVE      = 10.0    # 45 deg fillet where the shelf meets the plate
R_FRONT   = 16.0    # plan radius of the shelf's outer front corners
R_MOUTH   = 7.0     # plan radius at the slot's mouth, so the handle drops in easily
R_PLATE   = 12.0    # radius of the wall plate's corners, seen from the front
E_EDGE    = 2.0     # edge rounding everywhere
SCREWS    = False   # True: two countersunk holes for #8 / 4 mm screws
SCREW_D   = 4.5
SCREW_HEAD_D = 9.0
FIT_T     = 4.0     # thickness of the fit-test slice
OUT_DIR   = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "..", "..", "stl-files", "hair-dryer-wall-mount"))
SPHERE_SEG = 24
ARC_STEPS = 10
# -------------------------------------------------

R = E_EDGE
W2 = WIDTH / 2
SLOT_R = SLOT_W / 2
Y_SLOT_C = SLOT_BACK + SLOT_R            # center of the slot's round end
_BALL = Manifold.sphere(R, SPHERE_SEG)


def arc(cx, cy, r, a0, a1, steps=ARC_STEPS):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / steps)),
             cy + r * math.sin(math.radians(a0 + (a1 - a0) * k / steps)))
            for k in range(steps + 1)]


def rounded(points):
    """Sphere-swept hull of a convex point cloud: the shape grown by R with round edges."""
    return Manifold.batch_hull([_BALL.translate(list(p)) for p in points])


def plan_piece(xy, z0, z1):
    """Convex plan polygon (x, y) between heights z0 and z1, grown by R."""
    return rounded([(x, y, z) for x, y in xy for z in (z0 + R, z1 - R)])


def side_piece(yz, x0, x1):
    """Convex side profile (y, z) between x0 and x1, grown by R."""
    return rounded([(x, y, z) for y, z in yz for x in (x0 + R, x1 - R)])


def arm(sign, z0, z1):
    """One shelf arm, beside the slot, from the wall to the front edge. Shrunk by R."""
    xo, xi = W2 - R, SLOT_R + R                       # outer / inner edge
    y0, y1 = R, DEPTH - R
    ro, rm = R_FRONT - R, R_MOUTH - R
    pts = ([(xi, y0), (xo, y0)]
           + arc(xo - ro, y1 - ro, ro, 0, 90)          # outer front corner
           + arc(xi + rm, y1 - rm, rm, 90, 180))       # corner at the slot mouth
    return plan_piece([(sign * x, y) for x, y in pts], z0, z1)


def shelf(z0, z1):
    """Shelf from z0 to z1: two arms plus the strip behind the slot's round end."""
    m = arm(1, z0, z1) + arm(-1, z0, z1)
    # Strip behind the slot, split into convex slices that follow the round end.
    rs = SLOT_R + R
    ring = arc(0, Y_SLOT_C, rs, 180, 360, 24)
    for (xa, ya), (xb, yb) in zip(ring, ring[1:]):
        m += plan_piece([(xa, ya), (xb, yb), (xb, R), (xa, R)], z0, z1)
    return m


def wall_plate():
    """Flat plate against the wall (y = 0 .. PLATE_T), with rounded corners seen from the front."""
    rc = R_PLATE - R
    corners = []
    for cx, cz, a0 in ((W2 - R - rc, -R - rc, 0), (-W2 + R + rc, -R - rc, 90),
                       (-W2 + R + rc, -PLATE_H + R + rc, 180), (W2 - R - rc, -PLATE_H + R + rc, 270)):
        corners += arc(cx, cz, rc, a0, a0 + 90, 6)
    # the top corners sit under the shelf; keep them square so the shelf meets them cleanly
    corners = [(x, z) for x, z in corners if z < -R - rc] + [(W2 - R, -R), (-W2 + R, -R)]
    return rounded([(x, y, z) for x, z in corners for y in (R, PLATE_T - R)])


def gusset(sign):
    """Triangular brace under the shelf, flush with the outer edge."""
    zt = -SHELF_T / 2                       # starts inside the shelf
    yz = [(R, zt), (GUSSET_L - R, zt), (R, -SHELF_T - GUSSET_H + R)]
    x0, x1 = W2 - GUSSET_T, W2
    if sign < 0:
        x0, x1 = -x1, -x0
    return side_piece(yz, x0, x1)


def cove():
    """45 deg fillet along the joint under the shelf, between the gussets."""
    zb = -SHELF_T + R
    yz = [(R, zb + 1), (R + COVE, zb + 1), (R, zb - COVE)]
    return side_piece(yz, -W2 + GUSSET_T - 1, W2 - GUSSET_T + 1)


def screw_holes():
    holes = Manifold()
    for x in (-30.0, 30.0):
        shaft = Manifold.cylinder(PLATE_T + 2, SCREW_D / 2, SCREW_D / 2, 32)
        head = Manifold.cylinder(SCREW_HEAD_D / 2, SCREW_D / 2, SCREW_HEAD_D / 2 + 0.01, 32)
        hole = (shaft.translate([0, 0, -1])
                + head.translate([0, 0, PLATE_T - SCREW_HEAD_D / 2 + 0.01]))
        # cylinder axis z -> y (out of the wall)
        holes += hole.rotate([-90, 0, 0]).translate([x, 0, -SHELF_T - GUSSET_H * 0.55])
    return holes


def build_mount():
    m = shelf(-SHELF_T, 0) + wall_plate() + gusset(1) + gusset(-1) + cove()
    if SCREWS:
        m -= screw_holes()
    return m


def build_fit_test():
    return shelf(0, FIT_T)


def on_back(m):
    """Print orientation: the flat back (y = 0) on the bed, shelf pointing up."""
    m = m.rotate([-90, 0, 0])               # y -> z
    lo = m.bounding_box()[:3]
    return m.translate([-lo[0], -lo[1], -lo[2]])


def on_bed(m):
    lo = m.bounding_box()[:3]
    return m.translate([-lo[0], -lo[1], -lo[2]])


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


def report(name, m):
    lo, hi = m.bounding_box()[:3], m.bounding_box()[3:]
    size = " x ".join(f"{h - l:.1f}" for l, h in zip(lo, hi))
    print(f"wrote {name}: {size} mm, {m.volume() / 1000:.1f} cm^3, "
          f"genus {m.genus()}, {m.status()}")


if __name__ == "__main__":
    parts = (
        ("hair_dryer_wall_mount.stl", on_back(build_mount())),
        ("hair_dryer_wall_mount_fit_test.stl", on_bed(build_fit_test())),
    )
    for name, part in parts:
        write_stl(os.path.join(OUT_DIR, name), part, "Hair dryer wall mount")
        report(name, part)
