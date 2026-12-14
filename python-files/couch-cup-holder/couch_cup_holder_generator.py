#!/usr/bin/env python3
r"""
Couch armrest cup holder: a saddle that sits over the arm, with a cup ring on one side.

The saddle drapes over the armrest. The cup ring hangs off one side, so the cup
sits lower than the armrest top and is harder to knock over. The side away from
the cup tilts slightly inward (TILT) and pinches the upholstery, so the saddle
stays put when a heavy cup pulls on the other side. To fit either arm of the
couch, or the inside or outside of an arm, just turn the part around.

Front view (looking along the armrest):

     ________________________________ ______________
    /  ____________________________  |    ______    |
   |  /                            \ |   |      |   |
   | |                              ||   | can  |   |
   | |          armrest             ||   |      |   |
    \ \         (ARM_W)             ||   |______|   |  <- flat, closed floor
     \_\                            ||______________|
       ^ tilted flap pinches         ^ straight flap, shared with the ring

The ring is sized to just fit a 12 oz can (66 mm). It has a flat, closed floor
with no drain hole, so spills stay in the holder and off the carpet. The part
prints upside down (top face on the bed), so the top surface gets the smooth bed
finish. Turn on supports (build plate only): they fill the cup and hold up the floor,
and come out through the open rim.

ARM_W comes from a photo of a tape measure (about 5 3/8 in across the top).
Upholstery squashes, so the saddle's inner width equals the measured width and
the tilted flap does the gripping. Print the fit-test slice first. If it's loose,
lower ARM_W. If it won't go on, raise it.

Writes to stl-files/couch-cup-holder/:
  couch_cup_holder.stl           the holder, upside down, ready to print
  couch_cup_holder_fit_test.stl  a 12 mm slice of the saddle, to test on the arm

Needs: pip install manifold3d numpy
"""
import math
import os
import struct

import numpy as np
from manifold3d import CrossSection, Manifold

# ---------------- parameters (mm) ----------------
# x across the armrest, y along it, z up; armrest top is z = 0.
ARM_W     = 136.0   # armrest width across the top (about 5 3/8 in)
FLAP_D    = 70.0    # how far the flaps reach down the sides
TILT      = 4.0     # how far the gripping flap's tip leans in toward the arm
T         = 4.5     # flap and top thickness
LEN       = 100.0   # length along the armrest
R_IN      = 14.0    # inside corner radius, to hug the rounded edges of the arm
CUP_D     = 69.0    # ring inner diameter: a 12 oz can is 66 mm, plus room for print tolerance
CUP_DEPTH = 52.0    # rim to floor
RING_T    = 3.5     # ring wall thickness
FLOOR_T   = 3.0     # floor thickness
E_EDGE    = 1.5     # edge rounding (a 45 deg chamfer on the top face's edges)
BEVEL     = 8.0     # 45 deg bevel on the outer top corner of the gripping side
RIM_C     = 1.0     # chamfer on the cup rim's top edges
FIT_LEN   = 12.0    # length of the fit-test slice
OUT_DIR   = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "..", "..", "stl-files", "couch-cup-holder"))
SEG = 96
# -------------------------------------------------

W2 = ARM_W / 2
XO = W2 + T                              # outer face of the straight flap
R_I = CUP_D / 2
R_O = R_I + RING_T
X_CUP = XO + R_I                         # ring centre: the cup wall is the flap's outer face
e = E_EDGE


def fillet(pts, steps=10):
    """Round each corner of a polygon; pts are (x, y, radius)."""
    out = []
    n = len(pts)
    for i in range(n):
        px, py, _ = pts[i - 1]
        cx, cy, r = pts[i]
        nx, ny, _ = pts[(i + 1) % n]
        a = np.array([px - cx, py - cy]); la = np.linalg.norm(a); a /= la
        b = np.array([nx - cx, ny - cy]); lb = np.linalg.norm(b); b /= lb
        theta = math.acos(max(-1.0, min(1.0, float(a @ b))))
        if r <= 0:
            out.append((cx, cy))
            continue
        t = min(r / math.tan(theta / 2), la * 0.5, lb * 0.5)
        r = t * math.tan(theta / 2)
        p1 = np.array([cx, cy]) + a * t
        p2 = np.array([cx, cy]) + b * t
        bis = (a + b) / np.linalg.norm(a + b)
        ctr = np.array([cx, cy]) + bis * (r / math.sin(theta / 2))
        a1 = math.atan2(*(p1 - ctr)[::-1])
        a2 = math.atan2(*(p2 - ctr)[::-1])
        da = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
        out += [(ctr[0] + r * math.cos(a1 + da * k / steps),
                 ctr[1] + r * math.sin(a1 + da * k / steps)) for k in range(steps + 1)]
    return out


def xz_prism(cs, y0, y1):
    """Extrude a CrossSection drawn in (x, z) along Y, from y0 to y1."""
    m = cs.extrude(y1 - y0)                              # (x, z, y)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, y0], [0, 1, 0, 0]], dtype=float)
    return m.transform(swap)


def saddle_profile():
    """Upside-down U, seen looking along the arm. The -x flap tilts in and grips."""
    tip = 1.8
    return fillet([
        (XO, -FLAP_D, tip), (W2, -FLAP_D, tip),                   # straight flap tip
        (W2, 0, R_IN), (-W2, 0, R_IN),                            # inside, over the arm
        (-W2 + TILT, -FLAP_D, tip), (-XO + TILT, -FLAP_D, tip),   # gripping flap tip
        # 45 deg bevel, not a big round: a round here would overhang right at the bed
        (-XO, T - BEVEL, 3.0), (-XO + BEVEL, T, 0),
        (XO, T, e),                                               # top, cup side
    ])


def edge_tool():
    """Round below, 45 deg cone on top. Sweeping it over the shrunk saddle rounds
    every edge except those on the top face, which get a 45 deg chamfer instead.
    The top face prints on the bed, and a chamfer prints cleanly there; a round would
    start as a thin sliver and curl or string."""
    hemi = Manifold.sphere(e, 16) ^ Manifold.cube([2 * e, 2 * e, e]).translate([-e, -e, -e])
    apex = Manifold.sphere(0.01, 4).translate([0, 0, e - 0.01])
    return Manifold.batch_hull([hemi, apex])


def saddle(length):
    """Saddle, shrunk by E_EDGE, then grown back with edge_tool()."""
    core = CrossSection([saddle_profile()[::-1]]).offset(-e)   # drawn clockwise
    return xz_prism(core, e, length - e).minkowski_sum(edge_tool())


def cup_ring():
    z_top = T
    z_floor = z_top - CUP_DEPTH
    z_bot = z_floor - FLOOR_T
    prof = fillet([
        (0, z_bot, 0), (R_O, z_bot, 8.0),
        # chamfers on the rim: it's on the bed, so it needs a wide flat first layer
        (R_O, z_top - RIM_C, 0), (R_O - RIM_C, z_top, 0),
        (R_I + RIM_C, z_top, 0), (R_I, z_top - RIM_C, 0),
        (R_I, z_floor, 3.0), (0, z_floor, 0),
    ])
    return Manifold.revolve(CrossSection([prof]), SEG).translate([X_CUP, LEN / 2, 0])


def build_holder():
    return saddle(LEN) + cup_ring()


def upside_down(m):
    """Print orientation: the top face (z = T) on the bed."""
    m = m.rotate([180, 0, 0])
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
        ("couch_cup_holder.stl", upside_down(build_holder())),
        ("couch_cup_holder_fit_test.stl", upside_down(saddle(FIT_LEN))),
    )
    for name, part in parts:
        write_stl(os.path.join(OUT_DIR, name), part, "Couch armrest cup holder")
        report(name, part)
