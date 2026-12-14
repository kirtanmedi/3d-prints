#!/usr/bin/env python3
"""
Stacking dispenser for 6 Chick-fil-A sauce cups, handed out one at a time.

Sauce cups stack upright in a tube, each sitting on the lid of the one below.
At the bottom, a front opening is just taller than one cup: pull the bottom cup
out the front (or push it out through the finger slot at the back), and the
rest of the stack drops down by one. The wall above the opening holds back the
second cup while the first one comes out. A window up the front shows which
sauces are left. The foot runs out in front, flush with the floor, so a cup
lands on it as it slides out. Load new cups from the open top.

Front view:                      Side view (front on the left):

      __________                        __________
     |  ______  |                      |          |
     | |      | |  <- window           |  cups    |
     | |      | |                      |  stack   |
     | |      | |                      |  here    |
     | |______| |                      |          |
     |          |                      |__        |
     |   ____   |  <- holds cup 2         |       |
     |  |    |  |                         |  ___  | <- finger slot
     |__|cup1|__|  <- open front       __|_|___|_|
   |________________|  <- foot        |__________|

The cup size (CUP_L x CUP_W at the lid, CUP_H tall) was measured with a tape
measure from a Garden Herb Ranch cup. Print the fit test (the bottom of the
dispenser, up to just above the opening) and check that a cup drops in and
slides out before printing the whole tower.

Writes to stl-files/cfa-sauce-dispenser/:
  cfa_sauce_dispenser.stl           the dispenser, standing upright, no supports
  cfa_sauce_dispenser_fit_test.stl  the bottom section only, to test with a cup

Needs: pip install manifold3d numpy
"""
import math
import os
import struct

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold

# ---------------- parameters (mm) ----------------
CUP_L     = 62.0    # cup length at the lid (left-right in the dispenser), measured ~2 7/16"
CUP_W     = 48.0    # cup width at the lid (front-back), measured ~1 7/8"
CUP_H     = 20.0    # cup height, lid included, measured ~3/4" plus the lid rim
CUP_R     = 4.0     # corner radius of the cup's lid, seen from above
COUNT     = 6       # cups the tube holds
CLEAR     = 1.25    # gap around the cup on each side
WALL      = 2.4     # tube wall thickness
FLOOR     = 3.0     # floor thickness (also the foot thickness)
HEADROOM  = 10.0    # extra height above the top cup
OPEN_GAP  = 2.0     # how much taller the front opening is than one cup
PUSH_W    = 30.0    # finger slot at the back: width
PUSH_H    = 16.0    #                          height
WINDOW_W  = 16.0    # width of the viewing window up the front
FOOT_SIDE = 5.0     # how far the foot sticks out at the sides and back
FOOT_FRONT = 12.0   # how far the foot sticks out at the front (cups land here)
EDGE      = 1.2     # outer edge rounding
CHAMFER   = 0.8     # chamfer on the edges of the openings
OUT_DIR   = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          "..", "..", "stl-files", "cfa-sauce-dispenser"))
SEG = 64
# -------------------------------------------------

IN_L = CUP_L + 2 * CLEAR
IN_W = CUP_W + 2 * CLEAR
OUT_L = IN_L + 2 * WALL
OUT_W = IN_W + 2 * WALL
HEIGHT = FLOOR + COUNT * CUP_H + HEADROOM
OPEN_TOP = FLOOR + CUP_H + OPEN_GAP           # top of the front opening


def arc(cx, cy, r, a0, a1, steps=12):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / steps)),
             cy + r * math.sin(math.radians(a0 + (a1 - a0) * k / steps)))
            for k in range(steps + 1)]


def puck(radius, h, edge, bottom_edge=0.0):
    """Disc from z = 0 to h with a rounded top (and optionally bottom) edge."""
    if bottom_edge > 0:
        pts = [(0, 0)] + arc(radius - bottom_edge, bottom_edge, bottom_edge, -90, 0)
    else:
        pts = [(0, 0), (radius, 0)]
    pts += arc(radius - edge, h - edge, edge, 0, 90) + [(0, h)]
    return Manifold.revolve(CrossSection([pts]), SEG)


def rounded_slab(x0, x1, y0, y1, h, corner, edge, bottom_edge=0.0):
    """Box from z = 0 to h with rounded corners and rounded top (and bottom) edges."""
    p = puck(corner, h, edge, bottom_edge)
    return Manifold.batch_hull([p.translate([x, y, 0])
                                for x in (x0 + corner, x1 - corner)
                                for y in (y0 + corner, y1 - corner)])


def rounded_rect(l, w, r):
    """2D rectangle centered on the origin with rounded corners."""
    return CrossSection.square([l - 2 * r, w - 2 * r], True).offset(r, JoinType.Round, 2.0, SEG)


def opening_shape(x0, x1, z0, z1, r):
    """2D opening (x, z) with rounded top corners and a square bottom."""
    pts = ([(x0, z0), (x1, z0)] + arc(x1 - r, z1 - r, r, 0, 90)
           + arc(x0 + r, z1 - r, r, 90, 180))
    return CrossSection([pts])


def slot_shape(w, z0, z1):
    """2D vertical slot (x, z) with fully rounded ends."""
    r = w / 2
    return CrossSection([arc(0, z0 + r, r, 180, 360) + arc(0, z1 - r, r, 0, 180)])


def wall_cut(shape, y_out, y_in, inner_chamfer=True):
    """Cut a hole through a wall between y_out and y_in, chamfering its faces.

    shape is drawn in (x, z). The wall can face either way (y_out < y_in or >).
    """
    def plate(cs, y):
        # extrude 0.01 thick along -y from y, after mapping (x, z) -> (x, y, z)
        return cs.extrude(0.01).rotate([90, 0, 0]).translate([0, y, 0])

    d = 1 if y_in > y_out else -1
    big = shape.offset(CHAMFER, JoinType.Round, 2.0, SEG)
    a, b = y_out - d * 0.01, y_out + d * CHAMFER
    c, e = y_in - d * CHAMFER, y_in + d * 0.02
    cut = Manifold.batch_hull([plate(big, a), plate(shape, b)])
    if not inner_chamfer:
        return cut + Manifold.batch_hull([plate(shape, b), plate(shape, e)])
    return (cut + Manifold.batch_hull([plate(shape, b), plate(shape, c)])
            + Manifold.batch_hull([plate(shape, c), plate(big, e)]))


def build():
    body = rounded_slab(-OUT_L / 2, OUT_L / 2, -OUT_W / 2, OUT_W / 2, HEIGHT,
                        CUP_R + WALL, EDGE, 0.6)
    foot = rounded_slab(-OUT_L / 2 - FOOT_SIDE, OUT_L / 2 + FOOT_SIDE,
                        -OUT_W / 2 - FOOT_FRONT, OUT_W / 2 + FOOT_SIDE,
                        FLOOR, CUP_R + WALL + 4, EDGE, 0.6)
    part = body + foot

    # the tube the cups stack in, with a chamfered rim at the top
    inner = rounded_rect(IN_L, IN_W, CUP_R)
    rim = inner.offset(CHAMFER + 0.4, JoinType.Round, 2.0, SEG)
    part -= inner.extrude(HEIGHT).translate([0, 0, FLOOR])
    part -= Manifold.batch_hull([inner.extrude(0.01).translate([0, 0, HEIGHT - CHAMFER - 0.4]),
                                 rim.extrude(0.01).translate([0, 0, HEIGHT + 0.01])])

    above_floor = Manifold.cube([OUT_L + 40, OUT_W + 40, HEIGHT], True).translate(
        [0, 0, FLOOR + HEIGHT / 2])
    # front opening: one cup tall, full width, so the bottom cup slides out
    # (cut back past the tube's rounded inside corners, so no lip catches the cup)
    front = opening_shape(-IN_L / 2 - 0.01, IN_L / 2 + 0.01, FLOOR - 2, OPEN_TOP, 5.0)
    part -= wall_cut(front, -OUT_W / 2, -IN_W / 2 + CUP_R, inner_chamfer=False) ^ above_floor
    # finger slot at the back, to push the bottom cup out
    back = opening_shape(-PUSH_W / 2, PUSH_W / 2, FLOOR - 2, FLOOR + PUSH_H, 6.0)
    part -= wall_cut(back, OUT_W / 2, IN_W / 2) ^ above_floor
    # viewing window up the front
    win = slot_shape(WINDOW_W, OPEN_TOP + 10.0, HEIGHT - 10.0)
    part -= wall_cut(win, -OUT_W / 2, -IN_W / 2)
    return part


def build_fit_test():
    """Bottom section of the dispenser, up to a little above the front opening."""
    top = OPEN_TOP + 6.0
    keep = Manifold.cube([OUT_L + 40, OUT_W + 60, top], True).translate([0, 0, top / 2])
    return build() ^ keep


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
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, part in (("cfa_sauce_dispenser.stl", build()),
                       ("cfa_sauce_dispenser_fit_test.stl", build_fit_test())):
        write_stl(os.path.join(OUT_DIR, name), part, "Sauce cup dispenser")
        report(name, part)
