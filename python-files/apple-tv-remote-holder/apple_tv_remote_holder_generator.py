#!/usr/bin/env python3
"""
Hidden under-table holder for the Apple TV Siri Remote (2021+ aluminum: 136 x 35 x 9.25 mm).

A low channel sticks with adhesive tape to the underside of a coffee table. Its open end
faces the table edge, and the remote slides in and out like a drawer. The table
itself forms the ceiling of the channel. A thumb notch in the floor at the open end
and a few mm of remote sticking out make it easy to pull back out.

Cross-section (in use, table on top):

    ===============table===============
    ____      ____________      ____
        |    |  remote    |    |
        |____|____________|____|      <- flanges tape to the table
             |____floor___|

The STL is in print orientation: upside down, flanges flat on the bed, no supports.
The floor bridges about 37 mm, which most printers handle fine.

Needs: pip install manifold3d numpy
"""
import math
import os
import struct

import numpy as np
from manifold3d import CrossSection, Manifold

# ---------------- parameters (mm) ----------------
REMOTE_L, REMOTE_W, REMOTE_T = 136.0, 35.0, 9.25   # Siri Remote (2021+)
CLEAR_W   = 2.0     # total side-to-side clearance
CLEAR_T   = 1.75    # vertical clearance
STICK_OUT = 8.0     # how far the remote pokes out of the open end, to grab it
WALL      = 2.4     # side wall / end wall thickness
FLOOR     = 2.4     # floor thickness
FLANGE_W  = 12.0    # adhesive flange width on each side
FLANGE_T  = 3.0     # mounting flange thickness
NOTCH_R   = 13.0    # thumb notch radius in the floor at the open end
FLARE     = 1.5     # lead-in chamfer at the open end
R_BODY    = 3.0     # corner radius of the channel, seen from below
E_BODY    = 2.0     # edge rounding of the channel's bottom edges
R_FLANGE  = 6.0     # corner radius of the flanges, seen from below
E_FLANGE  = 1.2     # edge rounding of the flanges' outer edges
E_NOTCH   = 1.0     # edge rounding around the thumb notch
OUT_DIR   = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "..", "..", "stl-files", "apple-tv-remote-holder"))
OUT_NAME  = "apple_tv_remote_holder.stl"
# -------------------------------------------------

IN_W = REMOTE_W + CLEAR_W
IN_H = REMOTE_T + CLEAR_T
IN_L = REMOTE_L - STICK_OUT
OUT_W = IN_W + 2 * WALL
LEN = IN_L + WALL
H = IN_H + FLOOR
SEG = 64


def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def arc(cx, cy, r, a0, a1, steps=12):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / steps)),
             cy + r * math.sin(math.radians(a0 + (a1 - a0) * k / steps)))
            for k in range(steps + 1)]


def puck(radius, h, edge):
    """Disc standing on z = 0 with a rounded top edge (flat bottom for the table)."""
    pts = [(0, 0), (radius, 0)] + arc(radius - edge, h - edge, edge, 0, 90) + [(0, h)]
    return Manifold.revolve(CrossSection([pts]), SEG)


def rounded_slab(x0, x1, y0, y1, h, corner, edge):
    """Box from z = 0 to h with rounded corners and rounded top edges."""
    p = puck(corner, h, edge)
    return Manifold.batch_hull([p.translate([x, y, 0])
                                for x in (x0 + corner, x1 - corner)
                                for y in (y0 + corner, y1 - corner)])


def notch_cutter():
    """Cylinder for the thumb notch, with its rim rounded on both faces of the floor."""
    r, f = NOTCH_R, E_NOTCH
    pts = ([(0, IN_H - 1), (r + f, IN_H - 1), (r + f, IN_H)]
           + arc(r + f, IN_H + f, f, -90, -180)
           + arc(r + f, H - f, f, 180, 90)
           + [(r + f, H + 1), (0, H + 1)])
    return Manifold.revolve(CrossSection([pts]), SEG)


def build():
    # Print orientation: z = 0 is the face that touches the table.
    # x = 0 is the open end, x = LEN is the closed end.
    body = rounded_slab(0, LEN, -OUT_W / 2, OUT_W / 2, H, R_BODY, E_BODY)
    flanges = rounded_slab(0, LEN, -OUT_W / 2 - FLANGE_W, OUT_W / 2 + FLANGE_W,
                           FLANGE_T, R_FLANGE, E_FLANGE)
    part = body + flanges

    # remote cavity, open at x = 0 and toward the table (z = 0)
    part -= box(-1, IN_L, -IN_W / 2, IN_W / 2, -1, IN_H)

    # lead-in flare on the walls and floor at the open end
    flare = Manifold.batch_hull([
        box(-0.5, 0.0, -IN_W / 2 - FLARE, IN_W / 2 + FLARE, -1, IN_H + FLARE),
        box(FLARE, FLARE + 0.01, -IN_W / 2, IN_W / 2, -1, IN_H),
    ])
    part -= flare

    # thumb notch through the floor at the open end
    part -= notch_cutter()
    return part


def write_stl(path, m):
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    t = np.asarray(mesh.tri_verts)
    tri = v[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    with open(path, "wb") as f:
        f.write(b"Apple TV remote under-table holder".ljust(80, b" "))
        f.write(struct.pack("<I", len(t)))
        for i in range(len(t)):
            f.write(struct.pack("<12fH", *n[i], *tri[i].ravel(), 0))
    return len(t)


if __name__ == "__main__":
    part = build()
    out = os.path.join(OUT_DIR, OUT_NAME)
    ntri = write_stl(out, part)
    lo, hi = part.bounding_box()[:3], part.bounding_box()[3:]
    size = [h - l for l, h in zip(lo, hi)]
    print(f"wrote {out}")
    print(f"  triangles: {ntri}, volume: {part.volume() / 1000:.1f} cm^3, "
          f"genus: {part.genus()}, status: {part.status()}")
    print(f"  size: {size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} mm")
