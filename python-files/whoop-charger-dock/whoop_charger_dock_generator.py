#!/usr/bin/env python3
"""
Desk-edge charging dock for the WHOOP 5.0 / MG charger puck.

The dock's base is a C-shaped clip that slides onto the edge of a desk. Its top
is angled up away from the desk edge, so the puck tilts toward you. The puck slides
onto a dummy "tracker" rail, the same way it slides onto the real tracker: slide it
on from the back, downhill, with the USB-C port facing the desk edge. Two tabs at
the low end stop it, with a gap between them for the USB-C plug, so the cable runs
straight off the front of the desk.

Side view (desk edge on the left):

           puck
       |  /====/
       | /rail/          ___
     __|/____/_____-----'   |   <- angled top (ANGLE)
    |  _____________________|   <- top jaw (sits on the desk)
    | |
    | |      desk  (DESK_T thick)
    | |____________
    |_____________o|  <- bottom jaw with a grip ridge that pinches the desk

Rail cross-section, looking from the desk edge. The puck's walls run along the
rail's long sides (like the tracker's long sides) and hook under the top:

          _______________________
         |                       |
         |_                     _|     <- 45 deg undercut
           |___________________|

Rail size starts from WHOOP's published tracker size (34.7 x 24 x 10.6 mm).
If the puck fit is off, change HEAD_ACROSS / HEAD_H / NECK_H. If the desk fit is off,
change DESK_T or GRIP.

Writes to stl-files/whoop-charger-dock/:
  whoop_charger_dock.stl                the dock, on its side, ready to print
  whoop_charger_dock_rail_fit_test.stl  just the rail on a thin base
  whoop_charger_dock_clip_fit_test.stl  a 10 mm slice of the clip to test on the desk

Needs: pip install manifold3d numpy
"""
import math
import os
import struct

import numpy as np
from manifold3d import CrossSection, Manifold

# ---------------- parameters (mm) ----------------
# puck rail
HEAD_ACROSS = 23.6  # rail width between the puck's walls (tracker is 24 wide)
HEAD_ALONG  = 32.0  # rail length along the slide direction (tracker is 34.7 long)
HEAD_H    = 6.0     # thickness of the rail top the puck rests on
NECK_H    = 6.0     # height of the undercut zone under the rail top
UNDERCUT  = 2.5     # how far the rail top overhangs the neck on each side
PUCK_L    = 36.0    # puck length along the slide direction
STOP_GAP  = 0.4     # clearance between the puck and the stop tabs
STOP_RISE = 4.0     # how far the stop tabs rise above the rail top
PLUG_GAP  = 16.0    # space between the stop tabs for the USB-C plug
TAB_OUTER = 15.1    # how far each stop tab reaches out from the center
ANGLE     = 15.0    # tilt of the top, rising away from the desk edge (degrees)
FRONT_H   = 3.0     # thickness of the angled top above the jaw at the desk edge
# desk clip
DESK_T    = 34.925  # desk thickness (1 3/8")
ROOT_GAP  = 0.6     # extra opening at the back of the jaws, so it slides on easily
GRIP      = 0.5     # how much the grip ridge squeezes the desk
WIDTH     = 50.0    # clip width, along the desk edge
TOP_D     = 40.0    # how far the top jaw reaches onto the desk
JAW_D     = 30.0    # how far the bottom jaw reaches under the desk
T         = 4.0     # thickness of the top jaw, front plate and bottom jaw
R_PLAN    = 8.0     # corner radius, seen from above
E_EDGE    = 1.5     # edge rounding
OUT_DIR   = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "..", "..", "stl-files", "whoop-charger-dock"))
SEG = 64
# -------------------------------------------------

GAP = DESK_T + ROOT_GAP
TAN = math.tan(math.radians(ANGLE))
Z_FRONT = T + FRONT_H                    # top surface height at the front face
Z_BACK = Z_FRONT + (TOP_D + T) * TAN     # top surface height at the back


def arc(cx, cy, r, a0, a1, steps=12):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / steps)),
             cy + r * math.sin(math.radians(a0 + (a1 - a0) * k / steps)))
            for k in range(steps + 1)]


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
        t = min(r / math.tan(theta / 2), la * 0.45, lb * 0.45)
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


def puck(radius, h, edge, bottom_edge=0.0):
    """Disc from z = 0 to h with rounded top (and optionally bottom) edge."""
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


def yz_prism(pts_yz, x0, x1):
    """Extrude a polygon drawn in (y, z) along X, from x0 to x1."""
    m = CrossSection([pts_yz]).extrude(x1 - x0)        # (y, z, x)
    # cyclic axis swap (y, z, x) -> (x, y, z); keeps the mesh right-handed
    swap = np.array([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    return m.transform(swap)


def clip(width):
    """C-shaped desk clip. Desk top is z = 0, desk edge is y = 0, desk goes toward +y."""
    yf = -T                                   # outer face of the front plate
    profile = fillet([
        (TOP_D, 0, E_EDGE), (TOP_D, Z_BACK, 2.0),          # back end of the top jaw
        (yf, Z_FRONT, 2.0), (yf, -GAP - T, 3.0),           # outer front corners
        (JAW_D, -GAP - T, E_EDGE), (JAW_D, -GAP, E_EDGE),  # bottom jaw tip
        (0, -GAP, 1.0), (0, 0, 0.6),                       # inner corners at the desk edge
    ])
    c = yz_prism(profile, -width / 2, width / 2)
    # round the plan corners and the edges at the two ends
    shell = rounded_slab(-width / 2, width / 2, yf, TOP_D, GAP + T + Z_BACK,
                         min(R_PLAN, width / 2 - 0.1), E_EDGE, E_EDGE).translate([0, 0, -GAP - T])
    c = c ^ shell
    # grip ridge near the tip of the bottom jaw
    ridge_r = 2.0
    ridge = (Manifold.cylinder(width - 2 * E_EDGE - 2, ridge_r, ridge_r, SEG, True)
             .rotate([0, 90, 0])
             .translate([0, JAW_D - 5.0, -GAP + (ROOT_GAP + GRIP) - ridge_r]))
    return c + ridge


def rail(z0):
    """Dummy tracker: neck + undercut + flat top, extruded along the slide direction (Y)."""
    hl, nl = HEAD_ACROSS / 2, HEAD_ACROSS / 2 - UNDERCUT
    chamfer = min(UNDERCUT, NECK_H - 1.0)
    neck_top = NECK_H - chamfer
    top = NECK_H + HEAD_H
    pts = [(-nl, 0), (nl, 0), (nl, neck_top), (nl + chamfer, NECK_H), (hl, NECK_H),
           (hl, top), (-hl, top), (-hl, NECK_H), (-nl - chamfer, NECK_H), (-nl, neck_top)]
    prism = (CrossSection([pts]).extrude(HEAD_ALONG + 2)
             .rotate([90, 0, 0])
             .translate([0, HEAD_ALONG / 2 + 1, z0]))
    shell = rounded_slab(-hl, hl, -HEAD_ALONG / 2, HEAD_ALONG / 2, top, 2.0, 1.2).translate([0, 0, z0])
    return prism ^ shell


def stop_tabs(z0, s0):
    """Two tabs at the low end; the USB-C plug fits in the gap between them."""
    h = NECK_H + HEAD_H + STOP_RISE
    x_in, x_out = PLUG_GAP / 2, TAB_OUTER
    return sum((rounded_slab(x0, x1, s0, s0 + 3.0, h, 1.2, 1.0).translate([0, 0, z0])
                for x0, x1 in ((-x_out, -x_in), (x_in, x_out))), Manifold())


def build_dock():
    base = clip(WIDTH)
    # Build the rail and tabs flat (s along the slope, n up from it), then tilt them
    # onto the angled top. The tabs sit 3 mm up the slope from the front edge.
    s_tabs = 3.0
    s_puck = s_tabs + 3.0 + STOP_GAP + PUCK_L / 2      # puck center along the slope
    flat = rail(-0.01).translate([0, s_puck, 0]) + stop_tabs(-0.01, s_tabs)
    top = flat.rotate([ANGLE, 0, 0]).translate([0, -T, Z_FRONT])
    return base + top


def build_rail_test():
    base = rounded_slab(-HEAD_ACROSS / 2 - 4, HEAD_ACROSS / 2 + 4, -HEAD_ALONG / 2, HEAD_ALONG / 2,
                        1.6, 3.0, 0.6)
    return base + rail(1.59)


def on_side(m):
    """Print orientation: lay the part on its left end so the clip profile is flat on the bed."""
    m = m.rotate([0, -90, 0])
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
        ("whoop_charger_dock.stl", on_side(build_dock())),
        ("whoop_charger_dock_rail_fit_test.stl", on_bed(build_rail_test())),
        ("whoop_charger_dock_clip_fit_test.stl", on_side(clip(10.0))),
    )
    for name, part in parts:
        write_stl(os.path.join(OUT_DIR, name), part, "WHOOP charger desk dock")
        report(name, part)
