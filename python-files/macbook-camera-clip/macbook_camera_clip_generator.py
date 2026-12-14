#!/usr/bin/env python3
r"""
Clip-on camera cover for the 16-inch MacBook Pro (notch models, 2021 and later).

A thin C-clip hooks over the top edge of the display lid. The front tab hangs
down over the notch and covers the camera. The back arm leans in slightly (PINCH)
and springs against the back of the lid, so the clip stays put.

    REMOVE THE CLIP BEFORE CLOSING THE LID. With the lid shut, the screen sits
    almost against the keyboard, and anything thicker than paper can crack it.

Side view (lid edge on, screen facing left):

     _______________
    |  ___________  |   <- top bridge
    | |           | |
    | |    lid    |  \   <- back arm leans in by PINCH and springs against the lid
    | |  (LID_T)  |   |
    | |           |   |_
    | |                 <- back of lid
    |_|  <- front tab over the notch (TAB_DROP down from the lid's top edge)

The notch is about 44 x 7.6 mm (220 x 38 pt at 254 ppi), and the camera sits
in the middle of it, about 7 mm below the lid's top edge. The tab is 40 mm wide,
so it stays inside the notch and doesn't cover the menu bar, and it reaches
11 mm down.

Apple doesn't publish the lid's thickness, so the script writes three clips
(4.5, 5.0 and 5.5 mm). Each takes a few minutes to print. Keep the one that slides
on with a light snap and doesn't slide around.

Prints on its side (the C shape flat on the bed). That way every layer is the
whole C shape, and the arms flex along the layers instead of peeling them apart.

Writes to stl-files/macbook-camera-clip/:
  macbook_camera_clip_4.5mm.stl
  macbook_camera_clip_5.0mm.stl
  macbook_camera_clip_5.5mm.stl

Needs: pip install manifold3d numpy
"""
import math
import os
import struct

import numpy as np
from manifold3d import CrossSection, Manifold

# ---------------- parameters (mm) ----------------
# x through the lid (x = 0 is the screen glass, +x toward the back of the lid),
# y along the lid's top edge, z up (lid top edge at z = 0).
LID_SIZES = (4.5, 5.0, 5.5)   # lid thicknesses to make clips for
WIDTH     = 40.0    # clip width; the notch is about 44
TAB_T     = 1.2     # front tab thickness (sits on the glass)
TAB_DROP  = 11.0    # how far the front tab reaches down from the lid's top edge
TOP_T     = 1.6     # top bridge thickness
BACK_T    = 1.6     # back arm thickness
BACK_DROP = 12.0    # how far the back arm reaches down
PINCH     = 0.6     # back arm tip leans in this much, to grip the lid
R_TAB     = 5.0     # tab's lower corner radius (the notch has rounded corners)
R_SMALL   = 1.5     # other corner radii, seen from the front
ROOT_F    = 0.8     # fillet inside the clip where each arm meets the bridge
E_EDGE    = 0.5     # edge rounding
OUT_DIR   = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "..", "..", "stl-files", "macbook-camera-clip"))
SEG = 48
# -------------------------------------------------


def arc(cx, cy, r, a0, a1, steps=8):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / steps)),
             cy + r * math.sin(math.radians(a0 + (a1 - a0) * k / steps)))
            for k in range(steps + 1)]


def puck_x(radius, t, edge):
    """Disc of the given radius, thickness t along +x from x = 0, with rounded edges."""
    edge = min(edge, t / 2 - 0.01, radius - 0.01)
    pts = ([(0, 0)] + arc(radius - edge, edge, edge, -90, 0)
           + arc(radius - edge, t - edge, edge, 0, 90) + [(0, t)])
    return Manifold.revolve(CrossSection([pts]), SEG).rotate([0, 90, 0])  # axis z -> x


def plate(x0, t, z0, z1, r_bot, r_top, shift_bot=0.0):
    """Flat plate across the full WIDTH, thickness t from x0. Seen from the front it's
    a rounded rectangle. shift_bot moves its lower edge in x (to make it lean)."""
    w2 = WIDTH / 2
    parts = []
    for r, z, dx in ((r_bot, z0 + r_bot, shift_bot), (r_top, z1 - r_top, 0.0)):
        p = puck_x(r, t, E_EDGE)
        for y in (-w2 + r, w2 - r):
            parts.append(p.translate([x0 + dx, y, z]))
    return Manifold.batch_hull(parts)


def root_fillet(x_corner, sign):
    """Small fillet inside the clip, at an arm's root (under the bridge)."""
    tri = [(x_corner, 0.01), (x_corner + sign * ROOT_F, 0.01), (x_corner, -ROOT_F)]
    if sign < 0:
        tri = tri[::-1]
    w = WIDTH - 2 * R_SMALL
    m = CrossSection([tri]).extrude(w)                     # (x, z, y)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, -w / 2], [0, 1, 0, 0]], dtype=float)
    return m.transform(swap)


def build_clip(lid_t):
    front = plate(-TAB_T, TAB_T, -TAB_DROP, TOP_T, R_TAB, R_SMALL)
    back = plate(lid_t, BACK_T, -BACK_DROP, TOP_T, R_SMALL * 2, R_SMALL, shift_bot=-PINCH)
    r_br = TOP_T / 2 - 0.01
    bridge = plate(-TAB_T, lid_t + TAB_T + BACK_T, 0, TOP_T, r_br, r_br)
    return front + back + bridge + root_fillet(0.0, 1) + root_fillet(lid_t, -1)


def on_side(m):
    """Print orientation: the clip's end on the bed, so each layer is the whole C."""
    m = m.rotate([90, 0, 0])                 # y -> z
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
    print(f"wrote {name}: {size} mm, {m.volume() / 1000:.2f} cm^3, "
          f"genus {m.genus()}, {m.status()}")


if __name__ == "__main__":
    for lid_t in LID_SIZES:
        name = f"macbook_camera_clip_{lid_t:.1f}mm.stl"
        part = on_side(build_clip(lid_t))
        write_stl(os.path.join(OUT_DIR, name), part, f"MacBook camera clip, {lid_t} mm lid")
        report(name, part)
