#!/usr/bin/env python3
"""
Tiny dust scoop: a mini dustpan with a short handle.

The scoop has a flat bottom, and its front edge thins down to a lip that lies
flush with the surface, so it slides under dust instead of pushing it along.
The side walls start low at the front and rise toward the back, so the dust
stays in when you lift it. The front is open.

Top view:                                Side view (front on the left):

   ______________                                 ___
  |    ______    |___________________            |   |  <- walls rise toward the back
  |   |      |   |                   )      ___--|   |
  |   | dust |   |      handle       )     /     |   |___________________
  |   |______|   |___________________)    /______|_______handle__________)
  |______________|                       ^ thin front lip, flush with the surface
  ^ open front

Prints flat as modelled, bottom down, no supports. The thin lip comes out
cleanest flat on the bed, so don't stand it up.

Writes to stl-files/tiny-dust-scoop/:
  tiny_dust_scoop.stl   ready to print, no supports

Needs: pip install manifold3d numpy
"""
import math
import os
import struct

import numpy as np
from manifold3d import CrossSection, Manifold

# ---------------- parameters (mm) ----------------
# x runs from the front lip (x = 0) back to the handle's end, y across, z up.
BOWL_W    = 18.0    # scoop width, outside
BOWL_L    = 22.0    # scoop length, front lip to back wall
WALL      = 1.2     # wall thickness (3 lines with a 0.4 mm nozzle)
WALL_H    = 6.0     # wall height at the back
FRONT_H   = 1.8     # wall height at the front corners
RISE      = 0.6     # walls reach full height this far back (fraction of BOWL_L)
FLOOR     = 1.0     # floor thickness
TIP       = 0.4     # floor thickness at the front lip (2 layers at 0.2 mm)
BEVEL     = 5.0     # length of the taper from TIP up to FLOOR
FRONT_R   = 1.5     # radius of the front corners (top view)
BACK_R    = 5.0     # radius of the back corners (top view)
HANDLE_L  = 45.0    # handle length behind the scoop
HANDLE_W  = 7.0     # handle width
HANDLE_T  = 3.0     # handle thickness
SOFT      = 0.8     # rounding of the handle's top edges
OUT_DIR   = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          "..", "..", "stl-files", "tiny-dust-scoop"))
SEG = 48
# -------------------------------------------------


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


def xz_prism(pts_xz, y0, y1):
    """Extrude a polygon drawn in (x, z) across Y, from y0 to y1."""
    m = CrossSection([pts_xz]).extrude(y1 - y0)          # (x, z, y)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, y0], [0, 1, 0, 0]], dtype=float)
    return m.transform(swap)


def slab(cs, z0, z1):
    return cs.extrude(z1 - z0).translate([0, 0, z0])


def stadium(x0, x1, w):
    r = w / 2
    pts = [(x0, -r)] + [(x1 - r + r * math.cos(a), r * math.sin(a))
                        for a in np.linspace(-math.pi / 2, math.pi / 2, 24)] + [(x0, r)]
    return CrossSection([pts])


def build():
    hw = BOWL_W / 2
    outline = CrossSection([fillet([(0, -hw, FRONT_R), (BOWL_L, -hw, BACK_R),
                                    (BOWL_L, hw, BACK_R), (0, hw, FRONT_R)])])
    # inside of the scoop, open through the front
    inner = outline.offset(-WALL) + CrossSection.square([BOWL_L / 2 + 1, BOWL_W - 2 * WALL]
                                                        ).translate([-1, -hw + WALL])
    bowl = slab(outline, 0, WALL_H) - slab(inner, FLOOR, WALL_H + 1)

    # walls: low at the front, rising to full height
    reach = BOWL_L + HANDLE_L + 5
    walls = xz_prism([(-1, -1), (reach, -1), (reach, WALL_H), (BOWL_L * RISE, WALL_H),
                      (0, FRONT_H), (-1, FRONT_H)], -hw - 1, hw + 1)
    bowl = bowl ^ walls

    # front lip: the floor tapers from FLOOR down to TIP at the front edge
    taper = xz_prism([(-1, TIP - (FLOOR - TIP) / BEVEL), (BEVEL, FLOOR), (BEVEL, WALL_H + 2),
                      (-1, WALL_H + 2)], -hw - 1, hw + 1)
    bowl = bowl - (taper ^ slab(inner, -1, WALL_H + 2))

    # handle, flat on the bed, with softened top edges
    handle_cs = stadium(BOWL_L - BACK_R, BOWL_L + HANDLE_L, HANDLE_W)
    handle = Manifold.batch_hull([slab(handle_cs, 0, HANDLE_T - SOFT),
                                  slab(handle_cs.offset(-SOFT), HANDLE_T - 0.01, HANDLE_T)])
    handle = handle - slab(inner, FLOOR, HANDLE_T + 1)   # keep the scoop's floor smooth
    return bowl + handle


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
    part = build()
    write_stl(os.path.join(OUT_DIR, "tiny_dust_scoop.stl"), part, "Tiny dust scoop")
    report("tiny_dust_scoop.stl", part)
