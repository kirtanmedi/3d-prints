#!/usr/bin/env python3
r"""
Modular desk / shelf rack for 1 kg filament spools (sized for Inland 1 kg spools).

Spools stand upright on two rounded rails, side by side, and a low flat wall separates
each one from the next, so they can't slide or tip. Each module holds SLOTS spools. The end fins are half
thickness, so modules butt together end to end into one continuous row with even
spacing. Push a short piece of 1.75 mm filament into the holes in the rail ends
to pin neighbouring modules together.

Front view (looking along the row):          Side view (row runs left to right):

            _..----.._                             _____     _____     _____
          /   spool    \                          |     |   |     |   |     |
         |      +       |                         |spool|   |spool|   |spool|
          \            /                         .|     |.  |     |  .|     |.
    ___.---'-..____..-'---.___                  |_|_____|_|_|_____|_|_|_____|_|  <- fins
   |  (rail)  ______  (rail)  |  <- fin         ===================================  <- rails
   |_________/      \_________|

The spool sits on both rails at 4 points (2 flanges x 2 rails), and the fins keep
it from tipping sideways. 10 spools = 5 two-slot modules, about 77 cm long in one
row, or two rows of 5.

Inland lists its 1 kg spools at about 224 x 71 mm with a 50.8 mm hub, but the
spools here measure 2.7 in (68.6 mm) across the flanges, so SPOOL_W is set to that.
For a different brand, measure a spool across its flanges and change SPOOL_W. Print the 1-slot module first to check the fit. It
also works as a normal part of the row if you need an odd number of slots.

Tray: a low-walled tray that holds TRAY_SLOTS slots' worth of modules in one row
(4 one-slot modules, or 2 two-slot ones), so they stay lined up without pins.
Four slots is about 31 cm long, too long for a 220 mm bed, so the tray prints in
two identical halves that lock together with dovetails: print the half twice,
turn one around, and drop it onto the other. The floor is a ladder (strips under
the rails and bars under the fins, where the modules stand), not a solid sheet.

    Top view of the tray (two halves):
     ______________________ ______________________
    | ==================== | ==================== |  <- strip under a rail
    | |        |        |  |  |        |        | |  <- bars under the fins
    | ==================<> | <>================== |  <- dovetails at the seam
    |______________________|______________________|

Writes to stl-files/filament-rack/:
  filament_rack_module_2x.stl   two-slot module (print 5 for 10 spools)
  filament_rack_module_1x.stl   one-slot module (fit test, or for odd counts)
  filament_rack_tray_half.stl   half of the 4-slot tray (print 2)

Prints upright as modelled, flat bottom down, no supports. PLA is fine.

Needs: pip install manifold3d numpy
"""
import math
import os
import struct

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold

# ---------------- parameters (mm) ----------------
# x runs along the row (the spool axis), y across, z up.
SPOOL_W   = 68.6    # spool width across the flanges (measured: 2.7 in)
SPOOL_D   = 224.0   # spool diameter, only used for the clearance check
CLEAR     = 2.0     # extra room per slot, so spools drop in and lift out easily
FIN_T     = 6.0     # middle fin thickness (end fins are half this)
FIN_H     = 30.0    # wall height: just enough to keep the spools from shifting
FIN_R     = 4.0     # radius of the wall's top corners
FRAME     = 9.0     # width of the fin's frame around its window (taller fins only)
RAIL_Y    = 55.0    # rail centre distance from the middle (rails are 2*RAIL_Y apart)
RAIL_W    = 10.0    # rail width
RAIL_H    = 22.0    # rail top height
PIN_D     = 2.1     # holes for 1.75 mm filament pins between modules
PIN_DEPTH = 10.0
E_EDGE    = 1.2     # edge rounding
TRAY_SLOTS = 4      # slots the tray holds in one row (even: it's made in two halves)
TRAY_CLEAR = 0.5    # gap around the row of modules in the tray, on each side
TRAY_FLOOR = 3.0    # floor thickness
TRAY_LIP  = 5.0     # wall height above the floor
TRAY_WALL = 2.4     # wall thickness
TRAY_STRIP = 16.0   # width of the floor strips under the rails, from the wall in
TRAY_BAR  = 10.0    # width of the floor bars under the fins
DOVE_Y    = 52.0    # dovetails sit this far from the middle (in the rail strips)
DOVE_NECK = 5.0     # dovetail width at the seam
DOVE_WIDE = 11.0    # dovetail width at its end
DOVE_LEN  = 8.0     # how far a dovetail reaches into the other half
DOVE_CLEAR = 0.15   # gap around the dovetails
OUT_DIR   = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "..", "..", "stl-files", "filament-rack"))
SEG = 48
# -------------------------------------------------

P = SPOOL_W + CLEAR + FIN_T             # slot pitch
Y_OUT = RAIL_Y + RAIL_W / 2             # outer edge of the rails and fins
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


def yz_prism(cs, x0, x1):
    """Extrude a CrossSection drawn in (y, z) along X, from x0 to x1."""
    m = cs.extrude(x1 - x0)                              # (y, z, x)
    swap = np.array([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    return m.transform(swap)


def fin_core(x0, x1):
    """Arched fin, shrunk by E_EDGE (it is grown back at the end). Fins tall enough
    for one get a window in the middle; low fins stay solid."""
    outer = fillet([(-Y_OUT, 0, 0), (Y_OUT, 0, 0),
                    (Y_OUT, FIN_H, FIN_R), (-Y_OUT, FIN_H, FIN_R)])
    cs = CrossSection([outer])
    yi = Y_OUT - FRAME
    if FIN_H - FRAME - (RAIL_H + 4) >= 20:
        win = fillet([(-yi, RAIL_H + 4, 4), (yi, RAIL_H + 4, 4),
                      (yi, FIN_H - FRAME, FIN_R - FRAME), (-yi, FIN_H - FRAME, FIN_R - FRAME)])
        cs = cs - CrossSection([win])
    cs = cs.offset(-e)
    return yz_prism(cs, x0 + e, x1 - e)


def rail_core(sign, length):
    """Rail with a fully rounded top, shrunk by E_EDGE."""
    r = RAIL_W / 2
    zc = RAIL_H - r
    cyl = (Manifold.cylinder(length - 2 * e, r - e, r - e, SEG)
           .rotate([0, 90, 0]).translate([e, sign * RAIL_Y, zc]))
    box = Manifold.cube([length - 2 * e, RAIL_W - 2 * e, zc]).translate(
        [e, sign * RAIL_Y - r + e, 0])
    return Manifold.batch_hull([cyl, box])


def pin_holes(length):
    holes = Manifold()
    for y in (-RAIL_Y, RAIL_Y):
        h = Manifold.cylinder(PIN_DEPTH + 1, PIN_D / 2, PIN_D / 2, 24).rotate([0, 90, 0])
        holes += h.translate([-1, y, RAIL_H / 2 - 1])
        holes += h.translate([length - PIN_DEPTH, y, RAIL_H / 2 - 1])
    return holes


def build_module(slots):
    length = slots * P
    core = rail_core(1, length) + rail_core(-1, length)
    for k in range(slots + 1):
        x = k * P
        x0 = max(0.0, x - FIN_T / 2)
        x1 = min(length, x + FIN_T / 2)
        core += fin_core(x0, x1)
    m = core.minkowski_sum(Manifold.sphere(e, 16))
    # cut the rounded underside off flat, for a clean first layer
    m = m ^ Manifold.cube([length + 10, 2 * Y_OUT + 10, FIN_H + 10]).translate(
        [-5, -Y_OUT - 5, 0])
    return m - pin_holes(length)


def rounded_rect(x0, x1, y0, y1, r):
    return CrossSection.square([x1 - x0 - 2 * r, y1 - y0 - 2 * r]).translate(
        [x0 + r, y0 + r]).offset(r, JoinType.Round, 2.0, SEG)


def tray_full():
    """The whole tray, in one piece (it's split into halves after)."""
    c = TRAY_CLEAR
    length = TRAY_SLOTS * P
    pocket = rounded_rect(-c, length + c, -Y_OUT - c, Y_OUT + c, 1.5)
    outer = pocket.offset(TRAY_WALL, JoinType.Round, 2.0, SEG)
    # floor: strips under the rails and bars under the fins
    big = 10 * length
    floor = CrossSection()
    for sgn in (1, -1):
        y_in = Y_OUT + c - TRAY_STRIP
        floor += CrossSection.square([big, big]).translate([-big / 2, y_in if sgn > 0 else -big - y_in])
    for k in range(TRAY_SLOTS + 1):
        floor += CrossSection.square([TRAY_BAR, big]).translate([k * P - TRAY_BAR / 2, -big / 2])
    floor = (floor ^ outer).offset(-1.0, JoinType.Round, 2.0, SEG).offset(1.0, JoinType.Round, 2.0, SEG)
    floor = floor + (outer - pocket)
    tray = floor.extrude(TRAY_FLOOR)
    # walls, with a rounded top edge and a lead-in on the inside
    h, r, lead = TRAY_FLOOR + TRAY_LIP, 1.0, 0.6
    steps = 8
    cuts = sorted({TRAY_FLOOR, h} | {h - r * k / steps for k in range(steps + 1)})
    for z0, z1 in zip(cuts, cuts[1:]):
        zm = (z0 + z1) / 2
        out_in = r - math.sqrt(max(r * r - (zm - (h - r)) ** 2, 0)) if zm > h - r else 0.0
        in_out = (zm - (h - lead)) if zm > h - lead else 0.0
        ring = outer.offset(-out_in, JoinType.Round, 2.0, SEG) - pocket.offset(in_out, JoinType.Round, 2.0, SEG)
        tray += ring.extrude(z1 - z0).translate([0, 0, z0])
    return tray


def dovetail(x_seam, y, direction):
    """Dovetail outline: neck at the seam, widening as it goes in direction (+1 / -1)."""
    d = direction
    return CrossSection([[(x_seam - d * 0.01, y - DOVE_NECK / 2), (x_seam + d * DOVE_LEN, y - DOVE_WIDE / 2),
                          (x_seam + d * DOVE_LEN, y + DOVE_WIDE / 2), (x_seam - d * 0.01, y + DOVE_NECK / 2)][::d]])


def build_tray_half():
    """Left half of the tray. The right half is the same part turned 180 degrees:
    its male dovetail (on +y) lands in this half's socket (on -y)."""
    seam = TRAY_SLOTS // 2 * P
    big = 1000.0
    keep = Manifold.cube([big, big, 50]).translate([seam - big, -big / 2, -1])
    half = tray_full() ^ keep
    male = dovetail(seam, DOVE_Y, 1).extrude(TRAY_FLOOR)
    socket = dovetail(seam, -DOVE_Y, -1).offset(DOVE_CLEAR, JoinType.Miter).extrude(TRAY_FLOOR + 2).translate([0, 0, -1])
    return (half + male) - socket, seam


def clearance_check():
    """How far the spool's lowest point is above the bed, resting on the rails."""
    rs, rr = SPOOL_D / 2, RAIL_W / 2
    zc = (RAIL_H - rr) + math.sqrt((rs + rr) ** 2 - RAIL_Y ** 2)
    return zc - rs, zc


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
    gap, zc = clearance_check()
    print(f"slot pitch {P:.1f} mm; a {SPOOL_D:.0f} mm spool sits {gap:.1f} mm off the bed, "
          f"hub at {zc:.0f} mm")
    for slots, name in ((2, "filament_rack_module_2x.stl"), (1, "filament_rack_module_1x.stl")):
        part = build_module(slots)
        write_stl(os.path.join(OUT_DIR, name), part, "Filament spool rack module")
        report(name, part)
    half, _ = build_tray_half()
    write_stl(os.path.join(OUT_DIR, "filament_rack_tray_half.stl"), half, "Filament rack tray half")
    report("filament_rack_tray_half.stl (print 2)", half)
