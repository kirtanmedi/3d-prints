#!/usr/bin/env python3
r"""
T-bar watch stand for two watches (44-46 mm lug-to-lug), with two trays in the base.

A long bar sits on a single post over a base with a tray either side. Each watch
is done up around the bar, one on each side of the post: slide it on from the
end, with the case on top or on the front face. The trays hold rings, cufflinks
or a spare strap.

Front view:
      _______________________________________
     |_|___________________________________|_|  <- bar (the lines near the ends
                         | |                        are grooves that look like caps)
                         | |  <- post
      ___________________| |___________________
     |  |_____________|       |_____________|  |  <- base, with a tray either side
     |_________________________________________|

Two parts, both printed upright as shown, flat side down, no supports:
  base + post: one piece. For the two-tone look (wood base, black post), change
               filament when the print reaches the top of the base (BASE_H).
  bar:         prints on its flat bottom. It plugs onto a D-shaped peg on top of
               the post, so it can't spin when you slide a watch on. A drop of
               glue makes it permanent.

BAR_LOOP is the distance around the bar. A done-up strap has to slide over it, so
it should be a little less than the inside of your strap or bracelet when it's
closed (most fit around 150-170 mm). Print the fit test first: a thin slice of
the bar with its socket, and a short stub of the post with its peg. Slide a
closed strap over the bar slice and push the slice onto the peg. If the strap is
tight, lower BAR_LOOP; if the peg is tight or loose, change PEG_CLEAR.

Writes to stl-files/watch-stand/:
  watch_stand_base.stl       base, trays and post
  watch_stand_bar.stl        the bar
  watch_stand_fit_test.stl   bar slice and post stub

Needs: pip install manifold3d numpy
"""
import math
import os
import struct

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold

# ---------------- parameters (mm) ----------------
# x runs along the bar, y front (-) to back (+), z up.
BAR_LOOP   = 155.0  # distance around the bar (see above)
BAR_LEN    = 180.0  # bar length
BAR_H      = 36.0   # bar height (its depth follows from BAR_LOOP)
BAR_R      = 11.0   # rounding on the bar's long edges
CAP_GROOVE = 5.0    # the cap lines sit this far in from each end of the bar
POST_D     = 20.0   # post diameter
POST_H     = 70.0   # post height, from the top of the base to the bottom of the bar
BASE_L     = 180.0  # base length
BASE_D     = 70.0   # base depth (front to back)
BASE_H     = 27.0   # base height
BASE_WALL  = 8.0    # wall around the trays
DIVIDER    = 40.0   # width of the middle section between the trays (holds the post)
TRAY_DEPTH = 16.0   # how deep the trays go
TRAY_R     = 4.0    # tray corner rounding
PEG_D      = 10.0   # peg on the post that the bar plugs onto
PEG_FLAT   = 3.0    # how much of the peg's back is cut flat, so the bar can't spin
PEG_LEN    = 12.0   # peg length
PEG_CLEAR  = 0.15   # gap around the peg in the bar's socket
CASE_W     = 46.0   # widest case across (for the clearance check)
CASE_LTL   = 46.0   # longest case lug-to-lug (for the clearance check)
CASE_T     = 14.0   # thickest case (for the clearance check)
STRAP_W    = 24.0   # widest strap (for the clearance check)
SEG        = 96
OUT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "..", "..", "stl-files", "watch-stand"))
# -------------------------------------------------


def circle(r, c=(0.0, 0.0)):
    return CrossSection.circle(r, SEG).translate(list(c))


def rounded_rect(w, d, r):
    """w x d rectangle centered on the origin, corners rounded r."""
    return CrossSection.square([w - 2 * r, d - 2 * r], True).offset(r, JoinType.Round, 2.0, SEG)


def yz(cs, x0, x1):
    """Extrude a CrossSection drawn in (y, z) along x, from x0 to x1."""
    m = cs.extrude(x1 - x0)
    return m.transform(np.array([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float))


def perimeter(cs):
    return sum(float(np.sum(np.linalg.norm(np.asarray(q) - np.roll(np.asarray(q), -1, axis=0), axis=1)))
               for q in cs.to_polygons())


# ---------- bar ----------

def bar_section(depth):
    """The bar's cross-section in (y, z), bottom at z = 0. All four long edges are
    rounded BAR_R, but the bottom ones finish in a 45 degree chamfer at the bed, so
    the bar prints without anything overhanging."""
    r, h, y = BAR_R, BAR_H, depth / 2 - BAR_R
    parts = []
    for sy in (1, -1):
        parts.append(circle(r, (sy * y, h - r)))
        # bottom corner: the circle plus the point where its 45 degree tangents meet
        cy, cz = sy * y, r
        parts.append(CrossSection.hull_points(np.array(
            [[cy + a, cz + b] for a, b in ((-0.01, -r * math.sqrt(2)), (0.01, -r * math.sqrt(2)), (0, 0))])))
        parts.append(circle(r, (cy, cz)))
    cs = CrossSection.batch_hull(parts)
    return cs ^ CrossSection.square([depth * 2, h]).translate([-depth, 0])


def bar_depth():
    """Bar depth that makes the distance around it BAR_LOOP."""
    lo, hi = 2 * BAR_R + 1, 200.0
    for _ in range(50):
        d = (lo + hi) / 2
        lo, hi = (d, hi) if perimeter(bar_section(d)) < BAR_LOOP else (lo, d)
    return (lo + hi) / 2


BAR_DEPTH = bar_depth()


def peg_shape(clear=0.0):
    """D-shaped peg outline in (x, y): a circle with PEG_FLAT cut off its back (+y)."""
    r = PEG_D / 2 + clear
    keep = CrossSection.square([4 * r, 2 * r - PEG_FLAT + clear]).translate([-2 * r, -r])
    return circle(r) ^ keep


def socket(depth):
    """The hole in the bottom of the bar that takes the peg, with a pointed roof so it
    prints without a bridge."""
    d = peg_shape(PEG_CLEAR)
    hole = d.extrude(depth + 1).translate([0, 0, -1])
    roof = Manifold.batch_hull([d.extrude(0.01).translate([0, 0, depth - 0.01]),
                                circle(0.5).extrude(0.01).translate([0, 0, depth + PEG_D / 2])])
    return hole + roof


def build_bar(length=BAR_LEN, ends=True):
    """The bar, flat bottom at z = 0, centered on x = 0."""
    cs = bar_section(BAR_DEPTH)
    half = length / 2
    if ends:
        # round the ends over 2 mm, keeping the bottom flat on the bed
        r, steps = 2.0, 6
        parts = [yz(cs, -half + r, half - r)]
        for k in range(steps):
            u0, u1 = k / steps, (k + 1) / steps
            um = (u0 + u1) / 2
            inset = r - math.sqrt(max(r * r - (um * r) ** 2, 0))
            lay = cs.offset(-inset, JoinType.Round, 2.0, SEG).translate([0, -inset]) ^ cs
            x0, x1 = half - r + u0 * r, half - r + u1 * r
            parts += [yz(lay, x0, x1), yz(lay, -x1, -x0)]
        bar = Manifold.batch_boolean(parts, 0)
        # cap lines: thin grooves around the bar near each end
        ring = cs - cs.offset(-0.8, JoinType.Round, 2.0, SEG)
        ring = ring ^ CrossSection.square([BAR_DEPTH + 2, BAR_H]).translate([-BAR_DEPTH / 2 - 1, 3.0])  # not under
        for sx in (1, -1):
            x = sx * (half - CAP_GROOVE)
            bar -= yz(ring, x - 0.6, x + 0.6)
    else:
        bar = yz(cs, -half, half)
    return bar - socket(PEG_LEN + 1.0)


# ---------- base and post ----------

def build_base():
    """Base with two trays and the post, flat bottom at z = 0."""
    r, edge, steps = 5.0, 1.5, 6
    outline = rounded_rect(BASE_L, BASE_D, r)
    parts = [outline.extrude(BASE_H - edge)]
    for k in range(steps):
        u0, u1 = k / steps, (k + 1) / steps
        um = (u0 + u1) / 2
        inset = edge - math.sqrt(max(edge * edge - (um * edge) ** 2, 0))
        parts.append(outline.offset(-inset, JoinType.Round, 2.0, SEG).extrude((u1 - u0) * edge)
                     .translate([0, 0, BASE_H - edge + u0 * edge]))
    base = Manifold.batch_boolean(parts, 0)
    # trays, with a 1 mm chamfer on their top edge
    tray_w = (BASE_L - 2 * BASE_WALL - DIVIDER) / 2
    tray_d = BASE_D - 2 * BASE_WALL
    for sx in (1, -1):
        pocket = rounded_rect(tray_w, tray_d, TRAY_R).translate([sx * (DIVIDER / 2 + tray_w / 2), 0])
        cut = pocket.extrude(TRAY_DEPTH + 1).translate([0, 0, BASE_H - TRAY_DEPTH])
        lip = Manifold.batch_hull([pocket.extrude(0.01).translate([0, 0, BASE_H - 1.0]),
                                   pocket.offset(1.0, JoinType.Round, 2.0, SEG).extrude(0.01)
                                   .translate([0, 0, BASE_H + 0.01])])
        base -= cut + lip
    # post, with a small flare where it meets the base, and the peg on top
    post = circle(POST_D / 2).extrude(POST_H + 1).translate([0, 0, BASE_H - 1])
    flare = Manifold.batch_hull([circle(POST_D / 2 + 3).extrude(0.01).translate([0, 0, BASE_H - 0.5]),
                                 circle(POST_D / 2).extrude(0.01).translate([0, 0, BASE_H + 3])])
    peg = peg_shape().extrude(PEG_LEN).translate([0, 0, BASE_H + POST_H])
    return base + post + flare + peg


def build_fit_test():
    """A 16 mm slice of the bar with its socket, and a short stub of the post with its peg."""
    bar = build_bar(16.0, ends=False)
    stub = circle(POST_D / 2).extrude(6) + peg_shape().extrude(PEG_LEN).translate([0, 0, 6])
    return bar + stub.translate([0, -(BAR_DEPTH / 2 + POST_D / 2 + 8), 0])


# ---------- checks ----------

def assembled():
    """Base and bar in place, and dummy watches (case on top, strap round the bar)."""
    base = build_base()
    z_bar = BASE_H + POST_H
    bar = build_bar().translate([0, 0, z_bar])
    cs = bar_section(BAR_DEPTH)
    band = cs.offset(3.0, JoinType.Round, 2.0, 32) - cs.offset(0.2, JoinType.Round, 2.0, 32)
    xc = BAR_LEN / 2 - CAP_GROOVE - CASE_W / 2 - 4
    watches = Manifold()
    for sx in (1, -1):
        x = sx * xc
        watches += yz(band, x - STRAP_W / 2, x + STRAP_W / 2).translate([0, 0, z_bar])
        watches += Manifold.cube([CASE_W, CASE_LTL, CASE_T], True).translate(
            [x, 0, z_bar + BAR_H + 0.2 + CASE_T / 2])
    return base, bar, watches


def overhang(m, limit=46.0):
    """Area facing down more steeply than limit degrees from vertical, above the first layer."""
    mm = m.to_mesh()
    v = np.asarray(mm.vert_properties)[:, :3]
    t = v[np.asarray(mm.tri_verts)]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    a = np.linalg.norm(n, axis=1) / 2
    n /= 2 * a[:, None] + 1e-12
    bad = (n[:, 2] < -math.sin(math.radians(limit))) & (t[:, :, 2].min(axis=1) > 0.3)
    return a[bad].sum()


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
    print(f"wrote {name}: {size} mm, {m.volume() / 1000:.1f} cm^3, genus {m.genus()}, {m.status()}, "
          f"overhang {overhang(m):.0f} mm^2")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"bar: {BAR_LEN:.0f} long, {BAR_DEPTH:.1f} deep x {BAR_H:.0f} tall, "
          f"{perimeter(bar_section(BAR_DEPTH)):.1f} mm around")
    base, bar, watches = assembled()
    hit = (base ^ bar).volume()
    blocked = (base ^ watches).volume() + (bar ^ watches).volume()
    assert hit < 0.01, f"bar and post overlap by {hit:.1f} mm^3: check PEG_CLEAR"
    assert blocked < 1.0, f"a watch hits the stand ({blocked:.0f} mm^3)"
    print(f"assembled: {BASE_L:.0f} x {BASE_D:.0f} x {BASE_H + POST_H + BAR_H:.0f} mm; "
          f"two {CASE_LTL:.0f} mm watches fit")
    for name, part, header in (("watch_stand_base.stl", build_base(), "Watch stand base and post"),
                               ("watch_stand_bar.stl", build_bar(), "Watch stand bar"),
                               ("watch_stand_fit_test.stl", build_fit_test(), "Watch stand fit test")):
        assert len(part.decompose()) == (2 if "fit" in name else 1), f"{name}: wrong number of pieces"
        write_stl(os.path.join(OUT_DIR, name), part, header)
        report(name, part)
