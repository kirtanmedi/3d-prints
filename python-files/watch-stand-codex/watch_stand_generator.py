"""Duet | a pair of spring cuffs on a shared watch stand, dimensions in mm.

Run with Python 3, numpy and manifold3d. The main STL is one print bed with
a base and two handed rests. Print flat as exported. Push the short feet
into the sockets with the cuffs pointing outwards and the tray towards you.
The cuff's open end is underneath. Slide a fastened watch on from the side.

In the assembled frame X runs across the desk, Y points back and Z is up.
A rest is drawn in the YZ plane and built from its inside edge outwards.
Printing on that side keeps the long spring continuous within each layer.
"""
from pathlib import Path
import math

import manifold3d as m
import numpy as np


OUT = Path(__file__).resolve().parents[2] / "stl-files" / "watch-stand-codex"
# A 6 inch wrist is 152.4 mm. Allow for the watch spanning the rounded ends
# of the cuff and for sliding it on. Print the small gauge before the stand.
LOOP = 148.0            # distance around unloaded cuff with a taut tape
TILT = 36.0             # degrees up from horizontal for the dial normal
SEAT = 32.0             # 44-46 mm lug span overhangs the seat by 6-7 mm per end
WALL = 2.8              # spring thickness
WIDTH = 42.0            # width along the axis of each cuff
GAP = math.radians(69)  # missing part of the lower bend
CENTER = np.array([3.0, 63.5])  # center of cuff, Y and Z
BASE_W, BASE_D, BASE_H = 148.0, 82.0, 14.0
FOOT_X, FOOT_Y = 14.5, 13.0    # center of right foot, left is mirrored
TENON_W, TENON_D, TENON_H = 9.0, 20.0, 11.2
PLAY = 0.20             # socket clearance on each side, adjust after fit test
# Tape bridges the opening as a chord between the two rounded tips.
SHORTCUT = GAP - 2 * math.sin(GAP / 2)
R = (LOOP - 2 * SEAT - WALL/2 * SHORTCUT) / (math.tau - SHORTCUT)
H = SEAT / 2
A = math.radians(TILT)
UP = np.array([math.sin(A), math.cos(A)])  # from six o'clock to twelve
FACE = np.array([-math.cos(A), math.sin(A)])
ROOT_X = FOOT_X - TENON_W / 2


def loft(stations):
    """Join an ordered stack of corresponding closed outlines, with flat caps."""
    zs, curves = zip(*stations)
    loops = np.asarray(curves, dtype=float)
    n = loops.shape[1]
    x, y = loops[0].T
    if x @ np.roll(y, -1) < y @ np.roll(x, -1):
        loops = loops[:, ::-1].copy()
    v = np.column_stack((loops.reshape(-1, 2), np.repeat(zs, n)))
    i = np.arange((len(zs) - 1) * n)
    j = np.where(i % n == n - 1, i + 1 - n, i + 1)
    f = np.vstack([np.column_stack((i, j, j + n)), np.column_stack((i, j + n, i + n)),
                   m.triangulate([loops[0]], allow_convex=False)[:, ::-1],
                   m.triangulate([loops[-1]], allow_convex=False) + n * (len(zs) - 1)])
    solid = m.Manifold(m.Mesh64(v, f.astype(np.uint64)))
    if solid.is_empty() or solid.volume() <= 0:
        raise ValueError(f"Invalid loft: {solid.status()}")
    return solid


def rounded(w, d, r, steps=24):
    """Counterclockwise outline of a centered rounded rectangle."""
    p = []
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        t = np.linspace(k * math.pi/2, (k + 1) * math.pi/2, steps + 1)
        p.extend(zip(sx * (w/2 - r) + r * np.cos(t), sy * (d/2 - r) + r * np.sin(t)))
    return np.array(p)


def socket():
    """Blind mortise with a flared entrance and space below the tongue."""
    def outline(extra):
        pad = PLAY + extra
        return rounded(TENON_W + pad*2, TENON_D + pad*2, 0.65 + pad, 8)
    return loft([(BASE_H - TENON_H - 0.6, outline(0)), (BASE_H - 0.8, outline(0)),
                 (BASE_H + 0.2, outline(1.0))])


def base():
    # Recessed foot, 45 degree flare, and a continuous quarter-round top edge.
    sections = [(0, 2.5), (0.6, 1.9), (1.4, 1.9), (3.3, 0)]
    sections += [(BASE_H - 4 + 4 * math.sin(a), 4 - 4 * math.cos(a))
                 for a in np.linspace(0, math.pi/2, 17)]
    body = loft([(z, rounded(BASE_W - 2*i, BASE_D - 2*i, 25 - i)) for z, i in sections])
    # Shallow valet tray with a tangent transition at both the floor and rim.
    cut = []
    for u in np.linspace(0, 1, 25):
        v = u*u*(3 - 2*u)
        cut.append((BASE_H - 4.6*(1-v), rounded(99 + 14*u, 11 + 14*u, 5 + 7*u)))
    tray = loft(cut + [(BASE_H + 1, cut[-1][1])]).translate((0, -23, 0))
    slot = socket()
    return body - tray - slot.translate((FOOT_X, FOOT_Y, 0)) - slot.translate((-FOOT_X, FOOT_Y, 0))


def yz(t, n):
    """Local coordinates along the dial and out towards the viewer."""
    return CENTER + t * UP + n * FACE


def cuff_outline(inset):
    # Trace the outside and inside of an open stadium. Round the two free
    # edges in the side profile. The lower arc stops short of the upright.
    def track(r):
        p = [yz(-H, -r)]
        p += [yz(H + r*math.cos(t), r*math.sin(t))
              for t in np.linspace(-math.pi/2, math.pi/2, 97)]
        p += [yz(t, r - 1.15 * math.cos(t * math.pi / SEAT)**2)
              for t in np.linspace(H, -H, 49)[1:-1]]
        p += [yz(-H + r*math.cos(t), r*math.sin(t))
              for t in np.linspace(math.pi/2, end, 65)]
        return p

    end = 1.5 * math.pi - GAP
    rad, half = R - WALL/2, WALL/2 - inset
    p = track(rad + half)
    p += [yz(-H + rad*math.cos(end) + half*math.cos(a),
             rad*math.sin(end) + half*math.sin(a))
          for a in np.linspace(end, end + math.pi, 25)[1:-1]]
    p += track(rad - half)[::-1]
    p += [yz(-H - half*math.sin(a), -rad + half*math.cos(a))
          for a in np.linspace(0, math.pi, 25)[1:-1]]
    return np.array(p)


def cuff(width=WIDTH):
    # Small 45-degree bed bevel and a radiused loading edge.
    stations = [(0, 0.5), (0.5, 0)]
    stations += [(width - 1 + math.sin(a), 1 - math.cos(a))
                 for a in np.linspace(0, math.pi/2, 11)]
    return loft([(s, cuff_outline(i)) for s, i in stations])


def bezier(p, q, r, s):
    t = np.linspace(0, 1, 33)[:, None]
    return (1-t)**3*p + 3*t*(1-t)**2*q + 3*t*t*(1-t)*r + t**3*s


def stem():
    # A swept rib meets the back of the band. Its shoulders bear on the
    # plinth. A chamfer on the end of the tongue helps start the joint.
    fy, z = FOOT_Y, BASE_H
    lo, hi, floor = fy - TENON_D/2, fy + TENON_D/2, z - TENON_H
    back = yz(H + 3, -R + 1.25)
    front = yz(-H + 1, -R + 1.25)
    # Start with a short vertical land at either end of the shoulder. This
    # keeps the taper from creating a sharp, unsupported tip on early layers.
    rear_edge = bezier([hi + 3, z + 1.6], [hi - 2, z + 11], back + [13, -21], back)
    inner_edge = bezier(front, front + [11, -13], [lo + 12, z + 12], [lo - 3, z + 1.6])
    outline = np.vstack(([[lo, z], [lo, floor + 1], [lo + 1, floor],
                          [hi - 1, floor], [hi, floor + 1], [hi, z], [hi + 3, z]],
                         rear_edge, inner_edge, [[lo - 3, z]]))
    # Parallel offsets keep the through-thickness edges of the tenon beveled.
    e = np.roll(outline, -1, axis=0) - outline
    e /= np.linalg.norm(e, axis=1)[:, None]
    inward = np.column_stack((-e[:, 1], e[:, 0]))
    prev = np.roll(inward, 1, axis=0)
    bisector = (inward + prev) / (1 + np.sum(inward * prev, axis=1))[:, None]
    stations = [(0, 0.8), (1.2, 0), (TENON_W - 1.2, 0), (TENON_W, 0.8)]
    return loft([(s, outline + i * bisector) for s, i in stations])


def rest():
    return stem() + cuff()


def assembled_rest(part, side=1):
    """Map the flat rest into its socket. side=1 for right, -1 for left."""
    return part.transform([[0, 0, side, side*ROOT_X], [1, 0, 0, 0], [0, 1, 0, 0]])


def print_bed(plinth, arm):
    # The two pieces are mirror images. Both have their large side on the bed.
    x0, y0, _, x1, _, _ = arm.bounding_box()
    x = (x1 - x0 + 7) / 2
    y = BASE_D/2 + 6 - y0
    right = arm.translate((x - (x0 + x1)/2, y, 0))
    left = right.mirror((1, 0, 0))
    return plinth + left + right


def fit_test():
    # The slice tests loop length only. It flexes more than the full cuff.
    gauge = cuff(width=8)
    x0, y0, _, x1, y1, _ = gauge.bounding_box()
    gauge = gauge.translate((-(x1+x0)/2, -(y1+y0)/2, 0))
    # Use the actual profiles and printing directions for both mating parts.
    block = m.Manifold.cube([16, 27, BASE_H]).translate((-8, -13.5, 0)) - socket()
    foot = stem() ^ m.Manifold.cube([60, BASE_H + 5, TENON_W + 2]).translate((-12, 0, -1))
    foot = foot.translate((29 - FOOT_Y, -BASE_H/2 - 3, 0))
    return gauge + (block + foot).translate((-17.5, -(y1-y0)/2 - 18, 0))


def check_fit(plinth, arm):
    """Check both lug spans and sweep a closed watch in from the side."""
    profile = cuff_outline(0)
    hull = m.CrossSection.hull_points

    def perimeter(cs):
        p = cs.to_polygons()[0]
        return np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1).sum()

    tape = perimeter(hull(profile))
    assert abs(tape - LOOP) < 0.05
    print(f"Cuff perimeter {tape:.2f} mm")
    pair = [assembled_rest(arm, side) for side in (-1, 1)]
    for part in pair:
        assert (part ^ plinth).volume() < 1e-5
    stand = plinth + pair[0] + pair[1]
    for lug_span in (44, 46):
        lugs = [yz(t, R) for t in (-lug_span/2, lug_span/2)]
        path = hull(np.vstack((profile, lugs)))
        # The box covers the entire case, including the crown. Start 0.1 mm
        # above the tangent plane to distinguish touching from interference.
        case = hull(np.array([p + depth*FACE for p in lugs for depth in (0.1, 16)]))
        strap = path.offset(4.1) - path.offset(0.1)
        # Sweep 48 mm of case and 26 mm of band from the outside to their
        # final position, centered 25 mm from the inside edge of the cuff.
        watch = case.extrude(100).translate((0, 0, 1)) + strap.extrude(100).translate((0, 0, 12))
        for side in (-1, 1):
            assert (assembled_rest(watch, side) ^ stand).volume() < 1e-5
        print(f"{lug_span} mm lug span, {perimeter(path):.2f} mm path, both sides clear")


def export(part, name, count):
    pieces = part.decompose()
    assert len(pieces) == count and all(p.volume() > 0 for p in pieces)
    mesh = part.to_mesh()
    tri = mesh.vert_properties[mesh.tri_verts, :3].astype(np.float64)
    normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    length = np.linalg.norm(normals, axis=1)
    assert length.min() > 1e-9
    # Check the actual float32 coordinates sent to the slicer.
    points, idx = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    idx = idx.reshape(-1, 3)
    edges = np.stack((idx, np.roll(idx, -1, axis=1)), axis=-1).reshape(-1, 2)
    assert np.unique(edges, axis=0).shape[0] == len(edges)
    assert np.all(np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)[1] == 2)
    assert abs(points[:, 2].min()) < 1e-5
    # Exclude the bed itself. No down-facing wall should project more
    # than one layer height horizontally for each layer printed.
    above = np.max(tri[:, :, 2], axis=1) > 1e-5
    assert np.all(normals[above, 2] / length[above] > -0.708)
    data = np.zeros(len(tri), dtype=[('normal', '<3f4'), ('v', '<(3,3)f4'), ('attr', '<u2')])
    data['normal'] = normals / length[:, None]
    data['v'] = tri
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / name).open('wb') as f:
        f.write(b"Duet | twin watch stand | mm".ljust(80))
        f.write(len(data).to_bytes(4, 'little'))
        f.write(data.tobytes())
    print(name, np.round(np.ptp(points, axis=0), 2), "mm,", len(tri), "triangles")


if __name__ == "__main__":
    plinth, arm = base(), rest()
    check_fit(plinth, arm)
    export(print_bed(plinth, arm), "watch_stand_codex.stl", 3)
    export(fit_test(), "watch_stand_codex_fit_test.stl", 3)
