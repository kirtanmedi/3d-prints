#!/usr/bin/env python3
"""
Minimal low-angle risers for the Logitech MX Keys (430 x 132 x 20.5 mm).

Two identical wedge feet sit under the left and right ends of the keyboard.
A small front lip stops the keyboard from sliding forward.

Side profile (front on the left):

     lip
     _                              ___  back
    | |___________________-------''   |
    |_________________________________|

Change the parameters below and run:  python3 mx_keys_stand_generator.py
No third-party libraries needed. Writes a binary STL to stl-files/mx-keys-stand/.
"""
import math
import os
import struct

# ---------------- parameters (mm / degrees) ----------------
ANGLE_DEG   = 4.0    # extra tilt added on top of the keyboard's own slope
DEPTH       = 120.0  # front-to-back length of each riser (keyboard is ~132)
WIDTH       = 50.0   # left-to-right width of each riser
BASE_H      = 3.0    # thickness at the front, right behind the lip
LIP_T       = 4.0    # lip thickness (front-to-back)
LIP_H       = 4.0    # how far the lip rises above the sloped surface
R_OUTER     = 1.5    # rounding of the outer profile corners
R_INNER     = 0.6    # small fillet where the slope meets the lip
COPIES      = 2      # risers written into the STL
GAP         = 15.0   # spacing between copies on the bed
ARC_STEPS   = 8
OUT_DIR   = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "..", "..", "stl-files", "mx-keys-stand"))
OUT_NAME    = "mx_keys_stand.stl"
# -----------------------------------------------------------


def profile():
    """Side profile in (y, z): y = depth (front = 0), z = height."""
    back_h = BASE_H + (DEPTH - LIP_T) * math.tan(math.radians(ANGLE_DEG))
    pts = [
        (0.0, 0.0, R_OUTER),                 # front bottom
        (DEPTH, 0.0, R_OUTER),               # back bottom
        (DEPTH, back_h, R_OUTER),            # back top
        (LIP_T, BASE_H, R_INNER),            # slope meets lip (concave)
        (LIP_T, BASE_H + LIP_H, R_OUTER),    # lip top, back
        (0.0, BASE_H + LIP_H, R_OUTER),      # lip top, front
    ]
    return fillet(pts), back_h


def fillet(pts):
    out = []
    n = len(pts)
    for i in range(n):
        px, py, _ = pts[i - 1]
        cx, cy, r = pts[i]
        nx, ny, _ = pts[(i + 1) % n]
        a = (px - cx, py - cy)
        b = (nx - cx, ny - cy)
        la, lb = math.hypot(*a), math.hypot(*b)
        a = (a[0] / la, a[1] / la)
        b = (b[0] / lb, b[1] / lb)
        cos_t = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1]))
        theta = math.acos(cos_t)                     # interior angle
        if r <= 0 or theta < 1e-6 or abs(theta - math.pi) < 1e-6:
            out.append((cx, cy))
            continue
        t = r / math.tan(theta / 2)                  # tangent distance
        t = min(t, la * 0.45, lb * 0.45)
        r_eff = t * math.tan(theta / 2)
        p1 = (cx + a[0] * t, cy + a[1] * t)
        p2 = (cx + b[0] * t, cy + b[1] * t)
        bis = (a[0] + b[0], a[1] + b[1])
        lbis = math.hypot(*bis)
        d = r_eff / math.sin(theta / 2)
        ctr = (cx + bis[0] / lbis * d, cy + bis[1] / lbis * d)
        a1 = math.atan2(p1[1] - ctr[1], p1[0] - ctr[0])
        a2 = math.atan2(p2[1] - ctr[1], p2[0] - ctr[0])
        da = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
        for k in range(ARC_STEPS + 1):
            ang = a1 + da * k / ARC_STEPS
            out.append((ctr[0] + r_eff * math.cos(ang), ctr[1] + r_eff * math.sin(ang)))
    return out


def area(poly):
    return 0.5 * sum(poly[i][0] * poly[(i + 1) % len(poly)][1]
                     - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly)))


def ear_clip(poly):
    """Triangulate a simple CCW polygon. Returns index triples."""
    idx = list(range(len(poly)))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def inside(p, a, b, c):
        return cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0

    guard = 0
    while len(idx) > 3 and guard < 100000:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if cross(a, b, c) <= 1e-12:
                continue
            if any(inside(poly[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:
            raise RuntimeError("ear clipping failed")
    tris.append(tuple(idx))
    return tris


def build():
    prof, back_h = profile()
    if area(prof) < 0:
        prof.reverse()
    caps = ear_clip(prof)
    n = len(prof)
    tris = []
    # Print orientation: profile lies flat on the bed (XY), width goes up (Z).
    for c in range(COPIES):
        ox = 0.0
        oy = c * (back_h + GAP)
        bot = [(ox + p[0], oy + p[1], 0.0) for p in prof]
        top = [(ox + p[0], oy + p[1], WIDTH) for p in prof]
        for i0, i1, i2 in caps:
            tris.append((top[i0], top[i1], top[i2]))     # faces +Z
            tris.append((bot[i0], bot[i2], bot[i1]))     # faces -Z
        for i in range(n):
            j = (i + 1) % n
            tris.append((bot[i], bot[j], top[j]))
            tris.append((bot[i], top[j], top[i]))
    return tris, back_h


def normal(t):
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = t
    ux, uy, uz = bx - ax, by - ay, bz - az
    vx, vy, vz = cx - ax, cy - ay, cz - az
    nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    l = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
    return nx / l, ny / l, nz / l


def write_stl(path, tris):
    with open(path, "wb") as f:
        f.write(b"MX Keys low-angle stand".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for t in tris:
            f.write(struct.pack("<3f", *normal(t)))
            for v in t:
                f.write(struct.pack("<3f", *v))
            f.write(b"\0\0")


def check_watertight(tris):
    edges = {}
    for t in tris:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edges[(a, b)] = edges.get((a, b), 0) + 1
    return all(edges.get((b, a), 0) == c for (a, b), c in edges.items())


if __name__ == "__main__":
    tris, back_h = build()
    out = os.path.join(OUT_DIR, OUT_NAME)
    write_stl(out, tris)
    print(f"wrote {out}")
    print(f"  triangles: {len(tris)}, watertight: {check_watertight(tris)}")
    print(f"  each riser: {DEPTH:.0f} deep x {WIDTH:.0f} wide, "
          f"{BASE_H:.1f} mm front -> {back_h:.1f} mm back, +{ANGLE_DEG} deg tilt")
