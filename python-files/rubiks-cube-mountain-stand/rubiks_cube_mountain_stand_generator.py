#!/usr/bin/env python3
r"""
Low-poly mountain stand for a Rubik's cube, which balances on one corner at the summit.

The mountain is a crisp, faceted peak with asymmetric craggy ridges, shadowed gullies,
and flanking rocky shoulders rising to a 3-wall orthogonal corner cradle at the summit.
The cradle holds the cube tilted on one corner (long diagonal pointing straight up) and
stays strictly smaller than a single corner cubie of a standard 57 mm 3x3 cube
(max reach 16.3 mm along the walls vs. 19.0 mm cubie edge). A depressed relief well
at the bottom apex prevents rounded speedcube corners from rocking.

Every non-base face slopes upward (0.0 deg downward overhang), so it prints upright on
its flat Z = 0 base with zero supports.

Writes to stl-files/rubiks-cube-mountain-stand/:
  rubiks_cube_mountain_stand.stl   upright, ready to print, no supports

Pure Python 3 standard library (no external dependencies).
"""

import math
import os
import struct

# ---------------- parameters (mm) ----------------
Z_APEX = 18.5      # theoretical cube corner apex height above the bed
WELL_DROP = 2.0    # corner relief well depth below Z_APEX
WELL_EDGE = 2.8    # relief well edge reach along cube axes
BASE_RX = 24.0     # nominal half-width of mountain base (X)
BASE_RY = 21.0     # nominal half-depth of mountain base (Y)
OUT_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "..", "..", "stl-files", "rubiks-cube-mountain-stand")
)
OUT_FILE = "rubiks_cube_mountain_stand.stl"
# -------------------------------------------------

S2 = math.sqrt(2.0)
S3 = math.sqrt(3.0)
S6 = math.sqrt(6.0)

# Orthonormal cube basis with (1, 1, 1) / sqrt(3) -> +Z:
# e1 points front (270 deg), e2 back-right (30 deg), e3 back-left (150 deg)
E1 = (0.0, -math.sqrt(2.0 / 3.0), 1.0 / S3)
E2 = (S2 / 2.0, 1.0 / S6, 1.0 / S3)
E3 = (-S2 / 2.0, 1.0 / S6, 1.0 / S3)


def vec_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vec_norm(a):
    length = math.sqrt(vec_dot(a, a))
    return (a[0] / length, a[1] / length, a[2] / length) if length > 1e-12 else (0.0, 0.0, 0.0)


def uvw_to_xyz(u, v, w):
    return (
        u * E1[0] + v * E2[0] + w * E3[0],
        u * E1[1] + v * E2[1] + w * E3[1],
        Z_APEX + u * E1[2] + v * E2[2] + w * E3[2],
    )


def xyz_to_uvw(p):
    d = (p[0], p[1], p[2] - Z_APEX)
    return (vec_dot(d, E1), vec_dot(d, E2), vec_dot(d, E3))


def z_safe_at_xy(x, y):
    """Maximum Z at (x, y) such that min(u, v, w) <= 0 (zero cube collision)."""
    u0 = x * E1[0] + y * E1[1]
    v0 = x * E2[0] + y * E2[1]
    w0 = x * E3[0] + y * E3[1]
    return Z_APEX - S3 * min(u0, v0, w0)


def build_mountain_mesh():
    verts = []
    tris = []

    def add_v(x, y, z):
        verts.append((float(x), float(y), float(z)))
        return len(verts) - 1

    # 1. Relief well at the bottom of the corner pocket
    v_well = add_v(0.0, 0.0, Z_APEX - WELL_DROP)
    v_f1 = add_v(*uvw_to_xyz(WELL_EDGE, 0.0, 0.0))  # 270 deg (front)
    v_f2 = add_v(*uvw_to_xyz(0.0, WELL_EDGE, 0.0))  # 30 deg (back-right)
    v_f3 = add_v(*uvw_to_xyz(0.0, 0.0, WELL_EDGE))  # 150 deg (back-left)

    tris.append((v_well, v_f1, v_f2))
    tris.append((v_well, v_f2, v_f3))
    tris.append((v_well, v_f3, v_f1))

    # 2. 24 angular sectors (every 15 deg, starting at 270 deg front notch)
    # 0=270 (front notch), 4=330 (FR prong), 8=30 (BR notch),
    # 12=90 (back peak), 16=150 (BL notch), 20=210 (FL prong)
    n_theta = 24

    # Cradle rim radii strictly inside 1 corner cubie of a 57 mm 3x3 (19.0 mm)
    rim_r = [
        8.6, 9.0, 9.6, 10.4, 11.2, 10.6, 10.0, 9.6,
        9.4, 10.2, 11.0, 11.9, 12.8, 11.8, 10.9, 10.1,
        9.4, 9.8, 10.4, 11.0, 11.6, 10.6, 9.7, 9.0,
    ]

    rim_verts = []
    for i in range(n_theta):
        th_rad = math.radians(270 + i * 15)
        x = rim_r[i] * math.cos(th_rad)
        y = rim_r[i] * math.sin(th_rad)
        rim_verts.append(add_v(x, y, z_safe_at_xy(x, y)))

    def connect_wall_to_floor(i_start, f_a, f_b):
        for k in range(4):
            i0 = (i_start + k) % n_theta
            i1 = (i_start + k + 1) % n_theta
            tris.append((f_a, rim_verts[i0], rim_verts[i1]))
        tris.append((f_b, f_a, rim_verts[(i_start + 4) % n_theta]))
        for k in range(4, 8):
            i0 = (i_start + k) % n_theta
            i1 = (i_start + k + 1) % n_theta
            tris.append((f_b, rim_verts[i0], rim_verts[i1]))

    connect_wall_to_floor(0, v_f1, v_f2)
    connect_wall_to_floor(8, v_f2, v_f3)
    connect_wall_to_floor(16, v_f3, v_f1)

    # 3. Ridge/valley profile (-1 = shadowed gully, +1 = sharp ridge)
    ridge_profile = [
        -0.85, -0.30, +0.85, -0.25, +0.95, -0.45, +0.90, +0.40,
        -0.55, +0.65, -0.15, +0.70, +1.00, +0.65, -0.20, +0.60,
        -0.55, +0.85, -0.35, +0.95, +0.75, -0.45, +0.80, -0.35,
    ]

    base_radii = []
    for i in range(n_theta):
        th_rad = math.radians(270 + i * 15)
        ell_r = math.hypot(BASE_RX * math.cos(th_rad), BASE_RY * math.sin(th_rad))
        jut = 2.4 * ridge_profile[i] + 0.9 * math.sin(i * 2.7 + 0.5)
        base_radii.append(ell_r + jut)

    rings_spec = [
        (0.11, 0.94, 0.6, 1.8),   # Ring 1: rim bevel
        (0.32, 0.68, 2.5, -4.0),  # Ring 2: steep upper crags
        (0.56, 0.44, 3.2, 4.2),   # Ring 3: mid-mountain spurs & shoulders
        (0.79, 0.21, 2.3, -3.2),  # Ring 4: lower rocky buttresses
        (1.00, 0.00, 0.0, 0.0),   # Ring 5: flat base Z=0
    ]

    ring_verts = [rim_verts]
    ring_coords = [[verts[idx] for idx in rim_verts]]

    for r_idx, (rf, zf, r_amp, th_jit) in enumerate(rings_spec):
        curr_verts = []
        curr_coords = []
        for i in range(n_theta):
            base_deg = 270.0 + i * 15.0
            ang_deg = base_deg + th_jit * (1.0 if ridge_profile[i] >= 0 else -0.85)
            if r_idx == len(rings_spec) - 1:
                ang_deg = base_deg + 1.8 * math.sin(i * 2.1)
            ang = math.radians(ang_deg)

            r0 = rim_r[i]
            r_end = base_radii[i]
            r = r0 + rf * (r_end - r0)
            prev_x, prev_y, _ = ring_coords[-1][i]
            prev_r = math.hypot(prev_x, prev_y)
            if r < prev_r + 1.1:
                r = prev_r + 1.1

            x = r * math.cos(ang)
            y = r * math.sin(ang)

            if r_idx == len(rings_spec) - 1:
                z = 0.0
            else:
                z_rim = ring_coords[0][i][2]
                z = z_rim * zf + r_amp * ridge_profile[i]

                if r_idx == 1:
                    if i in (6, 19):
                        z += 3.2
                    elif i in (2, 22):
                        z += 1.8
                elif r_idx == 2:
                    if i == 6:
                        z += 4.2
                    elif i == 7:
                        z += 2.4
                    elif i == 19:
                        z += 3.5
                    elif i == 17:
                        z += 2.2
                    elif i in (2, 22):
                        z += 2.0
                elif r_idx == 3 and i in (2, 6, 19, 22):
                    z += 1.8

                z += 0.8 * math.sin(i * 3.3 + r_idx * 1.9)

                z_lim = z_safe_at_xy(x, y) - 0.5
                if z > z_lim:
                    z = z_lim
                if r_idx == 0:
                    z = min(z, z_rim - 0.6)
                z = max(z, 1.5)

            curr_verts.append(add_v(x, y, z))
            curr_coords.append((x, y, z))
        ring_verts.append(curr_verts)
        ring_coords.append(curr_coords)

    # Ridge-preserving triangulation between concentric rings
    for band in range(len(ring_verts) - 1):
        r_a = ring_verts[band]
        r_b = ring_verts[band + 1]
        for i in range(n_theta):
            inext = (i + 1) % n_theta
            a0, a1 = r_a[i], r_a[inext]
            b0, b1 = r_b[i], r_b[inext]
            s0 = ridge_profile[i]
            s1 = ridge_profile[inext]
            if s0 > s1 + 0.25:
                tris.append((a0, b0, b1))
                tris.append((a0, b1, a1))
            elif s1 > s0 + 0.25:
                tris.append((a0, b0, a1))
                tris.append((a1, b0, b1))
            else:
                p_a0, p_a1 = verts[a0], verts[a1]
                p_b0, p_b1 = verts[b0], verts[b1]
                d1 = sum((p_a0[k] - p_b1[k]) ** 2 for k in range(3))
                d2 = sum((p_a1[k] - p_b0[k]) ** 2 for k in range(3))
                if d1 <= d2:
                    tris.append((a0, b0, b1))
                    tris.append((a0, b1, a1))
                else:
                    tris.append((a0, b0, a1))
                    tris.append((a1, b0, b1))

    # 4. Flat bottom cap at Z = 0
    v_bottom_center = add_v(0.0, 0.0, 0.0)
    base_ring = ring_verts[-1]
    for i in range(n_theta):
        inext = (i + 1) % n_theta
        tris.append((v_bottom_center, base_ring[inext], base_ring[i]))

    return verts, tris


def verify_mesh(verts, tris):
    edge_counts = {}
    directed_edges = set()
    signed_vol = 0.0
    max_overhang_deg = 0.0

    for idx, (i0, i1, i2) in enumerate(tris):
        p0, p1, p2 = verts[i0], verts[i1], verts[i2]
        cross = vec_cross(vec_sub(p1, p0), vec_sub(p2, p0))
        signed_vol += vec_dot(p0, vec_cross(p1, p2)) / 6.0

        if not (abs(p0[2]) < 1e-6 and abs(p1[2]) < 1e-6 and abs(p2[2]) < 1e-6):
            n = vec_norm(cross)
            if n[2] < -1e-4:
                ang_deg = math.degrees(math.asin(min(1.0, -n[2])))
                max_overhang_deg = max(max_overhang_deg, ang_deg)

        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            key = (min(a, b), max(a, b))
            edge_counts[key] = edge_counts.get(key, 0) + 1
            if (a, b) in directed_edges:
                raise AssertionError(f"Duplicate directed edge {(a, b)} in tri {idx}")
            directed_edges.add((a, b))

    bad_edges = [e for e, c in edge_counts.items() if c != 2]
    assert not bad_edges, f"Non-manifold or boundary edges: {len(bad_edges)}"
    assert signed_vol > 0, f"Inverted normals! Signed volume = {signed_vol}"

    for p in verts:
        u, v, w = xyz_to_uvw(p)
        assert min(u, v, w) <= 0.02, f"Vertex {p} intrudes into cube pocket"

    pocket_reaches = [max(xyz_to_uvw(p)) for p in verts if min(xyz_to_uvw(p)) >= -0.05]
    max_reach = max(pocket_reaches) if pocket_reaches else 0.0

    xs = [p[0] for p in verts]
    ys = [p[1] for p in verts]
    zs = [p[2] for p in verts]
    return {
        "volume_cm3": signed_vol / 1000.0,
        "max_reach_mm": max_reach,
        "max_overhang_deg": max_overhang_deg,
        "size_mm": (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)),
    }


def write_stl(path, verts, tris, header):
    with open(path, "wb") as f:
        f.write(header.encode().ljust(80, b"\x00"))
        f.write(struct.pack("<I", len(tris)))
        for i0, i1, i2 in tris:
            p0, p1, p2 = verts[i0], verts[i1], verts[i2]
            n = vec_norm(vec_cross(vec_sub(p1, p0), vec_sub(p2, p0)))
            f.write(struct.pack("<12fH", *n, *p0, *p1, *p2, 0))


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    verts, tris = build_mountain_mesh()
    stats = verify_mesh(verts, tris)
    out_path = os.path.join(OUT_DIR, OUT_FILE)
    write_stl(out_path, verts, tris, "Rubik's cube mountain stand")
    sx, sy, sz = stats["size_mm"]
    print(
        f"wrote {OUT_FILE}: {sx:.1f} x {sy:.1f} x {sz:.1f} mm, "
        f"{stats['volume_cm3']:.1f} cm^3, {len(tris)} tris, "
        f"cradle reach {stats['max_reach_mm']:.1f} mm, "
        f"overhang {stats['max_overhang_deg']:.1f} deg"
    )
