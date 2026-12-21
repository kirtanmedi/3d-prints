"""Tiny salt spoons. Print bowl up, with the flat underside on the bed.

Dimensions are in mm. Change the overall length to adjust the handle.
The bowl dimensions and depth control the scoop. Volume is a level geometric
fill, without the effects of print tolerances or grains piled on top.
Run with Python 3, manifold3d and NumPy.
"""
from pathlib import Path

import manifold3d as m
import numpy as np


# Filename, overall length, inside bowl axes before rounding, depth
SIZES = [
    ("salt_spoon.stl",       60.0, (16.0, 12.0), 3.6),
    ("salt_spoon_small.stl", 50.0, (12.0,  9.0), 3.2),
]
FLOOR = 1.4              # material under the deepest point
RIM = 1.4                # stock around the bowl before rounding
NECK = 5.6               # narrowest handle width
GRIP = 8.4               # width at the rounded end
THICKNESS = 3.2          # handle height
OUT = Path(__file__).resolve().parents[2] / "stl-files" / "salt-spoon"


def outline(length, bowl_size):
    """One side from the scoop tip to the handle end, with outward normals."""
    a, b = np.array(bowl_size) / 2 + RIM
    neck_x = a + 4
    grip_x = length - a - GRIP / 2
    if grip_x <= neck_x:
        raise ValueError("Increase overall length to leave room for the handle.")

    # Join the oval to a flared neck along the tangent of the oval.
    angle = np.deg2rad(49)
    t = np.linspace(np.pi, angle, 73)
    bowl = np.column_stack((a * np.cos(t), b * np.sin(t)))
    p = bowl[-1]
    q = p + [2.5, -2.5 * b / a / np.tan(angle)]
    r = np.array([neck_x - 3, NECK / 2])
    s = np.array([neck_x, NECK / 2])
    u = np.linspace(0, 1, 33)[1:, None]
    neck = (1-u)**3*p + 3*(1-u)**2*u*q + 3*(1-u)*u**2*r + u**3*s
    grip = np.column_stack((neck_x + (grip_x-neck_x)*u,
                            (NECK + (GRIP-NECK)*u*u*(3-2*u)) / 2))
    t = np.linspace(np.pi/2, 0, 33)[1:]
    end = np.column_stack((grip_x + GRIP/2*np.cos(t), GRIP/2*np.sin(t)))
    edge = np.vstack((bowl, neck, grip, end))
    edge[[0, -1], 1] = 0
    dx, dy = np.gradient(edge, axis=0).T
    normal = np.column_stack((-dy, dx))
    normal[[0, -1]] = [[-1, 0], [1, 0]]
    return edge, normal / np.linalg.norm(normal, axis=1)[:, None]


def blank(length, bowl_size, depth):
    """Sweep a printable bevel and a rolled top edge around the outline."""
    edge, normal = outline(length, bowl_size)
    def fade(start, length):
        u = np.clip((edge[:, 0] - start) / length, 0, 1)
        return u*u*(3-2*u)

    # Leave a level rim behind the dish before descending to the grip.
    blend = fade(bowl_size[0]/2 + RIM + 0.2, 9)
    height = (FLOOR+depth)*(1-blend) + THICKNESS*blend
    radius = 0.45 + 0.65*blend
    # Reduce the underside bevel earlier so the neck has a wide, flat foot.
    taper = fade(bowl_size[0]/2 - 5.5, 10)
    bevel = (FLOOR+depth-0.7)*(1-taper) + 1.2*taper

    def ring(inset, z):
        xy = edge - inset[:, None]*normal
        if np.any(xy[1:-1, 1] <= 0) or np.any(np.diff(xy[:, 0]) <= 0):
            raise ValueError("Edge profile folds back on itself. Widen the neck or reduce depth.")
        half = np.column_stack((xy, z))
        return np.vstack((half, half[-2:0:-1] * [1, -1, 1]))

    rings = [ring(0.8*bevel*(1-t)**2, bevel*t*(1.8-0.8*t))
             for t in np.linspace(0, 1, 9)]
    rings += [ring(radius*(1-np.cos(t)), height-radius*(1-np.sin(t)))
              for t in np.linspace(0, np.pi/2, 13)]

    # The rings run clockwise. Pair points on opposite sides to keep the top
    # level across the handle as it slopes down from the bowl.
    n = len(rings[0])
    i = np.arange(n*(len(rings)-1))
    j = i + 1 - (i % n == n-1)*n
    faces = np.vstack((np.column_stack((i, i+n, j)),
                       np.column_stack((j, i+n, j+n))))
    cap = []
    for k in range(n//2):
        if k:
            cap.append([k, k+1, n-k])
        if k+1 < n//2:
            cap.append([k+1, n-k-1, (n-k) % n])
    cap = np.array(cap)
    faces = np.vstack((faces, cap, cap[:, ::-1] + len(i)))
    return m.Manifold(m.Mesh64(np.vstack(rings), faces.astype(np.uint64)))


def cavity(bowl_size, depth):
    """Elliptical dish with a gently flattened center and a rounded inner lip."""
    a, b = np.array(bowl_size) / 2
    h = FLOOR + depth
    u = np.linspace(0, 0.98, 49)
    curve = np.column_stack((a*u, FLOOR + depth*(0.58*u**2 + 0.42*u**4)))
    t = np.linspace(0, 1, 11)[1:, None]
    lip = (1-t)**2*curve[-1] + 2*t*(1-t)*[a, h] + t*t*[a+0.2, h]
    profile = np.vstack((curve, lip, [a+0.2, h+1], [0, h+1]))
    return m.Manifold.revolve(m.CrossSection(profile), 128).scale([1, b/a, 1])


def write_stl(spoon, filename):
    if spoon.is_empty() or len(spoon.decompose()) != 1 or spoon.genus() != 0:
        raise ValueError(f"Expected one solid spoon, got {spoon.status()}")
    mesh = spoon.to_mesh()
    triangles = mesh.vert_properties[mesh.tri_verts, :3]
    v = triangles.astype(float)
    normals = np.cross(v[:, 1]-v[:, 0], v[:, 2]-v[:, 0])
    size = np.linalg.norm(normals, axis=1)
    if np.any(size < 1e-10):
        raise ValueError("Degenerate triangle in STL")
    normals /= size[:, None]
    above_bed = v[:, :, 2].max(axis=1) > 1e-5
    if normals[above_bed, 2].min() < -0.708:
        raise ValueError("Underside exceeds 45 degrees from vertical")
    rows = np.zeros(len(v), dtype=[("normal", "<3f4"), ("points", "<(3,3)f4"), ("attr", "<u2")])
    rows["normal"], rows["points"] = normals, triangles
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / filename).open("wb") as f:
        f.write(b"Tiny salt spoon | millimeters".ljust(80))
        f.write(len(rows).to_bytes(4, "little"))
        f.write(rows.tobytes())


def generate(filename, length, bowl_size, depth):
    body = blank(length, bowl_size, depth)
    spoon = body - cavity(bowl_size, depth)
    write_stl(spoon, filename)
    bounds = np.array(spoon.bounding_box()).reshape(2, 3)
    print(filename, np.round(bounds[1]-bounds[0], 2), "mm")
    print(f"Level capacity {(body.volume()-spoon.volume())/1000:.4f} mL")


if __name__ == "__main__":
    for size in SIZES:
        generate(*size)
