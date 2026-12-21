"""One-swap pixel frog. Dimensions in mm."""
from pathlib import Path
import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, Mesh

WIDTH, HEIGHT, RADIUS = 30, 24, 4
BASE, RELIEF, PIXEL = 1.2, 0.8, 1.8
ART = [
    "..###...###..",
    ".#####.#####.",
    ".##.#####.##.",
    ".##.#####.##.",
    "##..#####..##",
    "##..#####..##",
    "##..#####..##",
    ".##.......##.",
    "..#########..",
    "....#####....",
]


def build():
    plate = CrossSection.square((WIDTH-2*RADIUS, HEIGHT-2*RADIUS), True)
    plate = plate.offset(RADIUS, JoinType.Round, 2.0, 64).extrude(BASE)
    face = CrossSection()
    for i, line in enumerate(ART):
        for j, pixel in enumerate(line):
            if pixel == '#':
                x = (j-len(line)/2)*PIXEL
                y = (len(ART)/2-i-1)*PIXEL
                face += CrossSection.square((PIXEL, PIXEL)).translate((x, y))
    return plate + face.extrude(RELIEF+0.1).translate((0, 0, BASE-0.1))


def save(part):
    mesh = part.to_mesh()
    triangles = mesh.vert_properties[mesh.tri_verts, :3]
    records = np.zeros(len(triangles), dtype=[('n','<3f4'),('v','<9f4'),('attr','<u2')])
    normals = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    lengths = np.linalg.norm(normals, axis=1)
    assert lengths.min() > 0
    records['n'] = normals / lengths[:,None]
    records['v'] = triangles.reshape(-1,9)
    vertices, indices = np.unique(records['v'].reshape(-1,3), axis=0, return_inverse=True)
    check = Manifold(Mesh(vertices, indices.reshape(-1,3).astype(np.uint32)))
    assert len(check.decompose()) == 1 and check.genus() == 0
    assert np.isclose(check.slice(BASE+0.1).area(), sum(r.count('#') for r in ART)*PIXEL**2)
    out = Path(__file__).resolve().parents[2] / 'stl-files' / 'frog-color-test'
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'frog_color_test.stl'
    path.write_bytes(b'Pixel frog'.ljust(80,b'\0') + len(records).to_bytes(4,'little') + records.tobytes())
    print(path, check.bounding_box(), check.volume(), check.status())


if __name__ == '__main__':
    save(build())
