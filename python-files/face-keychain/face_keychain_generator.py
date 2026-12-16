#!/usr/bin/env python3
r"""
Two-color portrait keychain made from a selfie.

A flat plate in the shape of the head (face, ears, hair and neck) prints in the
first color. On top of it, the dark parts of the face stand up LINE_H mm and
print in the second color: the hair, the glasses, the eyes, the nose, the
mouth, the jaw line, and an outline around the edge like a sticker. Swap
filament (pause) at PLATE_H mm, and the face comes out drawn in black on a
light plate. A tab at the top takes a key ring.

There are two sizes. The keychain is HEAD_H = 50 mm tall. The large version
(--large, the LARGE settings below) is 100 mm tall: at that size the nozzle can
draw much finer lines, so it picks up softer shadows on the face (the sides of
the nose, the cheeks, the eyebrows) and cuts the light strands out of the hair.

Side view:
             ____   ____        <- raised lines (second color), LINE_H tall
     _______|    |_|    |___
    |___________________________|  <- plate (first color), PLATE_H thick
    ^ bottom edge stepped in a little, so it doesn't flare on the bed

How it's built from the photo (each person's photo settings are in PEOPLE):
  - Head outline: skin found by color (warm, saturated pixels), plus the hair
    (very dark pixels touching the top of the head), cut off at NECK_CUT. If the
    background is skin-colored, trace the outline by hand instead (HEAD); the
    hair is then the dark area inside it, above HAIR_ABOVE.
  - Features: pixels clearly darker than the skin around them (the shadows of
    the eyes, nose, mouth and jaw), kept only inside the face.
  - Glasses: clear rims don't show up as dark, so frames are drawn from the
    LENS_* and BRIDGE / TEMPLE points, traced by hand from the photo. A mouth too
    soft to pick up can be traced too (MOUTH).
Everything is in photo pixels until it's scaled to HEAD_H mm tall.

Usage (person is a name in PEOPLE; the photo must be the one its settings were traced from):
  python3 face_keychain_generator.py kirtan path/to/photo.png             # keychain
  python3 face_keychain_generator.py --large miguel path/to/photo.png     # large version

Writes to stl-files/face-keychain/:
  <person>_face_keychain.stl        the whole keychain, one body; pause at PLATE_H to swap color
  <person>_face_keychain_plate.stl  first color only   } for printers that take one
  <person>_face_keychain_lines.stl  second color only  } file per color
  <person>_face_portrait*.stl       the same three files for the large version

Needs: pip install manifold3d numpy pillow contourpy
"""
import math
import os
import struct
import sys

import contourpy
import numpy as np
from manifold3d import CrossSection, JoinType, Manifold
from PIL import Image, ImageFilter

# ---------------- parameters ----------------
# sizes in mm
HEAD_H    = 50.0    # height from the top of the hair to the bottom of the neck
PLATE_H   = 2.0     # plate thickness (first color); pause here to swap filament
LINE_H    = 1.0     # how far the lines stand up (second color)
OUTLINE   = 1.2     # width of the outline around the edge
MIN_LINE  = 0.7     # thinner bits than this are dropped (they wouldn't print cleanly)
MIN_AREA  = 1.0     # specks smaller than this (mm^2) are dropped
MOUTH_W   = 1.0     # width of the mouth line
SMOOTH    = 0.5     # rounds off the jagged pixel edges of the outline
FRAME_W   = 0.9     # glasses frame width
TAB_R     = 4.5     # key ring tab radius
HOLE_R    = 2.1     # key ring hole radius (4.2 mm across)
STEP      = 0.3     # how far the bottom 0.4 mm is stepped in (stops the first layer flaring)
FEATURE   = 20      # features: this much darker than the skin around them (0-255)
FEAT_BLUR = 2.0     # blur before looking for features (px); lower keeps finer shadows
HAIR_LIGHT = 0      # > 0: cut hair strands this much lighter than the hair around them
                    # out of the hair (0-255); 0 keeps the hair solid
FACE_IN   = 12      # features closer than this to the face edge are ignored (px)

# Each person's photo, in pixel coordinates (column, row) of the original image.
#   NECK_CUT   bottom of the keychain
#   FACE_PT    a point on the face
#   HEAD       head outline traced by hand; leave it out to find the head by skin color
#              (works when the background isn't skin-colored)
#   HAIR_PT    with no HEAD: a point in the hair, which is the dark area around it
#   HAIR_MAXY  with no HEAD: hair isn't looked for below this row
#   HAIR_ABOVE with HEAD: hair is the dark area inside the outline, above this line
#              (keep the line below the hair but above the eyebrows)
#   DARK       hair: pixels darker than this (0-255, brightest channel)
#   Any of the settings above (FEATURE, HAIR_LIGHT, ...) can be set here too, to
#   suit the photo; LARGE={...} holds ones for the large version only.
#   LENS_L/R, BRIDGE, TEMPLE   glasses, if any: lens center and half width/height,
#              and the bridge and arm as lines
#   MOUTH      line between the lips, if the photo is too soft to pick it up
PEOPLE = {
    "kirtan": dict(
        NECK_CUT=1215, FACE_PT=(430, 1000), HAIR_PT=(450, 520), HAIR_MAXY=820, DARK=70,
        LENS_L=((291, 772), (86, 83)), LENS_R=((551, 781), (97, 87)),
        BRIDGE=[(372, 722), (415, 716), (458, 724)], TEMPLE=[(646, 745), (692, 752)],
        MOUTH=[(300, 948), (350, 962), (415, 970), (475, 968), (530, 955)],
    ),
    "miguel": dict(
        NECK_CUT=659, FACE_PT=(330, 430), DARK=95,
        HEAD=[(230, 45), (270, 38), (320, 40), (360, 52), (395, 70), (425, 95), (450, 120),
              (470, 150), (480, 185), (482, 215), (475, 250), (465, 280), (455, 305), (440, 330),
              (425, 352), (418, 385), (422, 410), (415, 440), (405, 465), (390, 482), (385, 500),
              (375, 540), (360, 580), (345, 610), (325, 632), (295, 650), (255, 660), (210, 658),
              (172, 642), (145, 610), (125, 570), (110, 525), (100, 482), (85, 470), (75, 440),
              (70, 400), (70, 360), (75, 330), (78, 300), (72, 270), (70, 240), (75, 210),
              (85, 180), (100, 150), (120, 120), (145, 95), (170, 72), (200, 55)],
        HAIR_ABOVE=[(0, 400), (92, 345), (112, 298), (398, 298), (406, 330), (416, 360),
                    (428, 388), (450, 405), (600, 405)],
        LARGE=dict(FEATURE=24),
    ),
}
NAME      = "face_keychain"     # file names are <person>_<NAME>*.stl
OUT_DIR   = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          "..", "..", "stl-files", "face-keychain"))

# the large version: changes from the settings above
LARGE = dict(
    NAME="face_portrait",
    HEAD_H=100.0,
    PLATE_H=2.4,
    OUTLINE=1.8,
    MIN_LINE=0.6,
    MIN_AREA=0.35,
    MOUTH_W=1.4,
    FRAME_W=1.4,
    FEATURE=14,
    FEAT_BLUR=1.2,
    HAIR_LIGHT=10,
    TAB_R=6.0,
    HOLE_R=2.6,
)
# -------------------------------------------------
SETTINGS = {"HEAD_H", "PLATE_H", "LINE_H", "OUTLINE", "MIN_LINE", "MIN_AREA", "MOUTH_W",
            "SMOOTH", "FRAME_W", "TAB_R", "HOLE_R", "STEP", "FEATURE", "FEAT_BLUR",
            "HAIR_LIGHT", "FACE_IN", "NAME"}


def px(pt):
    """Photo pixel (column, row) -> drawing coordinates (x right, y up)."""
    return [float(pt[0]), -float(pt[1])]


PAD = 5


def mask_to_cs(mask):
    """Region where mask is true, as a CrossSection in drawing coordinates."""
    z = np.pad(mask.astype(float), PAD)              # so shapes at the photo's edge close
    z = np.asarray(Image.fromarray((z * 255).astype(np.uint8))
                   .filter(ImageFilter.GaussianBlur(1.5))) / 255.0
    lines = contourpy.contour_generator(z=z).lines(0.5)
    polys = [np.array([px((x - PAD, y - PAD)) for x, y in ln]) for ln in lines if len(ln) > 3]
    if not polys:
        return CrossSection()
    # An outline inside an even number of others is a boundary (wind it positive);
    # inside an odd number, it's a hole (wind it negative).
    boxes = np.array([[q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()] for q in polys])
    out = []
    for i, q in enumerate(polys):
        x, y = q[0]
        depth = 0
        for j in np.nonzero((boxes[:, 0] <= x) & (x <= boxes[:, 2]) &
                            (boxes[:, 1] <= y) & (y <= boxes[:, 3]))[0]:
            if j != i and inside(x, y, polys[j]):
                depth += 1
        ccw = polygon_area(q) > 0
        out.append(q if ccw == (depth % 2 == 0) else q[::-1])
    return CrossSection(out)


def inside(x, y, poly):
    """Is (x, y) inside poly (ray casting)?"""
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    cross = (y0 > y) != (y1 > y)
    xs = x0 + (y - y0) * (x1 - x0) / np.where(y1 == y0, 1e-12, y1 - y0)
    return np.count_nonzero(cross & (x < xs)) % 2 == 1


def poly_cs(pts):
    """CrossSection from a polygon given in photo pixels, whichever way it winds."""
    q = np.array([px(t) for t in pts])
    return CrossSection([q if polygon_area(q) > 0 else q[::-1]])


def smooth_loop(pts, n=8):
    """Closed Catmull-Rom curve through pts, n points per span."""
    p = np.array(pts, dtype=float)
    out = []
    for i in range(len(p)):
        p0, p1, p2, p3 = p[i - 1], p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                              + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    return out


def component_at(cs, pt):
    """The piece of cs that contains pt."""
    probe = CrossSection.square([2, 2], True).translate(px(pt))
    for part in cs.decompose():
        if (part ^ probe).area() > 0:
            return part
    raise ValueError(f"nothing found at {pt}; check the point")


def fill_holes(cs):
    """Keep only the outer boundaries of cs."""
    outer = [p for p in cs.to_polygons() if polygon_area(p) > 0]
    return CrossSection(outer)


def polygon_area(p):
    p = np.asarray(p)
    return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])


def ellipse(c, r, n=96):
    return CrossSection.circle(1.0, n).scale(list(r)).translate(px(c))


def polyline(pts, w):
    """Stroke through pts, w wide, with round ends."""
    out = CrossSection()
    for a, b in zip(pts, pts[1:]):
        out += CrossSection.batch_hull([CrossSection.circle(w / 2, 24).translate(px(a)),
                                        CrossSection.circle(w / 2, 24).translate(px(b))])
    return out


def clean(cs, min_area, eps=0.01):
    """Drop pieces smaller than min_area and the zero-width slivers offsets leave behind."""
    keep = [p for p in cs.simplify(eps).decompose() if p.area() >= min_area]
    out = CrossSection()
    for p in keep:
        out += CrossSection([q for q in p.to_polygons() if abs(polygon_area(q)) > eps])
    return out


def open_(cs, r):
    """Drop parts thinner than 2 r."""
    return cs.offset(-r, JoinType.Round, 2.0, 48).offset(r, JoinType.Round, 2.0, 48)


def close_(cs, r):
    """Fill notches narrower than 2 r."""
    return cs.offset(r, JoinType.Round, 2.0, 48).offset(-r, JoinType.Round, 2.0, 48)


def build(photo, person):
    P = PEOPLE[person]
    im = Image.open(photo).convert("RGB")
    a = np.asarray(im).astype(float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    hi, lo = a.max(-1), a.min(-1)
    sat = (hi - lo) / (hi + 1e-6)
    rows = np.arange(a.shape[0])[:, None]

    neck = P["NECK_CUT"]
    skin = (r > g) & (g >= b * 0.9) & (sat > 0.18) & (hi > 60) & (r - b > 25) & (rows < neck + 20)
    if "HEAD" in P:
        # outline traced by hand; the hair is the dark area in it above HAIR_ABOVE
        head = poly_cs(smooth_loop(P["HEAD"]))
        line = P["HAIR_ABOVE"]
        above = poly_cs(line + [(line[-1][0], -1e4), (line[0][0], -1e4)])
        dark = mask_to_cs(hi < P["DARK"]) ^ head ^ above
        hair = clean(open_(close_(dark, 6), 3), 400.0)
        face = head - hair
    else:
        # skin found by color, plus the dark hair touching it
        face = fill_holes(component_at(mask_to_cs(skin), P["FACE_PT"]))
        hair_mask = (hi < P["DARK"]) & (rows < P["HAIR_MAXY"])
        hair = fill_holes(component_at(mask_to_cs(hair_mask), P["HAIR_PT"]))
        head = fill_holes(close_(face + hair, 8))
    top = -head.bounds()[3]                              # row of the top of the head
    head = head ^ CrossSection.square([10000, neck - top + 50]).translate([-5000, -neck])

    # features: clearly darker than the skin around them, inside the face
    gray = im.convert("L")
    fine = np.asarray(gray.filter(ImageFilter.GaussianBlur(FEAT_BLUR))).astype(float)
    local = np.asarray(gray.filter(ImageFilter.GaussianBlur(28))).astype(float)
    feats = mask_to_cs(fine < local - FEATURE) ^ face.offset(-FACE_IN, JoinType.Round, 2.0, 48)

    # light strands in the hair (brighter than the hair right around them)
    if HAIR_LIGHT > 0:
        near = np.asarray(gray.filter(ImageFilter.GaussianBlur(8))).astype(float)
        strands = mask_to_cs((fine > near + HAIR_LIGHT) & (rows < neck))
        hair_lines = hair - (strands ^ hair.offset(-6, JoinType.Round, 2.0, 48))
    else:
        hair_lines = hair

    # glasses and mouth, traced from the photo (if given)
    w = FRAME_W / (HEAD_H / (neck - top))              # frame width in pixels
    traced = CrossSection()
    if "MOUTH" in P:
        traced += polyline(P["MOUTH"], MOUTH_W / FRAME_W * w)
    if "LENS_L" in P:
        traced += polyline(P["BRIDGE"], w * 1.4) + polyline(P["TEMPLE"], w * 1.2)
        for c, rr in (P["LENS_L"], P["LENS_R"]):
            traced += ellipse(c, rr) - ellipse(c, (rr[0] - w, rr[1] - w))

    # to mm: centered left-right, y up, bottom of the neck at y = 0
    s = HEAD_H / (neck - top)
    cx = (head.bounds()[0] + head.bounds()[2]) / 2

    def mm(cs):
        return cs.translate([-cx, neck]).scale([s, s])

    head, hair, feats, traced = mm(head), mm(hair_lines), mm(feats), mm(traced)
    head = clean(open_(close_(head, SMOOTH), SMOOTH), 100.0)
    outline = head.offset(OUTLINE, JoinType.Round, 2.0, 48)
    tab_c = [0.0, head.bounds()[3] + OUTLINE + TAB_R * 0.35]
    tab = CrossSection.circle(TAB_R, 64).translate(tab_c)
    hole = CrossSection.circle(HOLE_R, 48).translate(tab_c)

    plate = clean((outline + tab) - hole, 100.0)
    feats = clean(open_(feats, MIN_LINE / 2), MIN_AREA)
    lines = (hair + feats + traced) ^ head
    lines = open_(lines, MIN_LINE / 2) + (outline - head)
    lines = clean(lines - hole.offset(0.8, JoinType.Round, 2.0, 48), MIN_AREA)
    return plate, lines


def use_settings(person, large):
    """Switch to the large version's settings and the person's own, if any."""
    if large:
        globals().update(LARGE)
    own = {k: v for k, v in PEOPLE[person].items() if k in SETTINGS}
    globals().update(own)
    if large:
        globals().update(PEOPLE[person].get("LARGE", {}))


def solid(cs, z0, h, step):
    """Extrude cs from z0 to z0 + h, with its bottom 0.4 mm stepped in by step."""
    if step <= 0:
        return cs.extrude(h).translate([0, 0, z0])
    foot = cs.offset(-step, JoinType.Round, 2.0, 48).extrude(0.4)
    return (foot + cs.extrude(h - 0.4).translate([0, 0, 0.4])).translate([0, 0, z0])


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
    args = sys.argv[1:]
    large = "--large" in args
    if large:
        args.remove("--large")
    if len(args) != 2 or args[0] not in PEOPLE:
        sys.exit(f"usage: face_keychain_generator.py [--large] <{'|'.join(PEOPLE)}> path/to/photo")
    person, photo = args
    use_settings(person, large)
    plate_cs, lines_cs = build(photo, person)
    plate = solid(plate_cs, 0.0, PLATE_H, STEP)
    lines = solid(lines_cs, PLATE_H, LINE_H, 0.0)
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, part in ((f"{person}_{NAME}.stl", plate + lines),
                       (f"{person}_{NAME}_plate.stl", plate),
                       (f"{person}_{NAME}_lines.stl", lines)):
        write_stl(os.path.join(OUT_DIR, name), part, "Face keychain")
        report(name, part)
    print(f"pause / swap filament at {PLATE_H:.1f} mm")
