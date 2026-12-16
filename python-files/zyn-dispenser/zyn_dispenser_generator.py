#!/usr/bin/env python3
"""
Slip-on lid for the Zyn can dispenser (stl-files/zyn-dispenser/zyn_dispenser.stl).

The dispenser itself was made elsewhere; this script only makes its lid. The
dispenser is a round tube, 80 mm across and 110 mm tall, with a viewing slot up
the front that stops 5 mm below the top. The lid is a cap that slips down over
the top of the tube by LID_SKIRT mm, so it covers the open top without taking
any room from the cans inside, and the skirt ends right where the slot does.

Side view (cut through the middle), as it sits on the dispenser:

      _______________________
     (_____________________)   <- lid top (LID_TOP thick), rounded edges
     | |                 | |
     | |    dispenser    | |   <- skirt (LID_SKIRT) over the top of the tube,
     | |      tube       | |      LID_CLEAR gap on each side
       |                 |

The lid prints upside down (its top on the bed), with no supports. A small
lead-in at the rim helps it start onto the tube.

If the lid is too tight, raise LID_CLEAR by 0.1; if it's loose, lower it. The
fit test is just the skirt ring with a thin top, so you can check the fit in a
few minutes before printing the full lid.

Writes to stl-files/zyn-dispenser/:
  zyn_dispenser_lid.stl           the lid, upside down, no supports
  zyn_dispenser_lid_fit_test.stl  the lid's skirt ring only, to test the fit

Needs: pip install manifold3d numpy
"""
import math
import os
import struct

import numpy as np
from manifold3d import CrossSection, Manifold

# ---------------- parameters (mm) ----------------
TUBE_D    = 80.0    # outside diameter of the dispenser tube (measured from zyn_dispenser.stl)
SLOT_TOP  = 5.0     # the viewing slot stops this far below the top of the tube
LID_CLEAR = 0.3     # gap between the lid and the tube on each side
LID_WALL  = 2.0     # skirt thickness
LID_TOP   = 2.4     # lid top thickness
LID_SKIRT = 5.0     # how far the lid slips down over the tube (keep <= SLOT_TOP
                    # so the lid doesn't cover the top of the viewing slot)
EDGE      = 1.2     # rounding of the lid's top edge (on the bed while printing)
RIM_EDGE  = 0.8     # rounding of the skirt's bottom edge
LEAD_IN   = 0.6     # size of the lead-in chamfer inside the rim
TEST_TOP  = 1.0     # top thickness of the fit test ring
TEST_LIP  = 4.0     # how far the fit test's top reaches in from the skirt
OUT_DIR   = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          "..", "..", "stl-files", "zyn-dispenser"))
SEG = 360
# -------------------------------------------------

R_IN = TUBE_D / 2 + LID_CLEAR
R_OUT = R_IN + LID_WALL
assert LID_SKIRT <= SLOT_TOP, "the skirt would cover the top of the viewing slot"


def arc(cx, cy, r, a0, a1, steps=12):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / steps)),
             cy + r * math.sin(math.radians(a0 + (a1 - a0) * k / steps)))
            for k in range(steps + 1)]


def cap(top, hole_r=0.0):
    """Lid revolved from its (r, z) profile, upside down: z = 0 is the lid's top.

    top is the thickness of the lid's top; hole_r > 0 cuts a hole through it.
    """
    h = top + LID_SKIRT
    pts = [(hole_r, 0.0)]
    pts += arc(R_OUT - EDGE, EDGE, EDGE, -90, 0)                  # rounded top edge
    pts += arc(R_OUT - RIM_EDGE, h - RIM_EDGE, RIM_EDGE, 0, 90)   # rounded rim, outside
    pts += [(R_IN + LEAD_IN, h), (R_IN, h - LEAD_IN),             # lead-in at the rim
            (R_IN, top), (hole_r, top)]
    return Manifold.revolve(CrossSection([pts]), SEG)


def build_lid():
    return cap(LID_TOP)


def build_fit_test():
    return cap(TEST_TOP, hole_r=R_IN - TEST_LIP)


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
    for name, part in (("zyn_dispenser_lid.stl", build_lid()),
                       ("zyn_dispenser_lid_fit_test.stl", build_fit_test())):
        write_stl(os.path.join(OUT_DIR, name), part, "Zyn dispenser lid")
        report(name, part)
