"""Dual watch stand. Reuse the Duet base, tenons, cuff and STL checks."""
import importlib.util
from pathlib import Path
import math
import manifold3d as m
import numpy as np

here = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('duet', here.parents[1]/'watch-stand-codex/watch_stand_generator.py')
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
d.OUT = here.parents[2]/'stl-files'/'apple-watch-duo'
M = m.Manifold
PUCK_D = 28.5
DEPTH = 5.6
SLOT = 7.0
X = 25.0  # distance from the inside edge of the arm
TOP = d.R
FLOOR = TOP - DEPTH
R = PUCK_D/2 + 0.25

# Local frame: across the dial, up the dial, toward the wearer.
def place(part):
    return part.transform([[0,d.UP[0],d.FACE[0],d.CENTER[0]],
                           [0,d.UP[1],d.FACE[1],d.CENTER[1]],
                           [1,0,0,0]])

def box(lo,hi):
    return M.cube(np.subtract(hi,lo)).translate(lo)

def pocket():
    # Tangent 45 degree roof on the far side of the horizontal bore.
    # The cord slot runs all the way to the inside edge at the print bed.
    ring = m.CrossSection.circle(R,128)
    roof = m.CrossSection.hull_points(np.array([[R*0.5**0.5,-R*0.5**0.5],[R*0.5**0.5,R*0.5**0.5],[R*math.sqrt(2),0]]))
    recess = (ring+roof).extrude(DEPTH+2).translate((X,0,FLOOR))
    cord = box((-1,-SLOT/2,FLOOR),(X,SLOT/2,TOP+2))
    return recess + cord

def seat():
    return box((0,-16, FLOOR-2.4),(48,16,TOP)) - pocket()

def charger():
    # Extend the seat into the cuff. Leave material beyond the
    # pointed roof so the outer rim holds the puck.
    return (d.stem()+d.cuff(48)+place(seat())) - place(pocket())

def bed(parts):
    result=d.base()
    for arm,center in zip(parts,(-34,34)):
        x,y,_,xx,_,_=arm.bounding_box()
        result+=arm.translate((center-(x+xx)/2,48-y,0))
    return result

def test():
    return place(seat())

if __name__=='__main__':
    left,right=charger(),d.rest()
    base=d.base()
    l,r=d.assembled_rest(left,-1),d.assembled_rest(right)
    d.check_fit(base,right)
    assert (l ^ base).volume()<1e-5 and (l ^ r).volume()<1e-5
    puck=M.cylinder(DEPTH+0.5,PUCK_D/2, -1, 96).translate((X,0,FLOOR))
    cord=box((-12,-2.9,FLOOR+0.1),(X,2.9,TOP+0.3))
    for i in (0,1,4,10):
        assert (left ^ place((puck+cord).translate((0,0,i)))).volume()<1e-4
    d.export(test(),'apple_watch_duo_fit_test.stl',1)
    d.export(bed([left,right]),'apple_watch_duo.stl',3)
