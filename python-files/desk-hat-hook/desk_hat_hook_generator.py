"""Slide-on hat knob for a 1.18 inch desktop. Dimensions in mm."""
from pathlib import Path
import math
import numpy as np
import manifold3d as m

OUT = Path(__file__).resolve().parents[2]/'stl-files'/'desk-hat-hook'
DESK = 30.0
GRIP = 0.35   # interference at the spring jaw
CLEAR = 0.65  # relief at the jaw root
WIDTH = 26.0
EDGE = 1.2
GAP = DESK + CLEAR

def profile(i):
    # Trace from the back of the upper jaw, with the desk extending right.
    pts = []
    def arc(x,y,r,a,b):
        r += i if b<a else -i
        for t in np.linspace(math.radians(a), math.radians(b), 33):
            pts.append([x+r*math.cos(t),y+r*math.sin(t)])
    arc(-1,GAP-1,5,90,180)
    arc(-2,0,4,180,270)
    arc(38,-2,2,-90,90)
    # Smooth shallow bump, zero slope at both ends.
    for t in np.linspace(0,math.pi*2,81):
        x=38-6*t/math.pi
        y=(CLEAR+GRIP)*(1-math.cos(t))/2
        slope=-(CLEAR+GRIP)*math.pi*math.sin(t)/12
        if t>0:
            pts.append([x+i*slope/math.hypot(1,slope), y-i/math.hypot(1,slope)])
    arc(2,2,2,-90,-180)
    arc(2,GAP-2,2,180,90)
    arc(34,GAP+2,2,-90,90)
    return np.array(pts)

def clip(width):
    # A 45 degree first bevel prints flat, then blends into a rounded edge.
    a=np.linspace(0,math.pi/4,9)
    rings=[(0,EDGE*(2-math.sqrt(2)))]
    rings += [(EDGE-EDGE*math.sin(t),EDGE*(1-math.cos(t))) for t in a[::-1]]
    rings += [(width-EDGE+EDGE*math.sin(t),EDGE*(1-math.cos(t)))
              for t in np.linspace(0,math.pi/2,17)]
    loops=[profile(i) for z,i in rings]
    n=len(loops[0])
    vertices=np.vstack([np.column_stack([p,np.full(n,z)]) for p,(z,i) in zip(loops,rings)])
    j=np.arange(n*(len(loops)-1))
    k=np.where(j%n==n-1,j+1-n,j+1)
    faces=np.vstack([np.c_[j,k,k+n],np.c_[j,k+n,j+n],
                     m.triangulate([loops[0]])[:,::-1],
                     m.triangulate([loops[-1]])+(len(loops)-1)*n])
    return m.Manifold(m.Mesh64(vertices,faces.astype(np.uint64)))

def knob():
    # A softly rolled circular button centered on the desk edge. The lower
    # quadrant blends into two 45 degree tangents and a short flat on the bed.
    mid = GAP / 2
    def section(x,r):
        flat = math.sqrt(2)*r - WIDTH/2
        pts = [(x,mid-flat,0),(x,mid+flat,0)]
        for a in np.linspace(-math.pi/4,5*math.pi/4,97):
            pts.append((x,mid+r*math.cos(a),WIDTH/2+r*math.sin(a)))
        return pts

    rings = []
    for a in np.linspace(0,math.pi/2,17):
        rings.extend(section(-29-3*math.sin(a),10+3*math.cos(a)))
        rings.extend(section(-24+2*math.sin(a),11+2*math.cos(a)))
    button = m.Manifold.hull_points(np.array(rings))
    # Rounded saddle with a flat bed contact. Embed both ends into solid
    # material to keep the joint continuous in the print direction.
    outline = [(mid-4,0),(mid+4,0),(mid+6,2)]
    outline += [(mid+6*math.cos(a),14+6*math.sin(a))
                for a in np.linspace(0,math.pi,65)]
    outline.append((mid-6,2))
    neck = m.CrossSection([np.array(outline)]).extrude(20).transform(
        [[0,0,1,-24.5],[1,0,0,0],[0,1,0,0]])
    return button + neck

def save(part,name):
    assert part.status()==m.Error.NoError and len(part.decompose())==1 and part.genus()==0
    mesh=part.to_mesh()
    tri=mesh.vert_properties[mesh.tri_verts,:3].astype(float)
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    lengths=np.linalg.norm(normal,axis=1)
    assert lengths.min()>1e-8
    normal/=lengths[:,None]
    assert normal[tri[:,:,2].max(1)>0,2].min()>-0.708
    # The seated desk only deflects the lower spring bump.
    desk=m.Manifold.cube((60,DESK,50)).translate((2.1,CLEAR,0))
    overlap=part ^ desk
    assert 26 < overlap.bounding_box()[0] < 32 and overlap.bounding_box()[3]<38
    records=np.zeros(len(tri),dtype=[('n','<3f4'),('v','<9f4'),('attr','<u2')])
    records['n']=normal
    records['v']=tri.reshape(-1,9)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/name).write_bytes(b'Desk hat hook, mm'.ljust(80)+len(tri).to_bytes(4,'little')+records.tobytes())
    print(name,part.bounding_box(),overlap.bounding_box())

if __name__=='__main__':
    save(clip(WIDTH)+knob(),'desk_hat_hook.stl')
    save(clip(9),'desk_hat_hook_fit_test.stl')
