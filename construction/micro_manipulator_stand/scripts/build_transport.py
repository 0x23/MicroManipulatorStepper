"""Travel configuration for the v4 stand. Run with FreeCAD Python.
The open hood clears the mechanism during installation. Fit the key, then the hatch.
All coordinates are in the stand frame, except the bed-oriented STL exports.
"""
import os
import sys

sys.dont_write_bytecode = True
import build_stand as B
import FreeCAD as App
import MeshPart
import Part

V = App.Vector
DOWN, IN = V(0, 0, -1), V(0, -1, 0)
FRONT, RIGHT = 70., 73.
WALL, ROOF, TOP = 2.8, 4., 142.
FLANGE = 7.
# Nominal unladen end effector. Leave clearance rather than preloading joints.
LO, HI = 33., 62.
BOTTOM, FACE = 101.5, 130.5
PLAY = .65
KEY_TOP = BOTTOM - PLAY
KEY_X, KEY_W, KEY_H = 52., 10., 6.
KEY_Z = KEY_TOP - KEY_H/2
SLIDE = .25
HATCH_T = 4.
INSERT_D, INSERT_H = 4.1, 5.     # short M3 heat-set insert, check supplier's pilot
M3_CLEAR = 3.5
HATCH_HOLES = [(16, 16), (16, 55), (58, 15)]
KEY_HOLES = [42., 62.]
BASE_HOLES = [B.FRONT_ROW[0], B.FRONT_ROW[-1], B.RIGHT_ROW[0], B.RIGHT_ROW[-1]]
BASE_FIX = [(V(x,y,B.BASE_T+FLANGE), DOWN) for x,y in BASE_HOLES]
HATCH_FIX = [(V(x,y,TOP+HATCH_T), DOWN) for x,y in HATCH_HOLES]
KEY_FIX = [(V(x,FRONT+4,KEY_Z), IN) for x in KEY_HOLES]


def rounded(x0, x1, y0, y1, z, h, r):
    corners = [(x0,y0,r),(x1,y0,r),(x1,y1,r),(x0,y1,r)]
    return Part.Face(B.rounded_wire(corners,z)).extrude(V(0,0,h))


def soften(s, z, radius):
    return s.makeFillet(radius, [e for e in s.Edges if abs(e.BoundBox.ZMin-z)<.001
                                 and abs(e.BoundBox.ZMax-z)<.001])


def bore(p, d, diameter, length):
    return Part.makeCylinder(diameter/2, length+1, p-d, d)


def ear(x, y):
    """External mounting tabs. The ramp supports the flange when printed roof down."""
    side = x > RIGHT
    normal = V(1,0,0) if side else V(0,1,0)
    along = V(0,1,0) if side else V(1,0,0)
    dist = x-RIGHT if side else y-FRONT
    origin = V(x,y,B.BASE_T) - normal*dist - along*9
    pts = [origin + normal*u + V(0,0,h) for u,h in
           ((-1,0),(dist+7,0),(dist+7,FLANGE),(-1,FLANGE+dist+8))]
    lug = Part.Face(Part.makePolygon(pts+pts[:1])).extrude(along*18)
    edges = [e for e in lug.Edges if abs(e.BoundBox.ZLength-FLANGE)<.01]
    lug = lug.makeFillet(4,edges)
    lug = lug.cut(B.cyl(x,y,B.BASE_T-1,4.6,FLANGE+2))
    return lug.cut(B.cyl(x,y,B.BASE_T+FLANGE,9,25))


def hood():
    """Continuous cover with a service opening above the moving platform."""
    z = B.BASE_T
    outer = rounded(-89,RIGHT,-87,FRONT,z,TOP-z,9)
    inner = rounded(-89+WALL,RIGHT-WALL,-87+WALL,FRONT-WALL,z-1,TOP-ROOF-z+1,9-WALL)
    s = soften(outer,TOP,3).cut(soften(inner,TOP-ROOF,1.5))
    # Flare the wall locally at the slot. The 45 degree runout leaves the
    # entrance clear for the front edge of the removable hatch.
    yz = [(63.8,KEY_Z-7), (68,KEY_Z-7), (68,110), (63.8,105.8)]
    pts = [V(38,y,z1) for y,z1 in yz]
    socket = Part.Face(Part.makePolygon(pts+pts[:1])).extrude(V(28,0,0))
    bosses = [B.cyl(x,y,TOP-9,11,6) for x,y in HATCH_HOLES]
    s = s.fuse([socket]+bosses+[ear(x,y) for x,y in BASE_HOLES]).removeSplitter()
    hatch = rounded(24,67,23,65.5,TOP-ROOF-3,ROOF+4,3)
    slot = B.box(KEY_X-KEY_W/2-SLIDE, KEY_X+KEY_W/2+SLIDE, 63, FRONT+1,
                 KEY_TOP-KEY_H-SLIDE, KEY_TOP+SLIDE)
    pilots = [bore(p+d*4,d,INSERT_D,INSERT_H+.4) for p,d in KEY_FIX+HATCH_FIX]
    return s.cut([hatch,slot]+pilots).removeSplitter()


def key():
    """A short shelf seats under the solid underside, clear of both pairs of rods."""
    plate = B.box(37,67,FRONT,FRONT+4,KEY_Z-7,KEY_Z+7)
    plate = plate.makeFillet(3,[e for e in plate.Edges if e.BoundBox.YLength>3.9])
    tongue = B.box(KEY_X-KEY_W/2,KEY_X+KEY_W/2,55,FRONT+1,KEY_TOP-KEY_H,KEY_TOP)
    tongue = tongue.makeFillet(1,[e for e in tongue.Edges if e.BoundBox.YMax<55.01])
    return plate.fuse(tongue).cut([bore(p,d,M3_CLEAR,5) for p,d in KEY_FIX])


def hatch():
    """Wrap the platform on four sides, leaving the linkage corner open."""
    plate = soften(rounded(9,71,8,69,TOP,HATCH_T,6),TOP+HATCH_T,1)
    # The locating lip enters the roof opening with 0.3 mm clearance.
    lip = rounded(24.3,66.7,23.3,65.2,TOP-3,4,2.7)
    plate = plate.fuse(soften(lip,TOP-3,.6))
    # A continuous rim transfers side loads into the top pad and adjacent
    # walls. The open corner clears the upper linkage throughout insertion.
    tip = 124.0  # stay above the joint hardware at Z=123.15
    outline = [(24.6,41,2), (56,41,1), (56,24,2.7), (66.4,24,2.7),
               (66.4,65,2.7), (24.6,65,2.7)]
    cap = Part.Face(B.rounded_wire(outline,tip)).extrude(V(0,0,TOP+1-tip))
    pocket = B.box(LO-PLAY,HI+PLAY,LO-PLAY,HI+PLAY,tip-1,FACE+PLAY)
    cap = soften(cap.cut(pocket),tip,.7)
    # Recessed padlock mark on the outside (print face down).
    z = TOP+HATCH_T-.8
    shackle = B.cyl(40,34,z,17,2).cut(B.cyl(40,34,z-1,12,4))
    mark = rounded(28,52,36,53,z,2,2).fuse(shackle).removeSplitter()
    mark = mark.cut(B.cyl(40,43,z-1,5,4).fuse(B.box(39,41,43,49,z-1,z+2)))
    return plate.fuse(cap).cut([mark]+[bore(p,d,M3_CLEAR,5) for p,d in HATCH_FIX])


def parts():
    return [('TravelHood',hood()), ('TravelKey',key()), ('TravelHatch',hatch())]


def export():
    for name,s in parts():
        assert B.clean(s),name
        s.exportStep(os.path.join(B.STAND_DIR,'cad',name+'.step'))
        shape = s.copy()
        shape.rotate(V(), V(1,0,0), -90 if name=='TravelKey' else 180)
        b = shape.optimalBoundingBox()
        shape.translate(V(-b.XMin,-b.YMin,-b.ZMin))
        mesh = MeshPart.meshFromShape(Shape=shape,LinearDeflection=.03,AngularDeflection=.15)
        assert mesh.isSolid(),name
        mesh.write(os.path.join(B.STAND_DIR,'stl',name+'.stl'))
        print(name, mesh.BoundBox, round(s.Volume/1000,1),'cm3')


if __name__ == '__main__':
    export()
