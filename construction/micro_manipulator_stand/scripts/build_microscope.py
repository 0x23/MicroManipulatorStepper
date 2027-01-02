"""Generate the printable 2020 foot and microscope clamp with FreeCAD Python.
All shapes are in stand coordinates (mm). STLs are oriented for printing at Z=0.
"""
import math
import os
import sys

sys.dont_write_bytecode = True
import build_stand as B
import FreeCAD as App
import Part
import MeshPart

V = App.Vector
X, Y = B.FRONT_ROW[-1][0] + 17, B.FRONT_ROW[-1][1] + 3  # centre of post
FOOT_T = 7.0
POST_Z = B.BASE_T + FOOT_T
POST_LENGTH = 250.0
SLOT = 6.0
WALL = 6.0                         # M4x12 projects 6 mm into the slot
CX, CY = 47.5, 47.5                # neutral optical axis
BODY_D = 33.0
BORE = BODY_D + 0.30
R = BORE / 2 + 5.0
ARM_Z, ARM_H = 210.0, 28.0         # bottom and height of sliding clamp
PINCH_X = CX - R - 6.0
M4 = 4.5
DOWN, RIGHT, FRONT = V(0, 0, -1), V(1, 0, 0), V(0, 1, 0)
BRACE_H = 56.0
SIDE_GAP = 0.6
BASE_SCREWS = [(V(x, y, POST_Z), DOWN) for x, y in B.FRONT_ROW[-2:] + B.RIGHT_ROW[-1:]]
# (head seat, inward direction) for two screws on each bearing face
FOOT_SCREWS = [(V(X, Y + 10 + WALL, POST_Z + h), -FRONT) for h in (9, BRACE_H - 9)]
FOOT_SCREWS += [(V(X + 10 + WALL, Y, POST_Z + h), -RIGHT) for h in (9, BRACE_H - 9)]
ARM_SCREWS = [(V(X, Y - 10 - WALL, ARM_Z + h), FRONT) for h in (7, ARM_H - 7)]
PINCH = (V(PINCH_X, CY - 10, ARM_Z + ARM_H / 2), FRONT)


def drill(s, screws, length):
    return s.cut([Part.makeCylinder(M4 / 2, length + 2, p - d, d) for p, d in screws])


def slab(corners, z, height):
    return Part.Face(B.rounded_wire(corners, z)).extrude(V(0, 0, height))


def corner_clearance():
    """Offset the stand's front, diagonal and right edges, including the two arcs."""
    ax, ay = B.OUTLINE[5]
    bx, by = B.OUTLINE[6]
    dx, dy = bx - ax, ay - by
    length = math.hypot(dx, dy)
    g, r = SIDE_GAP, B.PLATE_R + SIDE_GAP
    return slab([(0, 0, 0), (0, ay + g, 0),
                 (ax + g * dy / (length + dx), ay + g, r),
                 (bx + g, by + g * dx / (length + dy), r),
                 (bx + g, 0, 0)], -1, B.BASE_T + 1)


def foot(table=True):
    """Three-point L plate with an integral return down to the table."""
    x0 = B.FRONT_ROW[-2][0] - 8
    side, front = X + 10 + WALL, Y + 10 + WALL
    inner, back = B.TABLE_RIGHT - 12, B.RIGHT_ROW[-1][1] - 8
    plate = slab([(x0, Y - 12, 5), (inner, Y - 12, 6), (inner, back, 5),
                  (side, back, 5), (side, front, 0), (x0, front, 5)],
                 0, POST_Z).cut(corner_clearance())

    def rib(points, direction):
        pts = [V(x, y, POST_Z + h) for x, y, h in points]
        return Part.Face(Part.makePolygon(pts + pts[:1])).extrude(direction)

    long_rib = rib([(X + 10, back + 9, 0), (X + 10, front, 0),
                    (X + 10, front, BRACE_H), (X + 10, Y - 12, BRACE_H)],
                   RIGHT * WALL)
    cross_rib = rib([(x0 + 9, Y + 10, 0), (side, Y + 10, 0),
                     (side, Y + 10, BRACE_H), (X - 13, Y + 10, BRACE_H)],
                    FRONT * WALL)
    solid = plate.fuse([long_rib, cross_rib]).removeSplitter()

    def fillet(radius, select):
        nonlocal solid
        edges = [e for e in solid.Edges if select(e.BoundBox)]
        assert edges, "missing foot fillet edges"
        solid = solid.makeFillet(radius, edges)

    # Roll the two ramps into the plate and crown, then soften the outside corner.
    fillet(10, lambda b: b.ZLength < .01 and b.ZMin > POST_Z - .01 and
           abs(b.XLength + b.YLength - WALL) < .01 and
           (b.XMin > side - WALL - .01 or b.YMin > front - WALL - .01))
    fillet(5, lambda b: b.XMin > side - .01 and b.YMin > front - .01)
    fillet(1.4, lambda b: b.ZLength > 20 and b.YLength > 15 and b.XMin > side - .01)
    fillet(0.8, lambda b: b.ZMax < .01)

    # Keep the original washer, head and driver accessible through the wing.
    if table:
        solid = solid.cut(B.cyl(B.TABLE_RIGHT, B.TABLE_FRONT, B.BASE_T - 1, 16, FOOT_T + 2))
    return drill(drill(solid, BASE_SCREWS, FOOT_T), FOOT_SCREWS, WALL).removeSplitter()


def arm():
    """Split collar with an M4 pinch bolt, printed flat with the bore vertical."""
    ring = B.cyl(CX, CY, ARM_Z, 2 * R, ARM_H)
    y0 = Y - 10 - WALL
    bridge = slab([(CX, CY - 12, 1), (CX + 12, CY - 16, 3),
                   (X - 7, y0, 2), (X + 10, y0, 2), (X + 10, Y - 10, 2),
                   (CX, Y - 10, 1)], ARM_Z, ARM_H)
    lug = slab([(PINCH_X - 6, CY - 10, 3), (CX - R + 5, CY - 10, 1),
                (CX - R + 5, CY + 10, 1), (PINCH_X - 6, CY + 10, 3)], ARM_Z, ARM_H)
    solid = ring.fuse([bridge, lug]).removeSplitter()
    solid = solid.cut(B.cyl(CX, CY, ARM_Z - 1, BORE, ARM_H + 2))
    solid = solid.cut(B.box(PINCH_X - 8, CX, CY - 1.5, CY + 1.5, ARM_Z - 1, ARM_Z + ARM_H + 1))
    return drill(drill(solid, ARM_SCREWS, WALL), [PINCH], 20).removeSplitter()


def extrusion():
    """Representative slot-6 profile, with 1.8 mm lips and a central pilot."""
    post = slab([(X + dx, Y + dy, 1) for dx, dy in
                 ((-10, -10), (10, -10), (10, 10), (-10, 10))], POST_Z, POST_LENGTH)
    z, end = POST_Z - 1, POST_Z + POST_LENGTH + 1
    cuts = [B.cyl(X, Y, z, 4.2, end - z)]
    for angle in range(0, 360, 90):
        a = SLOT / 2
        outline = [(-a, 11), (a, 11), (a, 8.2), (5.3, 8.2), (5.3, 6.4),
                   (2.4, 3.5), (-2.4, 3.5), (-5.3, 6.4), (-5.3, 8.2), (-a, 8.2)]
        cut = B.prism([(X + x, Y + y) for x, y in outline], z, end - z)
        cut.rotate(V(X, Y, 0), V(0, 0, 1), angle)
        cuts.append(cut)
    return post.cut(cuts).removeSplitter()


def t_nut(p, d):
    centre = p + d * (WALL + 1.8 + 2)
    across = V(-d.y, d.x, 0)
    pts = [centre + across * w + d * depth for w, depth in
           ((-4.8, -2), (4.8, -2), (4.8, 0), (2.8, 2), (-2.8, 2), (-4.8, 0))]
    blank = B.prism([(pt.x, pt.y) for pt in pts], centre.z - 5, 10)
    return blank.cut(Part.makeCylinder(2, 6, centre - d * 3, d))


def pinch_nut():
    p, d = PINCH
    c = p + d * 20
    r = 7 / math.sqrt(3)
    pts = [c + V(r * math.cos(i * math.pi / 3), 0, r * math.sin(i * math.pi / 3))
           for i in range(6)]
    nut = Part.Face(Part.makePolygon(pts + pts[:1])).extrude(d * 3.2)
    return nut.cut(Part.makeCylinder(2, 6, c - d, d))


def parts(table=True):
    return [('PostFoot', foot(table)), ('MicroscopeClamp', arm())]


def export():
    for name, shape in parts() + [('PostFootDesktop', foot(table=False))]:
        assert B.clean(shape), name
        doc = App.newDocument(name)
        doc.addObject('Part::Feature', name).Shape = shape
        doc.recompute()
        path = os.path.join(B.STAND_DIR, 'cad', name)
        doc.saveAs(path + '.FCStd')
        shape.exportStep(path + '.step')
        App.closeDocument(doc.Name)
        print_shape = shape.copy()
        if name.startswith('PostFoot'):
            # Broad outer wall on the bed so the return lip needs no support.
            print_shape.rotate(V(), V(0, 1, 0), 90)
        bb = print_shape.optimalBoundingBox()
        print_shape.translate(V(-bb.XMin, -bb.YMin, -bb.ZMin))
        mesh = MeshPart.meshFromShape(Shape=print_shape, LinearDeflection=0.025, AngularDeflection=0.12)
        assert mesh.isSolid(), name
        mesh.write(os.path.join(B.STAND_DIR, 'stl', name + '.stl'))
        print(name, bb, 'watertight', flush=True)


if __name__ == '__main__':
    export()
