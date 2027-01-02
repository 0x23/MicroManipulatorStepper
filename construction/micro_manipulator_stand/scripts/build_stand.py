# --------------------------------------------------------------------------------------
# Project: OpenMicroManipulator - microscope stand
# Author:  Sven Julius Steinert
# License: MIT (see LICENSE file for full description)
# --------------------------------------------------------------------------------------
"""Microscope stand for the MicroManipulatorStepper (HW v4).

The end effector sits on top at the front, one of its faces with the two mounting holes
is level and faces up.

Run with FreeCAD's bundled Python (path of the Windows installation):
    "C:/Program Files/FreeCAD 1.1/bin/python.exe" build_stand.py
Writes Stand and StandDesktop in STL, FreeCAD and STEP formats.

Coordinates (print orientation, mm): Z up, base bottom at Z=0.
    X = x_cad,  Y = y_cad,  Z = z_cad + Z0

Positioning follows the 3-2-1 rule, so the pose is fully defined by flat contacts:
    3  level seats carry the weight, one under each motor bracket:
       S1 top of the tall pylon, S2 ledge under the +Y bracket, S3 ledge under the +X bracket
    2  upright faces A, B against the inner face of the +Y bracket
    1  upright face C against the inner face of the +X bracket
Four M3 x 20 countersunk screws (S1 from below, A, B, C horizontal) clamp the brackets
onto these contacts. The centre of mass lies inside the triangle S1-S2-S3, so gravity alone holds
the manipulator in place before any screw is tightened.

Boards: the control board rides upright on the flat rear face ("backpack"), component
side to the back, Pico USB socket to the left. The encoder board lies on the plate.
Motor cables: each one passes a wall into the hollow middle and leaves through the slot
below its header on the control board. Screw A is reached through the middle slot.

Shape: the supports are one body. A single closed outline (outer and inner loop) is
extruded from the plate and trimmed from above to the seat heights, and one fillet runs
around its whole root into the plate.
"""
import math
import os
import re
import sys

sys.dont_write_bytecode = True
if sys.platform == "win32":
    for p in ("bin", "lib", "Mod", "Mod/Part"):
        sys.path.append("C:/Program Files/FreeCAD 1.1/" + p)
import FreeCAD as App
import Part

V = App.Vector
AUTHOR = "Sven Julius Steinert"
STAND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- base plate ----------------------------------------------------------------------
BASE_T = 10.0                      # print with infill, it then acts as a sandwich plate
EDGE_CHAMFER = 0.8                 # bottom edge, hides elephant foot

# --- optical table and stationary accessories ----------------------------------------
TABLE_PITCH = 25.0
TABLE_LEFT, TABLE_BACK = -93.0, -50.0
TABLE_RIGHT = TABLE_LEFT + 7 * TABLE_PITCH
TABLE_FRONT = TABLE_BACK + 4 * TABLE_PITCH
TABLE_HOLES = [(x, y) for x in (TABLE_LEFT, TABLE_RIGHT) for y in (TABLE_BACK, TABLE_FRONT)]
M6_CLEAR = 6.8
EAR_MARGIN = 11.0
FRONT_ROW = [(17.0 + i * TABLE_PITCH, TABLE_FRONT + TABLE_PITCH) for i in range(3)]
RIGHT_ROW = [(TABLE_RIGHT, TABLE_BACK + i * TABLE_PITCH) for i in range(1, 4)]
ACCESSORY_HOLES = FRONT_ROW + RIGHT_ROW
INSERT_PILOT = 5.6                 # match to the selected M4 heat-set insert
INSERT_DEPTH = 7.0                 # 3 mm floor under the blind holes
INSERT_LENGTH = 6.0

# --- circuit boards ------------------------------------------------------------------
BOARD_BOSS_H = 6.0
BOARD_BOSS_D = 6.5
BOSS_CHAMFER = 1.8                 # 45 degree foot, so the bosses do not snap off
M25_PILOT = 2.1                    # M2.5 screw cuts its own thread
M25_DEPTH = 10.0
# hole positions in board coordinates: x right, y up, origin at the top left corner
# as seen in KiCad (the same coordinates as the exported STEP models)
CTRL_HOLES = [(u, -v) for v in (3.5, 81.5) for u in (3.5, 33.5, 59.5)]
# encoder board: origin at the bottom left corner
ENC_HOLES = [(x, y) for x in (4.0, 32.0) for y in (4.0, 32.0)]

# --- rubber feet ---------------------------------------------------------------------
FOOT_D = 12.5
FOOT_DEPTH = 1.2

# --- position of the manipulator -----------------------------------------------------
GAP = 8.0                          # base top to the lowest bracket corner
CAD_Z_MIN = -50.5
Z0 = BASE_T + GAP - CAD_Z_MIN      # Z = z_cad + Z0
INNER = 34.5                       # CAD coordinate of the inner face of all three brackets

# level seats (from the bracket undersides)
S1_Z = INNER + Z0                  # inner face of the level top bracket
S2_Z = -42.5 + Z0                  # underside of the +Y bracket
S3_Z = -11.5 + Z0                  # underside of the +X bracket
S2_FRONT = 40.0                    # leaves room for the root fillet below the +Y horn
S1_SCREW = (-46.5, -7.0)           # (X, Y)

EAR_A = (-7.0, -46.5 + Z0)         # (X, Z), screw along +Y
EAR_B = (46.0, -36.5 + Z0)         # (X, Z), screw along +Y
EAR_C = (-46.5, -7.0 + Z0)         # (Y, Z), screw along +X

# --- screws ----------------------------------------------------------------------------
M3_CLEAR = 3.6                     # some play, the seats define the position, not the screws
SEAT_T = 13.5                      # head face to bracket -> M3x20 reaches 6.5 of 7 mm
M3_LENGTH = 20.0
CSK_D = 6.6                        # 90 degree countersink, the head ends up flush
S1_BORE = 10.2                     # access from below for the tool: 10 mm plus print shrink
PAD = 6.0                          # material above a horizontal screw axis

# --- the backpack: flat rear face carrying the control board --------------------------
PANEL_Y = -56.0                    # rear face
PANEL_IN = -49.5                   # its inner face, just behind the +X bracket motor
PANEL_Z = 98.5                     # top of the rear panel
CTRL_X = -56.0                     # left edge of the board (USB end)
CTRL_Z = 94.0                      # top edge, leaves room for the cable slots below
POST_H = 6.0                       # board posts: teardrop shaped cones, hard to break off,
POST_R_FOOT = 5.75                 # their underside rises at 45 degrees: no supports
POST_R_TIP = BOARD_BOSS_D / 2

# --- the support body ----------------------------------------------------------------
# One closed frame: a single footprint with an outer and an inner outline, extruded
# upwards and then trimmed from above. Corners are (X, Y, radius).
PYLON_FOOT = -78.0                 # sloping end face of the pylon: X at the plate ...
PYLON_HEAD = -63.0                 # ... and at the S1 seat
R_PYLON = 5.0                      # radius along its two sloping edges
OUTER = [(-17.0, S2_FRONT, 7.0), (62.0, S2_FRONT, 7.0), (62.0, 22.0, 8.0),
         (41.2, -31.0, 6.0), (41.2, PANEL_Y, 6.0),
         (PYLON_FOOT, PANEL_Y, 0.0), (PYLON_FOOT, -0.8, 0.0),    # sharp, rounded later
         (-39.0, -0.8, 6.0)]
INNER_LOOP = [(-14.0, INNER - SEAT_T, 6.0), (58.0, INNER - SEAT_T, 5.2),
              (34.5, -31.0, 6.0), (24.0, -40.0, 6.0), (21.0, PANEL_IN, 5.5),
              (-56.0, PANEL_IN, 6.0), (-56.0, -21.5, 6.0),     # hollow behind the pylon
              (-28.0, -5.2, 5.5)]                              # arc ends just behind its face
R_ROOT = 5.0                       # fillet running around the whole body into the plate
RIM_Z = -3.5 + Z0 - 1.5            # left wall height at the pylon: just under the motor
REAR_SWEEP = (0.45, 57.0)          # point on the arc of the rear wall: (fraction, Z)
R_TOP = 1.2                        # soft top edges, where the CAD kernel manages it
SILL_Z = BASE_T + 7.0              # frame height below the +Y motor
# motors, as boxes with clearance: (x0, x1, y0, y1, lowest Z)
MOTOR_SPACE = [(-1.0, 42.6, -4.5, 34.5, SILL_Z),            # +Y bracket motor
               (-49.5, 1.0, -0.8, 45.0, -3.5 + Z0 - 1.5),   # level top bracket motor
               (-4.5, 35.5, -49.5, -0.8, 0.0 + Z0 - 1.0)]   # +X bracket motor
# the +X bracket carries its encoder board on the face that rests on S3: a cable pocket
# next to the board. It drops from the seat in a quarter round, starts out level and
# runs on as one gentle curve, the top edge of the right-hand wall, down to B
C_FRONT = -40.0                    # front face of upright C
CABLE_END = C_FRONT                # the pocket starts there, tangent to that face
CABLE_R = 8.0                      # radius of the quarter round, also the pocket depth
WALL_END = 27.0                    # the curve runs out level on top of upright B ...
R_RUNOUT = 45.0                    # ... with this radius
TOOL_HOLE = 9.0                    # through the right wall, to reach screw B
# front: the step from the S2 ledge down to the sill follows the slanted lower edge
# of the +Y bracket
SLANT_DEG = 33.11                  # measured on the straight part of that edge in the CAD
SLANT_POINT = (7.726, 25.32)       # (X, Z), upper end of the straight part
SLANT_GAP = 1.0                    # square to the edge, the same as below the sill

# --- motor cables ----------------------------------------------------------------------
# one slot per motor through the rear wall, below the control board and in line with its
# motor headers (X = 16, -8, -32). The middle one is also the way to screw A.
SLOT_W, SLOT_H = 14.0, 9.0         # passes a 6 pin JST PH plug
SLOT_Z = 22.0
SLOT_X = (15.0, -7.0, -31.0)
# the top bracket motor plugs in on the outside of the slanted left wall
LEFT_SLOT = (0.25, 28.0)           # (fraction along the wall from the pylon, Z)
# the +X bracket motor has its socket right at the rear wall: a notch, open to the top
NOTCH_X = (-4.0, 10.0)
NOTCH_Z = 78.5
NOTCH_R = 5.0
# the +Y bracket motor plugs in from below: a recess in the plate for plug and bend
PLUG_RECESS = (10.0, 32.0, -5.0, 11.0)     # (x0, x1, y0, y1)
PLUG_FLOOR = 5.0

# --- base, boards, feet --------------------------------------------------------------
# Keep the waist beside the pylon. The right ears share a continuous accessory strip.
LEFT_EDGE = TABLE_LEFT - EAR_MARGIN
RIGHT_EDGE = TABLE_RIGHT + EAR_MARGIN
FRONT_EDGE = FRONT_ROW[0][1] + EAR_MARGIN
OUTLINE = [(LEFT_EDGE, TABLE_FRONT + EAR_MARGIN), (-81.0, TABLE_FRONT + EAR_MARGIN),
           (-67.0, 47.5), (-13.0, 47.5), (8.0, FRONT_EDGE), (75.0, FRONT_EDGE),
           (RIGHT_EDGE, TABLE_FRONT + EAR_MARGIN), (RIGHT_EDGE, -64.0),
           (LEFT_EDGE, -64.0), (LEFT_EDGE, TABLE_BACK + EAR_MARGIN),
           (-85.0, -22.0), (-85.0, 22.0), (LEFT_EDGE, TABLE_FRONT - EAR_MARGIN)]
# The desktop base follows the pylon and encoder board on the left. Taper
# behind the side inserts, retaining the shared seating edge for the post foot.
DESKTOP_OUTLINE = [(PYLON_FOOT - 8, 47.5), *OUTLINE[3:7],
                   (RIGHT_EDGE, -35.0), (51.0, -64.0), (PYLON_FOOT - 8, -64.0)]
PLATE_R = 9.0
# placements map board coordinates (STEP model, PCB underside at z=0) into the stand
CTRL_PLACEMENT = App.Placement(App.Matrix(0, 1, 0, CTRL_X + 85.0,
                                          0, 0, -1, PANEL_Y - POST_H,
                                          -1, 0, 0, CTRL_Z,
                                          0, 0, 0, 1))
# encoder board flat on the plate, below the raised top-bracket motor
ENC_PLACEMENT = App.Placement(V(-46.0, 38.0, BASE_T + BOARD_BOSS_H),   # turned by 180 deg
                              App.Rotation(V(0, 0, 1), 180))
BOARDS = [(ENC_PLACEMENT, ENC_HOLES)]                       # boards on plate bosses
ALL_BOARDS = [(CTRL_PLACEMENT, CTRL_HOLES)] + BOARDS
FEET = [(-76.0, 38.5), (60.0, 38.5), (40.0, -55.0), (-75.0, -54.0)]

# --- how the manipulator sits on the stand (used by build_assembly.py) ------------
FRAME = App.Matrix(1, 0, 0, 0,
                   0, 1, 0, 0,
                   0, 0, 1, Z0,
                   0, 0, 0, 1)
_BACK = INNER - SEAT_T
M3_SCREWS = [(V(S1_SCREW[0], S1_SCREW[1], S1_Z - SEAT_T), V(0, 0, 1), M3_LENGTH),
             (V(EAR_A[0], _BACK, EAR_A[1]), V(0, 1, 0), M3_LENGTH),
             (V(EAR_B[0], _BACK, EAR_B[1]), V(0, 1, 0), M3_LENGTH),
             (V(_BACK, EAR_C[0], EAR_C[1]), V(1, 0, 0), M3_LENGTH)]

# planes whose edges stay sharp: (axis, value)
SEAT_PLANES = [(2, S1_Z), (2, S2_Z), (2, S3_Z), (1, INNER), (0, INNER),
               (1, _BACK), (0, _BACK)]     # screw faces: the countersinks need them flat

Z_ROOT = BASE_T - 0.01
Z_SKY = 150.0


def prism(points, z0, h):
    pts = [V(x, y, z0) for x, y in points]
    return Part.Face(Part.makePolygon(pts + pts[:1])).extrude(V(0, 0, h))


def cyl(x, y, z0, d, h):
    return Part.makeCylinder(d / 2.0, h, V(x, y, z0))


def base_plate(outline, corner_r, top_r):
    s = prism(outline, 0, BASE_T)
    vertical = [e for e in s.Edges
                if abs(e.Vertexes[0].Z - e.Vertexes[-1].Z) > BASE_T / 2]
    s = s.makeFillet(corner_r, vertical)
    bottom = [e for e in s.Edges if e.BoundBox.ZMax < 0.01]
    s = s.makeChamfer(EDGE_CHAMFER, bottom)
    s = s.makeFillet(top_r, [e for e in s.Edges if e.BoundBox.ZMin > BASE_T - 0.01])
    return s


def board_holes(boards):
    """Hole positions on the base plate for [(placement, holes), ...]."""
    out = []
    for placement, holes in boards:
        for hx, hy in holes:
            p = placement.multVec(V(hx, hy, 0))
            out.append((p.x, p.y))
    return out


def board_bosses(boards):
    out = []
    foot = BOARD_BOSS_D + 2 * BOSS_CHAMFER
    for x, y in board_holes(boards):
        boss = cyl(x, y, BASE_T - 3.0, BOARD_BOSS_D, BOARD_BOSS_H + 3.0)
        cone = Part.makeCone(foot / 2, BOARD_BOSS_D / 2, BOSS_CHAMFER, V(x, y, BASE_T))
        # the stem below reaches into the plate, also where its rim is rounded
        out.append(boss.fuse([cone, cyl(x, y, BASE_T - 3.0, foot, 3.0)]).removeSplitter())
    return out


def base_cuts(boards, feet):
    """Board pilots, feet and blind insert pockets shared by both variants."""
    cuts = [cyl(x, y, BASE_T + BOARD_BOSS_H - M25_DEPTH, M25_PILOT, M25_DEPTH + 1)
            for x, y in board_holes(boards)]
    cuts += [cyl(x, y, -1, FOOT_D, FOOT_DEPTH + 1) for x, y in feet]
    cuts += [cyl(x, y, BASE_T - INSERT_DEPTH, INSERT_PILOT, INSERT_DEPTH + 1)
             for x, y in ACCESSORY_HOLES]
    return cuts


def rounded_wire(corners, z):
    """Closed wire through the corners, each one replaced by a tangent arc."""
    n = len(corners)
    cut = []
    for i, (x, y, r) in enumerate(corners):
        p = V(x, y, z)
        if r == 0:
            cut.append((p, None, p))
            continue
        u = V(corners[i - 1][0], corners[i - 1][1], z) - p
        w = V(corners[(i + 1) % n][0], corners[(i + 1) % n][1], z) - p
        u.normalize()
        w.normalize()
        half = u.getAngle(w) / 2
        d = r / math.tan(half)
        bis = u + w
        bis.normalize()
        centre = p + bis * (r / math.sin(half))
        cut.append((p + u * d, centre - bis * r, p + w * d))
    edges = []
    for i, (start, mid, end) in enumerate(cut):
        if mid is not None:
            edges.append(Part.Arc(start, mid, end).toShape())
        following = cut[(i + 1) % n][0]
        if (following - end).Length > 1e-6:
            edges.append(Part.makeLine(end, following))
    return Part.Wire(edges)


def extrude_loop(corners):
    return Part.Face(rounded_wire(corners, Z_ROOT)).extrude(V(0, 0, Z_SKY - Z_ROOT))


def box(x0, x1, y0, y1, z0, z1=Z_SKY):
    return Part.makeBox(x1 - x0, y1 - y0, z1 - z0, V(x0, y0, z0))


def above(plan, a, b, heights):
    """Everything above an arched height profile, within the plan polygon.

    The arc runs from point a to point b; heights = (Z at a, (fraction, Z) on the way,
    Z at b). The profile stays level beyond both ends.
    """
    a, b = V(a[0], a[1], 0), V(b[0], b[1], 0)
    d = b - a
    n = V(-d.y, d.x, 0)
    n.normalize()
    shift = n * -200
    z0, (fm, zm), z1 = heights

    def at(f, z):
        return a + d * f + V(0, 0, z) + shift

    edges = [Part.makeLine(at(-3, z0), at(0, z0)),
             Part.Arc(at(0, z0), at(fm, zm), at(1, z1)).toShape()]
    loop = [at(1, z1), at(4, z1), at(4, Z_SKY + 5), at(-3, Z_SKY + 5), at(-3, z0)]
    edges += [Part.makeLine(p, q) for p, q in zip(loop, loop[1:])]
    sky = Part.Face(Part.Wire(edges)).extrude(n * 400)
    return sky.common(prism(plan, 0, Z_SKY + 10))


def right_contour():
    """Top edge of the right-hand wall, from the S3 seat down onto upright B."""
    floor, turn = S3_Z - CABLE_R, CABLE_END + CABLE_R
    low = EAR_B[1] + PAD
    c = math.sqrt(0.5) * CABLE_R
    run, fall = WALL_END - turn, floor - low
    sweep = 2.0 * math.atan(fall / run)         # level at both ends, never rising
    big = run / math.sin(sweep) - R_RUNOUT

    def at(y, z):
        return V(_BACK, y, z)                   # right through, so nothing stands up behind

    def first(a):
        return at(turn + big * math.sin(a), floor - big * (1.0 - math.cos(a)))

    def last(a):
        return at(WALL_END - R_RUNOUT * math.sin(a), low + R_RUNOUT * (1.0 - math.cos(a)))

    edges = [Part.Arc(at(CABLE_END, S3_Z), at(turn - c, S3_Z - c), at(turn, floor)).toShape(),
             Part.Arc(at(turn, floor), first(sweep / 2), first(sweep)).toShape(),
             Part.Arc(first(sweep), last(sweep / 2), at(WALL_END, low)).toShape()]
    loop = [at(WALL_END, low), at(60.0, low), at(60.0, Z_SKY), at(CABLE_END, Z_SKY),
            at(CABLE_END, S3_Z)]
    edges += [Part.makeLine(p, q) for p, q in zip(loop, loop[1:])]
    return Part.Face(Part.Wire(edges)).extrude(V(70.0 - _BACK, 0, 0))


def front_step():
    """Sill under the +Y motor, slant parallel to the bracket, S2 ledge."""
    rise = math.tan(math.radians(SLANT_DEG))
    x, z = SLANT_POINT
    z -= SLANT_GAP / math.cos(math.radians(SLANT_DEG))
    foot, top = (x + (level - z) / rise for level in (SILL_Z, S2_Z))
    pts = [V(x, INNER, z) for x, z in ((-40.0, SILL_Z), (foot, SILL_Z), (top, S2_Z),
                                       (70.0, S2_Z), (70.0, Z_SKY), (-40.0, Z_SKY))]
    return Part.Face(Part.makePolygon(pts + pts[:1])).extrude(V(0, 60.0 - INNER, 0))


def slot(centre, along, through, length):
    """Slot with round ends: centre of its entry, long axis, direction through the wall."""
    r = SLOT_H / 2
    d = along * (SLOT_W / 2 - r)
    up = V(0, 0, r)
    edges = [Part.makeLine(centre - d + up, centre + d + up),
             Part.Arc(centre + d + up, centre + d + along * r, centre + d - up).toShape(),
             Part.makeLine(centre + d - up, centre - d - up),
             Part.Arc(centre - d - up, centre - d - along * r, centre - d + up).toShape()]
    return Part.Face(Part.Wire(edges)).extrude(through * length)


def cable_openings():
    cut = [slot(V(x, PANEL_Y - 2.0, SLOT_Z), V(1, 0, 0), V(0, 1, 0), 12.0) for x in SLOT_X]
    a = V(OUTER[-1][0], OUTER[-1][1], 0)                # the slanted left wall
    b = V(OUTER[0][0], OUTER[0][1], 0)
    along = b - a
    along.normalize()
    inward = V(along.y, -along.x, 0)
    centre = a + (b - a) * LEFT_SLOT[0] + V(0, 0, LEFT_SLOT[1])
    cut.append(slot(centre - inward * 5.0, along, inward, 24.0))
    x0, x1 = NOTCH_X
    r, z, y = NOTCH_R, NOTCH_Z, PANEL_Y - 2.0
    c = r * (1.0 - math.sqrt(0.5))
    edges = [Part.makeLine(V(x0, y, Z_SKY), V(x0, y, z + r)),
             Part.Arc(V(x0, y, z + r), V(x0 + c, y, z + c), V(x0 + r, y, z)).toShape(),
             Part.makeLine(V(x0 + r, y, z), V(x1 - r, y, z)),
             Part.Arc(V(x1 - r, y, z), V(x1 - c, y, z + c), V(x1, y, z + r)).toShape(),
             Part.makeLine(V(x1, y, z + r), V(x1, y, Z_SKY)),
             Part.makeLine(V(x1, y, Z_SKY), V(x0, y, Z_SKY))]
    cut.append(Part.Face(Part.Wire(edges)).extrude(V(0, PANEL_IN + 1.0 - y, 0)))
    return cut


def plug_recess():
    x0, x1, y0, y1 = PLUG_RECESS
    s = box(x0, x1, y0, y1, PLUG_FLOOR, BASE_T + 1.0)
    return s.makeFillet(6.0, [e for e in s.Edges if e.BoundBox.ZLength > 1])


def _panel_mid(run):
    """Height halfway along an arc that falls from S1 and ends level on the rear panel."""
    r = (run * run + (S1_Z - PANEL_Z) ** 2) / (2.0 * (S1_Z - PANEL_Z))
    return PANEL_Z + r - math.sqrt(r * r - (run / 2) ** 2)


def trims():
    t = []
    # front: S2 ledge, and below the lower ear of the +Y bracket at A
    t.append(front_step())
    t.append(right_contour())                  # right-hand wall, cable pocket and B
    # S3, and the right end of the rear panel: one upright face, flush with C
    t.append(box(INNER, 70.0, -70.0, -31.0, S3_Z))
    t.append(box(_BACK, INNER, C_FRONT, -31.0, S3_Z))
    t.append(box(_BACK, INNER, PANEL_IN, C_FRONT, EAR_C[1] + 5.5))             # C
    t.append(box(-1.0, 24.5, 20.0, INNER, SILL_Z))
    # backpack panel: sweeps down from the pylon, then level behind the whole board
    t.append(above([(-39.0, -70.0), (70.0, -70.0), (70.0, PANEL_IN), (-39.0, PANEL_IN)],
                   (-39.0, -60.0), (-9.0, -60.0),      # quarter circle, ends level
                   (S1_Z, (0.5, _panel_mid(30.0)), PANEL_Z)))
    # in front of it: one sweep from the pylon top down to C
    t.append(above([(-39.0, PANEL_IN), (_BACK, PANEL_IN), (_BACK, -0.8), (-39.0, -0.8)],
                   (-39.0, -20.0), (_BACK, -20.0),
                   (S1_Z, REAR_SWEEP, 54.0)))
    # left wall from the pylon to A
    t.append(above([(-46.0, -0.8), (-1.0, -0.8), (-1.0, 34.5), (-46.0, 34.5)],
                   (-30.0, -0.8), (-30.0, 29.0),      # level along X: straight joint with the pole
                   (RIM_Z, (0.55, 38.0), EAR_A[1] + PAD)))
    # pylon: level top at S1 and one sloping end face; its rear face is the rear wall
    t.append(box(-90.0, -39.0, -60.0, 10.0, S1_Z))
    slope = (PYLON_HEAD - PYLON_FOOT) / (S1_Z - Z_ROOT)
    low = (PYLON_FOOT - 2.0 * slope, Z_ROOT - 2.0)
    pts = [low, (PYLON_HEAD + 8.0 * slope, S1_Z + 8.0), (-100.0, S1_Z + 8.0), (-100.0, low[1])]
    face = [V(x, -60.0, z) for x, z in pts]
    t.append(Part.Face(Part.makePolygon(face + face[:1])).extrude(V(0, 70.0, 0)))
    for x0, x1, y0, y1, z in MOTOR_SPACE:
        t.append(box(x0, x1, y0, y1, z))
    return t + cable_openings()


def support_body():
    body = extrude_loop(OUTER).cut(extrude_loop(INNER_LOOP))
    # no removeSplitter here or below: merging faces yields self intersecting geometry
    body = body.cut(trims())
    assert len(body.Solids) == 1, "support body is in %d pieces" % len(body.Solids)
    return round_pylon(body.Solids[0])


def round_pylon(body):
    def sloping(e):
        bb = e.BoundBox
        return (bb.ZLength > 0.8 * (S1_Z - BASE_T) and bb.XMax < PYLON_HEAD + 0.1
                and abs(bb.XLength - (PYLON_HEAD - PYLON_FOOT)) < 0.5)

    edges = [e for e in body.Edges if sloping(e)]
    assert len(edges) == 2, "expected the two sloping pylon edges, found %d" % len(edges)
    new = body.makeFillet(R_PYLON, edges)
    assert clean(new), "pylon fillet gives faulty geometry"
    return new


def clean(shape):
    try:
        shape.check(True)
        return shape.isValid() and len(shape.Solids) == 1
    except Exception:
        return False


def root_edges(solid):
    """Edges where the body meets the top of the base plate."""
    out = []
    for e in solid.Edges:
        bb = e.BoundBox
        if abs(bb.ZMin - BASE_T) > 0.02 or abs(bb.ZMax - BASE_T) > 0.02:
            continue
        faces = solid.ancestorsOfType(e, Part.Face)
        p = e.valueAt((e.FirstParameter + e.LastParameter) / 2)
        n = [f.normalAt(*f.Surface.parameter(p)) for f in faces]
        if len(n) == 2 and n[0].getAngle(n[1]) > 0.1:       # not the rim of the plate
            out.append(e)
    return out


def fillet_root(solid):
    edges = root_edges(solid)
    for r in (R_ROOT, 4.0, 3.0, 2.0):
        try:
            new = solid.makeFillet(r, edges)
            if clean(new):
                print("root fillet: all %d edges, radius %.1f" % (len(edges), r))
                return new
        except Exception:
            pass
    raise RuntimeError("could not fillet the whole root in one piece")


def watertight(shape):
    import MeshPart
    return MeshPart.meshFromShape(Shape=shape, LinearDeflection=0.03,
                                  AngularDeflection=0.15).isSolid()


def soften_top(solid):
    """Round the upper edges of the body one by one, leaving the seats sharp."""
    def on_seat(e):
        pts = [e.valueAt(e.FirstParameter + (e.LastParameter - e.FirstParameter) * f)
               for f in (0.0, 0.5, 1.0)]
        if all(p.y < PANEL_IN + 0.05 for p in pts):     # behind the brackets: no seats
            return False
        return any(all(abs(p[a] - v) < 0.05 for p in pts) for a, v in SEAT_PLANES)

    done = set()
    while True:
        todo = []
        for e in solid.Edges:
            bb = e.BoundBox
            if (e.Length < 4 or bb.ZMin < BASE_T + R_ROOT + 1 or str(bb) in done
                    or on_seat(e)):
                continue
            f = solid.ancestorsOfType(e, Part.Face)
            p = e.valueAt((e.FirstParameter + e.LastParameter) / 2)
            n = [x.normalAt(*x.Surface.parameter(p)) for x in f]
            if len(n) == 2 and n[0].getAngle(n[1]) > 0.35:
                todo.append(e)
        if not todo:
            return solid
        e = max(todo, key=lambda x: x.Length)
        done.add(str(e.BoundBox))
        try:
            new = solid.makeFillet(R_TOP, [e])
            if (clean(new) and abs(new.Volume - solid.Volume) < 0.005 * solid.Volume
                    and watertight(new)):      # reject fillets that would print with holes
                solid = new
        except Exception:
            pass


def teardrop(x, y, z, r, drop):
    """Circle in the XZ plane drawn down into a point `drop` below its centre."""
    s = r / drop                                    # tangent points of the two flanks
    c = math.sqrt(1.0 - s * s)
    right = V(x + r * c, y, z - r * s)
    left = V(x - r * c, y, z - r * s)
    point = V(x, y, z - drop)
    return Part.Wire([Part.Arc(right, V(x, y, z + r), left).toShape(),
                      Part.makeLine(left, point), Part.makeLine(point, right)])


def board_posts():
    """Posts for the upright control board, growing out of the rear face."""
    posts = []
    tip_drop = POST_R_TIP * math.sqrt(2.0)
    for hx, hy in CTRL_HOLES:
        p = CTRL_PLACEMENT.multVec(V(hx, hy, 0))
        sunk = 0.6                                  # start inside the panel, for a clean union
        k = (POST_H + sunk) / POST_H
        foot = teardrop(p.x, PANEL_Y + sunk, p.z,
                        POST_R_TIP + (POST_R_FOOT - POST_R_TIP) * k, tip_drop + POST_H * k)
        tip = teardrop(p.x, PANEL_Y - POST_H, p.z, POST_R_TIP, tip_drop)
        posts.append(Part.makeLoft([foot, tip], True, True))
    return posts


def post_pilots():
    return [Part.makeCylinder(M25_PILOT / 2, M25_DEPTH + 1.0,
                              CTRL_PLACEMENT.multVec(V(hx, hy, 0)) + V(0, -1.0, 0), V(0, 1, 0))
            for hx, hy in CTRL_HOLES]


def build(table=True):
    outline = OUTLINE if table else DESKTOP_OUTLINE
    solid = base_plate(outline, corner_r=PLATE_R, top_r=2.0).fuse(support_body())
    solid = soften_top(fillet_root(solid))
    footprint = prism(outline, 0, 40.0)
    footprint = footprint.makeFillet(PLATE_R, [e for e in footprint.Edges
                                               if e.BoundBox.ZLength > 1])
    solid = solid.fuse([boss.common(footprint) for boss in board_bosses(BOARDS)])
    solid = solid.fuse(board_posts())

    cuts = []
    x, y = S1_SCREW
    cuts.append(cyl(x, y, -1, S1_BORE, S1_Z - SEAT_T + 1))
    cuts.append(cyl(x, y, S1_Z - SEAT_T - 0.5, M3_CLEAR, SEAT_T + 2))
    # screwdriver passages: B through the right wall, C through the end of the pylon
    # (A goes through the middle cable slot)
    cuts.append(plug_recess())
    cuts.append(Part.makeCylinder(TOOL_HOLE / 2, 40.0, V(EAR_B[0], -34.0, EAR_B[1]), V(0, 1, 0)))
    cuts.append(Part.makeCylinder(TOOL_HOLE / 2, 40.0, V(-80.0, EAR_C[0], EAR_C[1]), V(1, 0, 0)))
    for seat, direction, _ in M3_SCREWS[1:]:
        cuts.append(Part.makeCylinder(M3_CLEAR / 2, SEAT_T + 2, seat - direction, direction))
    for seat, direction, _ in M3_SCREWS:
        cuts.append(Part.makeCone(CSK_D / 2, M3_CLEAR / 2, (CSK_D - M3_CLEAR) / 2,
                                  seat, direction))
    cuts += base_cuts(BOARDS, FEET) + post_pilots()
    solid = solid.cut(cuts)
    if table:
        solid = solid.cut([cyl(x, y, -1, M6_CLEAR, BASE_T + 2) for x, y in TABLE_HOLES])
    return solid


def check_mounts(solid, table=True):
    """Check the material around each bore, its floor and vertical tool access."""
    assert 0 < INSERT_LENGTH < INSERT_DEPTH < BASE_T, "check insert depth and base thickness"
    mounts = [(ACCESSORY_HOLES, 10.0, INSERT_PILOT, INSERT_DEPTH)]
    if table:
        mounts.append((TABLE_HOLES, 14.0, M6_CLEAR, BASE_T))
    else:
        for x, y in TABLE_HOLES:
            # Only the front-right position is shared with the post foot.
            probe = cyl(x, y, 0, M6_CLEAR, BASE_T)
            expected = probe.Volume if (x, y) == (TABLE_RIGHT, TABLE_FRONT) else 0
            assert abs(solid.common(probe).Volume - expected) < .01, ("desktop outline", x, y)
    for holes, pad, bore, depth in mounts:
        expected = math.pi / 4 * (pad**2 * BASE_T - bore**2 * depth)
        for x, y in holes:
            stock = solid.common(cyl(x, y, 0, pad, BASE_T))
            assert abs(stock.Volume - expected) < 0.01, "incomplete mounting pad at %s" % ((x, y),)
            tool = cyl(x, y, BASE_T, pad, Z_SKY)
            assert solid.common(tool).Volume < 0.01, "tool blocked at %s" % ((x, y),)


def export(solid, table=True):
    name = "Stand" if table else "StandDesktop"
    assert solid.isValid() and len(solid.Solids) == 1, "stand is not a single valid solid"
    check_mounts(solid, table)
    cad, stl = (os.path.join(STAND_DIR, d) for d in ("cad", "stl"))
    doc = App.newDocument(name)
    doc.CreatedBy = doc.LastModifiedBy = AUTHOR
    obj = doc.addObject("Part::Feature", "Stand")
    obj.Shape = solid
    doc.recompute()
    doc.saveAs(os.path.join(cad, name + ".FCStd"))
    App.closeDocument(doc.Name)
    step = os.path.join(cad, name + ".step")
    solid.exportStep(step)
    with open(step, "rb") as f:
        data = f.read()
    data = re.sub(rb"(FILE_NAME\('[^']*','[^']*',\()'FreeCAD'(\),\(\s*)'FreeCAD'",
                  rb"\1'" + AUTHOR.encode() + rb"'\2''", data, count=1)
    with open(step, "wb") as f:
        f.write(data)
    import MeshPart
    mesh = MeshPart.meshFromShape(Shape=solid, LinearDeflection=0.03, AngularDeflection=0.15)
    assert mesh.isSolid(), name
    mesh.write(os.path.join(stl, name + ".stl"))
    b = solid.BoundBox
    print("size %.1f x %.1f x %.1f mm, volume %.0f cm3, mesh watertight: %s"
          % (b.XLength, b.YLength, b.ZLength, solid.Volume / 1000, mesh.isSolid()))


if __name__ == "__main__":
    export(build(table=False), table=False)
    export(build())
