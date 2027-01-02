# --------------------------------------------------------------------------------------
# Project: OpenMicroManipulator - microscope stand
# Author:  Sven Julius Steinert
# License: MIT (see LICENSE file for full description)
# --------------------------------------------------------------------------------------
"""Full assembly: stand + manipulator + circuit boards + mounting screws.

Run with the FreeCAD GUI (needed for colours) after build_stand.py. Needs KiCad, whose
kicad-cli exports the board models from ../../../electronics. In a bash shell:
    STAND_BATCH=1 "C:/Program Files/FreeCAD 1.1/bin/freecad.exe" build_assembly.py
STAND_BATCH=1 closes FreeCAD afterwards. Writes ../cad/Assembly_Stand.FCStd.
Set STAND_UPDATE_BASE=1 to replace the stand, table hardware and microscope mount
in an existing assembly, reusing its boards and the freshly exported Stand.FCStd.
STAND_DESKTOP=1 builds Assembly_Desktop.FCStd with the matching desktop foot.
STAND_TRANSPORT=1 builds Assembly_Transport.FCStd from the saved working assembly.
The manipulator is a link to
../../micro_manipulator/Assembly_MicroManipulator.FCStd, which is not modified.
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import traceback

import FreeCAD as App
import FreeCADGui as Gui
import ImportGui
import Part

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
STAND_DIR = os.path.dirname(SCRIPTS)
REPO = os.path.dirname(os.path.dirname(STAND_DIR))
LOG = os.path.join(tempfile.gettempdir(), "build_assembly.log")
sys.dont_write_bytecode = True
sys.path.insert(0, SCRIPTS)
V = App.Vector
NAVY = (27 / 255, 55 / 255, 97 / 255)  # sRGB #1b3761


def export_boards(tmp):
    cli = shutil.which("kicad-cli") or sorted(glob.glob("C:/Program Files/KiCad/*/bin/kicad-cli.exe"))[-1]
    shutil.copytree(os.path.join(REPO, "electronics"), os.path.join(tmp, "electronics"))
    out = {}
    for name, pcb, origin in (
            ("ControlBoard", "control_board/ControlBoard_v1.kicad_pcb", "154.78x39.116mm"),
            ("EncoderBoard", "EncoderBoard.kicad_pcb", "134x110mm")):
        out[name] = os.path.join(tmp, name + ".step")
        subprocess.run([cli, "pcb", "export", "step", "-f", "--subst-models",
                        "--user-origin", origin, "-o", out[name],
                        os.path.join(tmp, "electronics", pcb)],
                       check=True, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return out


def add(doc, name, shape, color, group=None):
    o = doc.addObject("Part::Feature", name)
    o.Shape = shape
    o.ViewObject.ShapeColor = color
    if group:
        group.addObject(o)
    return o


def board(doc, name, step, placement):
    before = {o.Name for o in doc.Objects}
    ImportGui.insert(step, doc.Name)
    new = [o for o in doc.Objects if o.Name not in before]
    roots = [o for o in new if not any(p in new for p in o.InList)]
    group = doc.addObject("App::Part", name)
    for o in roots:
        group.addObject(o)
    group.Placement = placement
    return group


def screw(seat, direction, d, length, head_d, head_h):
    """Screw with its head seat at `seat`, the shaft pointing along `direction`."""
    head = Part.makeCylinder(head_d / 2, head_h, seat, -direction)
    shaft = Part.makeCylinder(d / 2, length, seat, direction)
    socket = Part.makeCylinder(d * 0.42, head_h * 0.7, seat - direction * head_h, direction)
    return head.fuse(shaft).cut(socket)


def countersunk(face, direction, d, length, head_d):
    """Countersunk screw lying flush with `face`; `length` includes the head."""
    face = face + direction * 0.3          # a 6 mm head sits just below the face
    head_h = (head_d - d) / 2
    head = Part.makeCone(head_d / 2, d / 2, head_h, face, direction)
    shaft = Part.makeCylinder(d / 2, length - head_h, face + direction * head_h, direction)
    socket = Part.makeCylinder(1.0, 1.4, face, direction)
    return head.fuse(shaft).cut(socket)


def look_from(view, x, y, z):
    """Point the camera at the model from direction (x, y, z), keeping Z up."""
    back = V(x, y, z)
    back.normalize()
    right = V(0, 0, 1).cross(back)
    right.normalize()
    view.setCameraOrientation(App.Rotation(right, back.cross(right), back, "ZXY"))
    view.fitAll()


def base_hardware(doc, B):
    """Removable M6 table hardware and simplified, flush M4 inserts."""
    for name in ("TableHardware", "AccessoryInserts"):
        group = doc.getObject(name)
        if group:
            for item in group.Group:
                doc.removeObject(item.Name)
        else:
            doc.addObject("App::DocumentObjectGroup", name)

    steel = (0.72, 0.74, 0.77)
    for i, (x, y) in enumerate(B.TABLE_HOLES, 1):
        washer = B.cyl(x, y, B.BASE_T, 12, 1.6).cut(B.cyl(x, y, B.BASE_T, 6.4, 1.6))
        add(doc, "WasherM6_%d" % i, washer, steel, doc.TableHardware)
        bolt = screw(V(x, y, B.BASE_T + 1.6), V(0, 0, -1), 6, 20, 10, 6)
        add(doc, "M6x20_%d" % i, bolt, steel, doc.TableHardware)

    for i, (x, y) in enumerate(B.ACCESSORY_HOLES, 1):
        z = B.BASE_T - B.INSERT_LENGTH
        insert = B.cyl(x, y, z, B.INSERT_PILOT, B.INSERT_LENGTH).cut(
            B.cyl(x, y, z, 4, B.INSERT_LENGTH))
        add(doc, "InsertM4_%d" % i, insert, (0.95, 0.75, 0.10), doc.AccessoryInserts)


def microscope_hardware(doc, B):
    """Replace the removable post, height-adjustable clamp and fit reference."""
    import build_microscope as M

    group = doc.getObject("MicroscopeMount")
    if group:
        for item in group.Group:
            doc.removeObject(item.Name)
    else:
        group = doc.addObject("App::DocumentObjectGroup", "MicroscopeMount")

    steel = (0.68, 0.70, 0.74)
    for name, shape in M.parts():
        add(doc, name, shape, NAVY, group)
    add(doc, "Extrusion2020", M.extrusion(), (0.79, 0.81, 0.84), group)
    for i, (p, d) in enumerate(M.BASE_SCREWS + M.FOOT_SCREWS + M.ARM_SCREWS, 1):
        add(doc, "PostM4x12_%d" % i, screw(p, d, 4, 12, 7, 4), steel, group)
        if i > len(M.BASE_SCREWS):
            add(doc, "SlotNutM4_%d" % i, M.t_nut(p, d), steel, group)
    p, d = M.PINCH
    add(doc, "PinchM4x25", screw(p, d, 4, 25, 7, 4), steel, group)
    add(doc, "PinchNutM4", M.pinch_nut(), steel, group)

    # Only the barrel diameter is specified. The lens position is illustrative.
    body = B.cyl(M.CX, M.CY, M.ARM_Z - 30, M.BODY_D, 85)
    lens = B.cyl(M.CX, M.CY, M.ARM_Z - 40, 23, 10)
    add(doc, "Microscope_placeholder", body.fuse(lens), (0.18, 0.20, 0.23), group)
    mount = [o for o in group.Group if o.Name != "Microscope_placeholder"]
    Part.export(mount, os.path.join(STAND_DIR, "cad", "MicroscopeMount.step"))


def copy_assembly(path, name, remove):
    """Derive a configuration without changing the saved working assembly."""
    dest = os.path.join(STAND_DIR, "cad", name + ".FCStd")
    shutil.copyfile(path, dest)
    doc = App.openDocument(dest)
    doc.Label = name
    for group_name in remove:
        group = doc.getObject(group_name)
        for item in group.Group:
            doc.removeObject(item.Name)
        doc.removeObject(group_name)
    return doc


def desktop_assembly(path, B):
    doc = copy_assembly(path, "Assembly_Desktop", ["TableHardware"])
    for part in ("Stand", "PostFoot"):
        source = App.openDocument(os.path.join(STAND_DIR, "cad", part + "Desktop.FCStd"))
        target = doc.getObject(part)
        target.Shape = source.Objects[0].Shape.copy()
        target.ViewObject.ShapeColor = NAVY
        App.closeDocument(source.Name)
    doc.recompute()
    B.check_mounts(doc.Stand.Shape, table=False)
    assert doc.Stand.Shape.common(doc.PostFoot.Shape).Volume < .001
    mount = [o for o in doc.MicroscopeMount.Group if o.Name != "Microscope_placeholder"]
    Part.export(mount, os.path.join(STAND_DIR, "cad", "MicroscopeMountDesktop.step"))
    doc.save()
    return "ok, desktop assembly"


def transport_assembly(path):
    import build_transport as T

    doc = copy_assembly(path, "Assembly_Transport", ["MicroscopeMount", "TableHardware"])
    doc.Stand.ViewObject.ShapeColor = NAVY
    guard = doc.addObject("App::DocumentObjectGroup", "TransportGuard")
    steel = (0.54, 0.58, 0.62)
    for name, shape in T.parts():
        color = NAVY if name == "TravelHood" else (0.99, 0.42, 0.07)
        obj = add(doc, name, shape, color, guard)
        if name == "TravelHood":
            obj.ViewObject.Transparency = 65
    for i, (p, d) in enumerate(T.BASE_FIX, 1):
        add(doc, "GuardM4x12_%d" % i, screw(p, d, 4, 12, 7, 4), steel, guard)
    for i, (p, d) in enumerate(T.HATCH_FIX + T.KEY_FIX, 1):
        add(doc, "GuardM3x8_%d" % i, screw(p, d, 3, 8, 5.5, 3), steel, guard)
        seat = p + d * 4
        insert = Part.makeCylinder(T.INSERT_D / 2, T.INSERT_H, seat, d)
        insert = insert.cut(Part.makeCylinder(1.5, T.INSERT_H, seat, d))
        add(doc, "GuardInsert_%d" % i, insert, (0.95, 0.75, 0.10), guard)
    doc.recompute()
    Part.export(guard.Group, os.path.join(STAND_DIR, "cad", "TransportGuard.step"))
    look_from(Gui.getDocument(doc.Name).activeView(), 0.85, 1, 0.85)
    doc.save()
    return "ok, transport assembly"


def main():
    import build_stand as B

    path = os.path.join(STAND_DIR, "cad", "Assembly_Stand.FCStd")
    if os.environ.get("STAND_TRANSPORT") == "1":
        return transport_assembly(path)
    if os.environ.get("STAND_DESKTOP") == "1":
        return desktop_assembly(path, B)
    if os.environ.get("STAND_UPDATE_BASE") == "1":
        stand = App.openDocument(os.path.join(STAND_DIR, "cad", "Stand.FCStd"))
        doc = App.openDocument(path)
        doc.Stand.Shape = stand.Stand.Shape.copy()
        doc.Stand.ViewObject.ShapeColor = NAVY
        B.check_mounts(doc.Stand.Shape)
        App.closeDocument(stand.Name)
        base_hardware(doc, B)
        microscope_hardware(doc, B)
        doc.recompute()
        look_from(Gui.getDocument(doc.Name).activeView(), -0.78, 1, 0.6)
        doc.save()
        return "ok, updated base, mounting hardware and microscope mount"

    tmp = tempfile.mkdtemp()
    steps = export_boards(tmp)

    manip = App.openDocument(os.path.join(STAND_DIR, "..", "micro_manipulator",
                                          "Assembly_MicroManipulator.FCStd"))
    target = manip.getObject("Assembly")

    doc = App.newDocument("Assembly_Stand")
    doc.CreatedBy = doc.LastModifiedBy = B.AUTHOR
    doc.saveAs(path)   # needed before linking

    link = doc.addObject("App::Link", "MicroManipulator")
    link.LinkedObject = target
    link.LinkTransform = False
    link.Placement = App.Placement(B.FRAME)

    add(doc, "Stand", B.build(), NAVY)
    base_hardware(doc, B)
    microscope_hardware(doc, B)

    ctrl, enc = B.CTRL_PLACEMENT, B.ENC_PLACEMENT
    board(doc, "ControlBoard", steps["ControlBoard"], ctrl)
    board(doc, "EncoderBoard", steps["EncoderBoard"], enc)

    # the KiCad library has no 3D model of the Pico, so draw a simple stand-in
    pico = doc.addObject("App::Part", "Pico2_placeholder")
    u, v, z = 17.7, 58.5, 1.6 + 0.2
    add(doc, "PicoPCB", Part.makeBox(21, 51, 1.0, V(u - 10.5, -v - 25.5, z)),
        (0.10, 0.40, 0.20), pico)
    add(doc, "PicoUSB", Part.makeBox(7.5, 5.6, 2.6, V(u - 3.75, -v - 26.8, z + 1.0)),
        (0.80, 0.80, 0.82), pico)
    pico.Placement = ctrl

    screws = doc.addObject("App::DocumentObjectGroup", "MountingScrews")
    brass = (0.95, 0.75, 0.10)
    for i, (seat, direction, length) in enumerate(B.M3_SCREWS):
        shape = countersunk(seat, direction, 3.0, length, 6.0)
        add(doc, "M3x%d_%d" % (length, i + 1), shape, brass, screws)
    holes = [(p, h) for p, hs in B.ALL_BOARDS for h in hs]
    for n, (placement, (hx, hy)) in enumerate(holes):
        add(doc, "M2_5x8_%d" % (n + 1),
            screw(placement.multVec(V(hx, hy, 1.6)), placement.Rotation.multVec(V(0, 0, -1)),
                  2.5, 8.0, 4.5, 1.7), brass, screws)

    doc.recompute()
    Gui.setActiveDocument(doc.Name)
    view = Gui.getDocument(doc.Name).activeView()
    view.setCameraType("Orthographic")
    look_from(view, -0.78, 1, 0.6)
    Gui.updateGui()
    doc.save()
    shutil.rmtree(tmp, ignore_errors=True)
    return "ok, board bounds: " + " | ".join(
        "%s %s" % (g, Part.getShape(doc.getObject(g)).BoundBox) for g in ("ControlBoard", "EncoderBoard"))


try:
    result = main()
except Exception:
    result = traceback.format_exc()
with open(LOG, "w") as f:
    f.write(result)
# in batch mode close without saving anything else, then leave the GUI
if os.environ.get("STAND_BATCH") == "1":
    for name in ["Assembly_Stand"] + list(App.listDocuments()):
        if name in App.listDocuments():
            App.closeDocument(name)
    os._exit(0)
