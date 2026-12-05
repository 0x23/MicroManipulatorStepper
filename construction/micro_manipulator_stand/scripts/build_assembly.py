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


def export_boards(tmp):
    cli = sorted(glob.glob("C:/Program Files/KiCad/*/bin/kicad-cli.exe"))[-1]
    shutil.copytree(os.path.join(REPO, "electronics"), os.path.join(tmp, "electronics"))
    out = {}
    for name, pcb, origin in (
            ("ControlBoard", "control_board/ControlBoard_v1.kicad_pcb", "154.78x39.116mm"),
            ("EncoderBoard", "EncoderBoard.kicad_pcb", "134x110mm")):
        out[name] = os.path.join(tmp, name + ".step")
        subprocess.run([cli, "pcb", "export", "step", "-f", "--subst-models",
                        "--user-origin", origin, "-o", out[name],
                        os.path.join(tmp, "electronics", pcb)],
                       check=True, capture_output=True, creationflags=0x08000000)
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


def main():
    import build_stand as B

    tmp = tempfile.mkdtemp()
    steps = export_boards(tmp)

    manip = App.openDocument(os.path.join(STAND_DIR, "..", "micro_manipulator",
                                          "Assembly_MicroManipulator.FCStd"))
    target = manip.getObject("Assembly")

    doc = App.newDocument("Assembly_Stand")
    doc.CreatedBy = doc.LastModifiedBy = B.AUTHOR
    doc.saveAs(os.path.join(STAND_DIR, "cad", "Assembly_Stand.FCStd"))   # needed before linking

    link = doc.addObject("App::Link", "MicroManipulator")
    link.LinkedObject = target
    link.LinkTransform = False
    link.Placement = App.Placement(B.FRAME)

    add(doc, "Stand", B.build(), (0.27, 0.55, 0.82))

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
    look_from(view, 1, 0.85, 0.75)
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
