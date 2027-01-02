"""Check the packed v4 assembly and all six restraint directions in FreeCAD Python."""
import os
import sys

sys.dont_write_bytecode = True
import build_transport as T
import FreeCAD as App
import Part
import itertools


def check():
    doc = App.openDocument(os.path.join(T.B.STAND_DIR, 'cad', 'Assembly_Transport.FCStd'))
    assert not doc.getObject('MicroscopeMount') and not doc.getObject('TableHardware')
    guard = doc.TransportGuard.Group
    mechanism = Part.getShape(doc.MicroManipulator).Solids
    # Identify the bare platform by its neutral envelope, independent of solid order.
    expected = (T.LO, T.LO, T.BOTTOM, T.HI, T.HI, T.FACE)
    platforms = []
    for part in mechanism:
        b = part.BoundBox
        actual = (b.XMin, b.YMin, b.ZMin, b.XMax, b.YMax, b.ZMax)
        if all(abs(a - v) < .05 for a, v in zip(actual, expected)):
            platforms.append(part)
    assert len(platforms) == 1, 'Expected one bare v4 platform at neutral'

    def clear(a, b, label):
        if a.BoundBox.intersect(b.BoundBox):
            assert a.common(b).Volume < .0001, label

    for a, b in itertools.combinations(guard, 2):
        clear(a.Shape, b.Shape, (a.Name, b.Name))
    fixed = [doc.Stand, doc.ControlBoard, doc.EncoderBoard, doc.Pico2_placeholder]
    fixed += doc.AccessoryInserts.Group + doc.MountingScrews.Group
    fixed_shapes = [(o.Name, Part.getShape(o)) for o in fixed]
    for obj in guard:
        for name, shape in fixed_shapes:
            clear(obj.Shape, shape, (obj.Name, name))
        for i, part in enumerate(mechanism):
            clear(obj.Shape, part, (obj.Name, 'manipulator solid', i))

    # Conservative swept volumes for the rim as the hatch drops vertically.
    # Only the platform reaches into its pocket. Check that separately below.
    for bounds in [(24.6,66.4,41,65,124,T.TOP), (56,66.4,24,41,124,T.TOP),
                   (55,56,40,41,124,T.TOP)]:
        sweep = T.B.box(*bounds)
        for i, part in enumerate(mechanism):
            if part is not platforms[0]:
                clear(sweep, part, ('hatch insertion', i))
    # Probe the designed free play on each side, without moving the linked model.
    for sign, axis in itertools.product((-1, 1), range(3)):
        stop = doc.TravelKey if axis == 2 and sign < 0 else doc.TravelHatch
        for offset in (-.02, .06):
            shift = App.Vector()
            shift[axis] = sign * (T.PLAY + offset)
            platform = platforms[0].copy()
            platform.translate(shift)
            hit = platform.common(stop.Shape).Volume > .0001
            assert hit == (offset > 0), (stop.Name, sign, axis, offset)
    print('Packed assembly clear. Six platform stops checked at %.2f mm nominal play.' % T.PLAY)


if __name__ == '__main__':
    check()
