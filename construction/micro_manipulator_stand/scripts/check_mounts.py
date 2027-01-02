"""Check both saved working assemblies with FreeCAD Python."""
import os
import sys

sys.dont_write_bytecode = True
import build_stand as B
import build_microscope as M
import FreeCAD as App
import Part


def check(name, table):
    doc = App.openDocument(os.path.join(B.STAND_DIR, 'cad', name + '.FCStd'))
    stand, foot = doc.Stand.Shape, doc.PostFoot.Shape
    B.check_mounts(stand, table)
    assert len(doc.AccessoryInserts.Group) == len(B.ACCESSORY_HOLES)
    hardware = doc.getObject('TableHardware')
    if table:
        assert len(hardware.Group) == 2 * len(B.TABLE_HOLES)
        for obj in hardware.Group:
            assert foot.common(obj.Shape).Volume < .001, obj.Name
    else:
        assert hardware is None

    # Check the matching foot, including the solid wing on the desktop version.
    access = B.cyl(B.TABLE_RIGHT, B.TABLE_FRONT, B.BASE_T, 16, M.FOOT_T)
    expected = 0 if table else access.Volume
    assert abs(foot.common(access).Volume - expected) < .001, 'table bolt access'
    assert foot.common(stand).Volume < .001, 'foot intersects stand'
    assert foot.common(doc.Extrusion2020.Shape).Volume < .001, 'foot intersects post'
    for seat, _ in M.BASE_SCREWS:
        assert (seat.x, seat.y) in B.ACCESSORY_HOLES, seat
    for screws, length in [(M.BASE_SCREWS, M.FOOT_T), (M.FOOT_SCREWS, M.WALL)]:
        for seat, direction in screws:
            probe = Part.makeCylinder(M.M4 / 2, length, seat, direction)
            assert foot.common(probe).Volume < .001, ('blocked M4 clearance', seat)
    print(name, 'mounting pads, accessory pockets and foot clearances checked.', flush=True)
    App.closeDocument(doc.Name)


if __name__ == '__main__':
    check('Assembly_Stand', table=True)
    check('Assembly_Desktop', table=False)
