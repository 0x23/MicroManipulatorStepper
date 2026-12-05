# Microscope Stand

A 3D printable stand for the Open Micro-Manipulator (hardware v4.0), made for working under a microscope.


<img src="images/stand_turntable.gif" alt="Turntable view of the manipulator on the stand" width="720">

## Features

- **End effector on top**, with one face with its two mounting holes level and facing up.
- **Defined position:** the motor brackets rest on three level seats and three upright faces (3-2-1 principle),
  clamped by four countersunk screws.
- **One solid body** with a filleted root into the base plate, printable without supports.
- **Electronics on board:** the control board sits upright on the back with the USB socket of the Pico to the left,
  the encoder board lies flat on the base plate.
- **Cable openings** to lead each motor cable to its connector on the control board.

Size: 154.5 x 111.5 x 103 mm (the control board overhangs the rear edge of the base plate by about 16 mm).

## Files

| Folder | Content |
| ------ | ------- |
| [stl](stl) | `Stand.stl`, ready to print |
| [cad](cad) | `Stand.FCStd`, `Stand.step` and the full assembly `Assembly_Stand.FCStd` (links to [Assembly_MicroManipulator.FCStd](../micro_manipulator/Assembly_MicroManipulator.FCStd)) |
| [scripts](scripts) | parametric FreeCAD scripts that generate the files above |
| [images](images) | renderings |

## 3D Printing

Recommended settings:

| Setting | Value |
| ------- | ----- |
| Nozzle | 0.6 mm |
| Material | PLA (PETG if your motors run hot) |
| Layer height | 0.25 mm, including the first layer, so the seats land on a layer |
| Line width | 0.65 mm |
| Walls | 4 |
| Top / bottom layers | 5 / 4 |
| Infill | 15 % gyroid |
| Supports | none |
| Brim | 5 mm, outer edge only |
| Nozzle / bed temperature | 215 °C / 60 °C, or as recommended for your filament |
| Orientation | as exported, base plate on the bed |
| Filament | roughly 200 - 250 g (estimate, check your slicer) |

- With a 0.4 mm nozzle use 0.2 mm layers and 5 walls.
- Slicers may report floating regions or overhangs. These are short bridges, such as the tops of the cable slots.
- Check in the preview that the small pilot holes for the board screws are open, and that the thin wall (1.1 mm)
  next to the tool hole of the upper screw is printed solid.
- Remove brim and stringing from the six seating faces, but do not sand them: they define the position.

## Materials

Needed in addition to the [bill of materials](../../documentation/bom/bom.md) of the manipulator:

| Qty | Part | Used for |
| --- | ---- | -------- |
| 4 | M3 x 20 countersunk screw (90°, hex socket) | manipulator to stand |
| 6 | M2.5 x 8 screw | control board, cuts its own thread into the print |
| 4 | M2.5 x 8 screw | encoder board, cuts its own thread into the print |
| 4 | self adhesive rubber foot, up to 12 mm diameter (optional) | recesses under the base plate |

Tools: a screwdriver for the M3 screws that reaches at least 90 mm deep into the 10 mm tool hole
(upper screw, accessed from below), and one for the M2.5 screws.

## Assembly

1. Set the manipulator onto the three level seats and push it against the upright faces.
2. Insert the four M3 screws: one from below through the base plate, two from the back and one from the left end.
   One of the rear screws is reached through the middle cable slot, so tighten it before routing that cable.
3. Screw the encoder board onto the four bosses on the base plate and the control board onto the six posts on the back.
4. Lead each motor cable into the hollow middle of the stand and out through the slot below its connector.

## Usage Notes

- Calibrate the joints with the manipulator mounted on the stand, as gravity acts on them depending on the orientation.
- One axis is vertical in this orientation, so the platform sinks when the motors are disabled.
  Keep objectives, tools and samples clear below it.
- Hold the stand when plugging or unplugging the power connector.

## Regenerating the Files

The scripts were written with FreeCAD 1.1 on Windows. Exporting the board models for the assembly additionally needs KiCad.
Run from the [scripts](scripts) folder in a bash shell:

```bash
"C:/Program Files/FreeCAD 1.1/bin/python.exe" build_stand.py
STAND_BATCH=1 "C:/Program Files/FreeCAD 1.1/bin/freecad.exe" build_assembly.py
```
