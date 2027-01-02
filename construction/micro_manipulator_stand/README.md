# Microscope Stand

A 3D printable stand for the Open Micro-Manipulator (hardware v4.0), made for working under a microscope.

## Choose a base

| | Optical table | Desktop |
| --- | --- | --- |
| Complete assembly | [![Microscope on an optical table](images/microscope_studio.png)](images/microscope_studio.png) | [![Microscope on a flat desktop](images/assembly_desktop.png)](images/assembly_desktop.png) |
| Stand | [STL](stl/Stand.stl) · [FreeCAD](cad/Stand.FCStd) · [STEP](cad/Stand.step) | [STL](stl/StandDesktop.stl) · [FreeCAD](cad/StandDesktop.FCStd) · [STEP](cad/StandDesktop.step) |
| Post foot | [STL](stl/PostFoot.stl) · [FreeCAD](cad/PostFoot.FCStd) · [STEP](cad/PostFoot.step) | [STL](stl/PostFootDesktop.stl) · [FreeCAD](cad/PostFootDesktop.FCStd) · [STEP](cad/PostFootDesktop.step) |
| Microscope mount | [STEP](cad/MicroscopeMount.step) | [STEP](cad/MicroscopeMountDesktop.step) |
| Working assembly | [FreeCAD](cad/Assembly_Stand.FCStd) | [FreeCAD](cad/Assembly_Desktop.FCStd) |

Choose **Optical table** for a 25 mm M6 grid. Choose **Desktop** for a flat work surface.
The desktop stand drops both left mounting tabs and tapers behind the right insert row.
The front-right corner still supports the post foot. The base has no M6 holes and the
desktop foot has no 16 mm bolt access opening. Both stands have the same six blind M4 insert pockets, so an existing
2020 extrusion mount also fits the desktop stand. Use the optical-table foot when fitting
the front-right M6 bolt. Both versions use the same [microscope clamp](stl/MicroscopeClamp.stl).

## Views

| Part | Optical table | Desktop |
| --- | --- | --- |
| Stand | ![Stand with M6 clearance holes](images/stand.png) | ![Compact desktop stand with a tapered rear corner](images/stand_desktop.png) |
| Stand details | [Top](images/stand_top.png) · [Rear and cable slots](images/stand_rear.png) | [Top](images/stand_desktop_top.png) · [Rear and cable slots](images/stand_desktop_rear.png) |
| Post foot | ![Post foot with bolt access](images/post_foot_inside.png) | ![Post foot with a solid wing](images/post_foot_desktop_inside.png) |
| Foot details | [Outside](images/post_foot_outside.png) · [Underside](images/post_foot_underside.png) · [Installed](images/post_foot.png) | [Outside](images/post_foot_desktop_outside.png) · [Underside](images/post_foot_desktop_underside.png) · [Installed](images/post_foot_desktop.png) |
| Assembly | [Front](images/microscope_mount.jpg) · [Rear](images/assembly_rear.png) · [High angle](images/assembly_overhead.png) | [Front](images/assembly_desktop.png) · [Rear](images/assembly_desktop_rear.png) |

[Control board close-up](images/control_board.png) · [Stand without microscope](images/stand_table.jpg) · [Rotating view](images/stand_turntable.gif)

## Features

- **End effector on top**, with one face with its two mounting holes level and facing up.
- **Defined position:** the motor brackets rest on three level seats and three upright faces (3-2-1 principle),
  clamped by four countersunk screws.
- **One solid body** with a filleted root into the base plate, printable without supports.
- **Electronics on board:** the control board sits upright on the back with the USB socket of the Pico to the left,
  the encoder board lies flat on the base plate.
- **Cable openings** to lead each motor cable to its connector on the control board.
- **Optional optical table mounting** with four M6 clearance holes on a 175 × 100 mm rectangle.
- **Stationary accessory mounts** with two rows of three M4 heat-set inserts near the end effector.

| Base | Printed dimensions | Print bed with 5 mm brim | Footprint with post foot |
| --- | --- | --- | --- |
| Optical table | 197 × 150 × 103 mm | 207 × 160 mm | 204 × 158 mm |
| Desktop | 179 × 150 × 103 mm | 189 × 160 mm | 186 × 158 mm |

The control board overhangs the rear edge by about 16 mm on both versions.

## Mounting layout

Coordinates in mm use the stand CAD origin. Looking down, +Y points towards the front
and the control board is at the rear. The top of the base is at Z = 10 mm.

| Mount | X | Y | Printed holes |
| --- | --- | --- | --- |
| Optical table only | −93, 82 | −50, 50 | Ø6.8 through, all four combinations |
| Front accessory row | 17, 42, 67 | 75 | Ø5.6 × 7 deep |
| Right accessory row | 82 | −25, 0, 25 | Ø5.6 × 7 deep |

Use two holes 25 or 50 mm apart for a stationary bracket. The end effector's nominal
reference point is (47.5, 47.5, 116). Check the complete bracket and its cables against
the moving arms and end effector throughout the intended travel before operating.

## Digital microscope mount

<img src="images/microscope_mount.jpg" alt="Split clamp holding a cylindrical microscope over the end effector on a vertical 2020 extrusion" width="520">

The one-piece foot rests on the top of the stand. A lip follows
the angled front-right corner down to the table. The two 56 mm ribs have rounded
transitions and hold the post with 38 mm between the upper and lower screw centres.
The [sliding clamp](stl/MicroscopeClamp.stl) centres a 33 mm cylindrical barrel over the
neutral end effector at X = Y = 47.5 mm. The upright reaches Z = 267 mm.

The [mount STEP](cad/MicroscopeMount.step) includes the upright and hardware. The
[FreeCAD assembly](cad/Assembly_Stand.FCStd) also includes a simplified microscope in
the `MicroscopeMount` group. Its length and lens position are illustrative. In the
shown position the lens is about 39.5 mm above the neutral platform surface.

<img src="images/post_foot.png" alt="Compact foot with rounded ribs and an integral lip resting on the optical table" width="600">

The [underside view](images/post_foot_underside.png) shows the two seating levels.
Use the two front inserts at (42, 75) and (67, 75) and the side insert at (82, 25).
The other three inserts remain free.
The lip clears the side of the stand by 0.6 mm and lands on the same plane as the
bare base. Rubber feet raise the stand and leave a gap under the lip.

| Qty | Hardware | Location |
| --- | --- | --- |
| 1 | 20 × 20 × 250 mm aluminium extrusion, 6 mm slots | Upright |
| 3 | M4 × 12 socket head screw | Foot to front and right inserts |
| 6 | M4 × 12 socket head screw and matching slot-6 M4 T-nut | Four at foot, two at sliding clamp |
| 1 | M4 × 25 socket head screw and M4 hex nut | Split collar |

1. Print the foot on its broad outer side as exported, with the lip facing sideways.
   Use at least four walls. Check the horizontal holes in the slicer, including the
   16 mm opening on the optical-table foot. Clear the screw holes and the 3 mm collar slit.
   Check the 33.3 mm bore on the barrel before fitting the microscope. The barrel must slide in axially.
2. Seat the stand flat and fasten the foot to both insert rows. The 7 mm plate leaves
   5 mm of screw engagement. On the optical-table foot, the 16 mm opening clears the front-right bolt.
   Check that the plate and lip seat together before tightening. If the lip is high,
   dress its underside until the foot sits flat. Shim a gap under the lip if needed.
   Slide two nuts into each of the two outward-facing profile slots.
   Seat the extrusion squarely against the foot and tighten the four side screws.
   Check that the screws clamp the profile before bottoming in the slots. The model
   assumes 6 mm of screw projection into the profile.
3. Fit two nuts in the slot facing the rear control board. Attach the clamp high on
   the rail with both screws. Support the clamp whenever loosening them to set height.
4. Insert the microscope and tighten the pinch bolt gently on a straight barrel
   section away from the focus ring. Secure the cable to the post with slack for
   adjustment. Check retention, focus and clearance over the entire intended motion
   before running the manipulator. Keep the lens clear during homing.

## Transport guard

<img src="images/transport_packed.png" alt="Protective hood on the stand with the orange hatch and sliding key secured" width="590">

The guard fits either base. The [packed assembly](cad/Assembly_Transport.FCStd) shows the optical-table stand with the
microscope, post, foot and optical table hardware removed. The [guard STEP](cad/TransportGuard.step)
contains just the three printed parts and their fasteners. The closed hood shields the six
brass rods from direct contact. The two orange parts limit movement of the bare end effector.

<img src="images/transport_latch.png" alt="Hood hidden and hatch raised to show the support key beneath the navy platform and stops above it" width="520">

The image shows the hatch raised with the shell hidden. The key supports the solid
underside of the platform. A continuous rim limits lateral movement and a flat pad limits
upward movement. The nominal gap is 0.65 mm in each direction at the neutral CAD
position. Gravity can settle the platform onto the key. Neither part grips a rod or a
ball joint. This design is for upright, padded hand transport. It has not been drop
tested. Carry the stand by its base and keep loose items out from underneath.

<img src="images/transport_hatch.png" alt="Hatch in print orientation showing a continuous raised rim with an open corner for the linkages" width="500">

The rim wraps around the platform and joins the pad along its full length. It
projects 7.15 mm past the pad. The open corner clears the upper linkage. This
hatch fits the original hood and key, so only the hatch needs reprinting.

### Print and hardware

| Part | Quantity | Notes |
| --- | --- | --- |
| [Hood](stl/TravelHood.stl) | 1 | Roof on the bed, 178 × 169 × 132 mm before brim |
| [Key](stl/TravelKey.stl) | 1 | Flat outer face on the bed, tongue pointing up |
| [Hatch](stl/TravelHatch.stl) | 1 | Padlock face on the bed, rim pointing up |
| M4 × 12 socket head screw | 4 | Hood to existing M4 inserts at (17, 75), (67, 75), (82, −25), (82, 25) |
| M3 heat-set insert | 5 | 5 mm long, compatible with Ø4.1 mm pilots in the hood |
| M3 × 8 socket head screw | 5 | Two for the key, three for the hatch |

Print in the supplied orientations. For a 0.4 mm nozzle, use at least four walls
and 0.2 mm layers on the hatch. Check that the narrow rim is filled with continuous
extrusion lines in the slicer preview. Use a temperature that gives good layer
adhesion for your filament. Check the key slot bridge and mounting tabs in the
slicer. Remove stray plastic and inspect for warping, especially around the hatch.
Fit the five M3 inserts flush in the **empty hood** away from the manipulator. Check
the pilot size against the insert maker's drawing. Dry-fit both orange parts and
their screws before putting the hood on the stand. The key must slide freely and
the hatch must seat without pulling it down with the screws.

### Packing

1. Remove the sample and any tool on the end effector. Support the platform as motor
   power is removed. Disconnect power, USB and external leads. Remove the microscope
   assembly including its foot and take the stand off the table if bolted down. Secure internal cables
   clear of the rim. Keep the mechanism unpowered while the guard is fitted.
2. With the bare platform near neutral, lower the empty hood vertically, key slot
   towards the front. Watch through the hatch opening. Stop if anything catches.
   Tighten all four M4 screws evenly before fitting the key. The key blocks driver
   access to one screw.
3. Through the opening, support **only the solid platform**. Position it gently above
   the key slot. Slide the key straight in underneath and verify visually that it is
   under the platform and clear of the linkages. Fit the two M3 screws. Never use
   a screw to pull the key past an obstruction.
4. Lower the hatch straight into the opening. Ensure the rim passes around the
   platform and the locating lip seats freely. Secure with three M3 screws. If it
   resists, lift it out and recheck position and print tolerances. Never force the
   joints. Check the fit upright before carrying.

### Unpacking

Remove the hatch first. Support the platform, withdraw the key, then unscrew and
lift off the hood. Check the rods and ball joints before reconnecting power.
**Never home or drive the mechanism with any part of the guard fitted.**

## Files

| Folder | Content |
| ------ | ------- |
| [stl](stl) | Both stands and post feet, the common microscope clamp and the transport parts in print orientation |
| [cad](cad) | FreeCAD and STEP models. Keep the adjacent [micro_manipulator](../micro_manipulator) folder in place for the linked mechanism in each assembly. |
| [scripts](scripts) | Parametric FreeCAD generators, fit checks and Blender rendering script |
| [images](images) | Renders and the [Blender studio](images/MicroscopeStudio.blend) |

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
| Filament | check the estimate for the wider plate in your slicer |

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
| 4 | M6 socket head screw, 20 mm long in the model | optional optical table mounting |
| 4 | M6 flat washer, 12 mm OD × 1.6 mm thick | spread the bolt load on the print |
| 6 | M4 brass heat-set insert, 6 mm long, compatible with a 5.6 mm pilot | optional accessory mounts |

Tools: a screwdriver for the M3 screws that reaches at least 90 mm deep into the 10 mm tool hole
(upper screw, accessed from below), and one for the M2.5 screws.

## Assembly

Before fitting the electronics, install any required inserts flush from above. Check the
insert manufacturer's pilot diameter and test the fit on a small print first. Adjust
`INSERT_PILOT`, `INSERT_LENGTH` and `INSERT_DEPTH` in `scripts/build_stand.py` if needed.
Leave clearance for displaced plastic below the insert. Choose accessory screws that
extend at most 6 mm into the base.

1. Set the manipulator onto the three level seats and push it against the upright faces.
2. Insert the four M3 screws: one from below through the base plate, two from the back and one from the left end.
   One of the rear screws is reached through the middle cable slot, so tighten it before routing that cable.
3. Screw the encoder board onto the four bosses on the base plate and the control board onto the six posts on the back.
4. Lead each motor cable into the hollow middle of the stand and out through the slot below its connector.
5. For optical table use, omit the rubber feet and seat the plate flat on the 25 mm grid. Fit the
   four M6 screws with washers from above. The modelled screws project 8.4 mm below the
   plate. Check the table's usable thread depth and adjust screw length before tightening.
   Tighten evenly in a diagonal sequence without crushing the print. For desktop use,
   seat the base directly on the desk or fit rubber feet and shim under the post lip.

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
"C:/Program Files/FreeCAD 1.1/bin/python.exe" build_microscope.py
STAND_BATCH=1 "C:/Program Files/FreeCAD 1.1/bin/freecad.exe" build_assembly.py
```

Set `BODY_D`, `POST_LENGTH` and `ARM_Z` in `scripts/build_microscope.py` to change the
barrel diameter, extrusion length or clamp height. Use `SIDE_GAP` to adjust the clearance
between the lip and the outer rim. Run the script to export the printed parts
in FreeCAD, STEP and STL formats. Then run `build_assembly.py` to refresh the mount STEP
and full assembly. Set `STAND_UPDATE_BASE=1` for this last step to reuse the existing
boards without KiCad. This reloads `Stand.FCStd` and replaces the `TableHardware`,
`AccessoryInserts` and `MicroscopeMount` groups. Use a full rebuild if the boards,
manipulator placement or original mounting screws change.

Both part scripts export the two configurations in one run. After updating the
working assembly, run the following command to copy it to `Assembly_Desktop.FCStd`,
swap in the desktop parts and remove the table hardware. This also exports
`MicroscopeMountDesktop.step` and reuses the saved boards. The second command checks the
mounting pads, insert pockets and post foot clearances in both saved assemblies.

```bash
STAND_BATCH=1 STAND_DESKTOP=1 "C:/Program Files/FreeCAD 1.1/bin/freecad.exe" build_assembly.py
"C:/Program Files/FreeCAD 1.1/bin/python.exe" check_mounts.py
```

For the transport configuration, start with the saved working assembly in `cad`.
From `scripts`, run the following in a bash shell. The second command copies the
working assembly into a separate transport document and replaces its accessories.

```bash
"C:/Program Files/FreeCAD 1.1/bin/python.exe" build_transport.py
STAND_BATCH=1 STAND_TRANSPORT=1 "C:/Program Files/FreeCAD 1.1/bin/freecad.exe" build_assembly.py
"C:/Program Files/FreeCAD 1.1/bin/python.exe" check_transport.py
```

The check tests the saved assembly for intersections, checks the rim’s insertion
path past the linkages and probes the six stops at the configured `PLAY`. The hood is shown translucent in FreeCAD for inspection.

### Rendering

The [studio scene](images/MicroscopeStudio.blend) contains both configurations and
the circuit boards with component colors from the KiCad models. The Pico and microscope
are simplified placeholders. The meshes are embedded, so refresh them in Blender if
the CAD changes. From the stand folder, use Blender 5 with Cycles to render all stills,
selected views by filename stem, or the rotating view.

```bash
blender -b images/MicroscopeStudio.blend -P scripts/render.py
blender -b images/MicroscopeStudio.blend -P scripts/render.py -- stand_desktop_top post_foot_inside
blender -b images/MicroscopeStudio.blend -P scripts/render.py -- turntable
ffmpeg -y -framerate 15 -i images/frames/%03d.png -filter_complex \
  '[0:v]split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=bayer:bayer_scale=3' -loop 0 images/stand_turntable.gif
```

The turntable command writes 72 frames to `images/frames/`. Enable Open Image Denoise
in Cycles or denoise the images before encoding if your Blender build lacks that option.
