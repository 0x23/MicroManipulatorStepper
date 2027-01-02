"""Render the embedded parts and assemblies with Blender 5 in background mode.

blender -b images/MicroscopeStudio.blend -P scripts/render.py
Pass view names after -- to render a subset, or -- turntable for a frame sequence.
"""
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

scene = bpy.context.scene
camera = scene.camera
output = Path(bpy.data.filepath).parent
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
scene.render.use_persistent_data = True
scene.cycles.max_bounces = 5
scene.cycles.samples = 16
scene.cycles.sample_clamp_indirect = 3
scene.render.image_settings.color_mode = 'RGB'
scene.render.resolution_percentage = 100
camera.data.type = 'ORTHO'
camera.data.dof.use_dof = False

# Each part is stored in assembly coordinates. Leave the lighting fixed between shots.
objects = {o.name: o for o in scene.objects if o.type == 'MESH'}
mechanism = {n for n in objects if n.startswith('MicroManipulator')}
base = mechanism | {'AccessoryInserts', 'MountingScrews', 'EncoderBoard',
                    'ControlBoard', 'Pico2_placeholder'}
mount = {n for n in objects if n.startswith('Cylinder')} | {
    'Extrusion2020', 'MicroscopeClamp', 'Pinch', 'PostM4', 'SlotNut', 'Microscope_placeholder'}
bolted = base | {'Stand', 'TableHardware'}
complete = bolted | mount | {'PostFoot'}
desktop = base | mount | {'StandDesktop', 'PostFootDesktop'}
floor = objects['Plane']
floor_bsdf = floor.active_material.node_tree.nodes.get('Principled BSDF')


def setup(parts, table=False):
    for name, obj in objects.items():
        obj.hide_render = name not in parts
    objects['Table'].hide_render = not table
    floor.hide_render = table
    floor.location.z = -.0005
    floor_bsdf.inputs['Base Color'].default_value = (.58, .63, .70, 1)
    scene.view_settings.exposure = .35 if table else 0
    scene.world.color = (.15, .19, .28) if table else (.62, .68, .78)
    bpy.context.view_layer.update()


def frame(parts, direction, width, height):
    """Fit the projected silhouette, including asymmetric parts such as the foot."""
    camera.rotation_euler = Vector(direction).to_track_quat('Z', 'Y').to_euler()
    rotation = camera.rotation_euler.to_matrix()
    bounds = []
    for name in parts:
        obj = objects[name]
        transform = rotation.transposed().to_4x4() @ obj.matrix_world
        # Sample dense meshes to keep framing fast for the full assembly.
        vertices = obj.data.vertices
        stride = max(1, len(vertices) // 20000)
        bounds.extend(transform @ vertices[i].co for i in range(0, len(vertices), stride))
    x, y, z = zip(*bounds)
    center = Vector([(min(axis) + max(axis)) / 2 for axis in (x, y, z)])
    center.z += 10
    camera.location = rotation @ center
    scale = max((max(x) - min(x)) / width, (max(y) - min(y)) / height)
    camera.data.ortho_scale = 1.16 * max(width, height) * scale


def save(name, width, height):
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.image_settings.file_format = 'JPEG' if name.endswith('.jpg') else 'PNG'
    scene.render.image_settings.quality = 95
    scene.render.filepath = str(output / name)
    bpy.ops.render.render(write_still=True)


def view(name, parts, direction, width=1280, height=1040, table=False):
    if args and Path(name).stem not in args:
        return
    setup(parts, table)
    frame(parts, direction, width, height)
    save(name, width, height)


if 'turntable' in args:
    setup(bolted)
    scene.cycles.samples = 5
    camera.data.ortho_scale = 3.32
    for i in range(72):
        angle = math.radians(42 + 5 * i)
        eye = Vector((math.cos(angle), math.sin(angle), .78)).normalized()
        camera.rotation_euler = eye.to_track_quat('Z', 'Y').to_euler()
        camera.location = Vector((-.04, .08, .53)) + eye * 10
        save('frames/%03d.png' % i, 720, 540)

view('stand_table.jpg', bolted, (.86, 1, 1.21), 1350, 1050)
view('microscope_studio.png', complete, (-.72, 1, .53), 1400, 1680, True)
view('microscope_mount.jpg', complete, (.55, 1, .43), 1100, 1320, True)
view('assembly_rear.png', complete, (-.58, -1, .53), 1160, 1400, True)
view('assembly_overhead.png', complete, (.48, -.45, 1.6), 1320, 1200, True)
view('assembly_desktop.png', desktop, (-.69, 1, .63), 1160, 1400)
view('assembly_desktop_rear.png', desktop, (.52, -1, .49), 1160, 1400)

for suffix, variant in [('', ''), ('_desktop', 'Desktop')]:
    stand = {'Stand' + variant}
    foot = {'PostFoot' + variant}
    view('stand' + suffix + '.png', stand, (-.76, 1, .87))
    view('stand' + suffix + '_rear.png', stand, (.86, -1, .7))
    view('stand' + suffix + '_top.png', stand, (.001, .03, 1))
    view('post_foot' + suffix + '_inside.png', foot, (-.7, -1, .94), 1100, 1000)
    view('post_foot' + suffix + '_outside.png', foot, (1, .69, .65), 1100, 1000)
    # Turn the foot over so its two seating planes face the softboxes.
    obj = objects['PostFoot' + variant]
    original = obj.matrix_world.copy()
    obj.rotation_euler.x = math.pi
    obj.location.z = obj.dimensions.z
    view('post_foot' + suffix + '_underside.png', foot, (.67, -.65, 1.32), 1100, 940)
    obj.matrix_world = original


def detail(name, parts, target, direction, span, table=False):
    """Fixed framing for details that occupy only part of the assembly."""
    if args and Path(name).stem not in args:
        return
    setup(parts, table)
    eye = Vector(direction).normalized()
    camera.rotation_euler = eye.to_track_quat('Z', 'Y').to_euler()
    camera.location = Vector(target) + eye * 10
    camera.data.ortho_scale = span
    save(name, 1280, 960)


detail('post_foot.png', complete, (.72, .62, .31), (1, .77, .63), 1.37, True)
detail('post_foot_desktop.png', desktop, (.73, .58, .25), (.67, 1, 1.45), 1.56)
detail('control_board.png', bolted, (-.14, -.65, .61), (-.34, -1, .32), 1.19)
objects['TravelHatch'].location.z = .24
detail('transport_latch.png', base | {'Stand', 'TravelHatch', 'TravelKey'},
       (.33, .34, 1.26), (.75, 1, .53), 1.9)
