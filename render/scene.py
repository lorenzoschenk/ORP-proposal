"""Blender scene: FR3 Duo-style bimanual robot (FR3 arms + Franka Hand, MuJoCo Menagerie meshes) at a kitchen counter,
seen from its head camera. Renders base.png, mask_spoon.png, ghost.png and points.json into OUT.
Run: python3 scene_ik.py (writes q.json), then MENAGERIE=<menagerie clone> blender -b --python scene.py -- <out_dir> 128,
then python3 composite.py <out_dir> robot_view.png and crop to 2000x1080 from the top."""
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fr3kin import HAND, T, fk, quat  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = argv[0] if argv else os.path.join(HERE, "out")
SAMPLES = int(argv[1]) if len(argv) > 1 else 128
os.makedirs(OUT, exist_ok=True)
MEN = os.environ.get("MENAGERIE", os.path.join(HERE, "mujoco_menagerie"))  # clone of google-deepmind/mujoco_menagerie
FR3 = os.path.join(MEN, "franka_fr3", "assets")
PANDA = os.path.join(MEN, "franka_emika_panda", "assets")
TABLE = 0.80

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


# ---------------------------------------------------------------- materials
def mat(name, color, rough=0.4, metal=0.0, coat=0.0, emit=None, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = 2.0
    b.inputs["Alpha"].default_value = alpha
    return m


M = {
    "white": mat("white", (0.86, 0.86, 0.85), 0.32, coat=0.25),
    "off_white": mat("off_white", (0.78, 0.80, 0.81), 0.35, coat=0.2),
    "black": mat("black", (0.025, 0.025, 0.027), 0.45),
    "gray": mat("gray", (0.55, 0.55, 0.56), 0.3, metal=0.6),
    "red": mat("red", (0.8, 0.05, 0.03), 0.4),
    "button_green": mat("bg", (0.05, 0.45, 0.06), 0.4),
    "button_red": mat("br", (0.45, 0.01, 0.01), 0.4),
    "button_blue": mat("bb", (0.02, 0.3, 0.6), 0.4),
}
GHOST = mat("ghost", (0.30, 0.75, 1.0), 0.35, emit=(0.30, 0.80, 1.0))  # opaque; made translucent in 2D
GHOST.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 0.35


def granite():
    """Dark polished granite: fine noise for the body, sparse light grains."""
    m = bpy.data.materials.new("granite")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.14
    b.inputs["Coat Weight"].default_value = 0.4
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 900
    n.inputs["Detail"].default_value = 4
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = 0.30, (0.010, 0.010, 0.010, 1)
    e[1].position, e[1].color = 0.56, (0.045, 0.042, 0.040, 1)
    e.new(0.63).color = (0.09, 0.085, 0.08, 1)
    e.new(0.66).color = (0.42, 0.40, 0.37, 1)
    e.new(0.69).color = (0.05, 0.048, 0.045, 1)
    nt.links.new(n.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return m


def wood():
    m = bpy.data.materials.new("wood")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.5
    w = nt.nodes.new("ShaderNodeTexWave")
    w.inputs["Scale"].default_value = 6
    w.inputs["Distortion"].default_value = 8
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.33, 0.19, 0.09, 1)
    ramp.color_ramp.elements[1].color = (0.55, 0.36, 0.19, 1)
    nt.links.new(w.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return m


# ---------------------------------------------------------------- helpers
def import_obj(path, Mw, material, name=None):
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z")
    objs = [o for o in bpy.data.objects if o not in before]
    for o in objs:
        o.matrix_world = Matrix(Mw.tolist())
        o.data.materials.clear()
        o.data.materials.append(material)
        for p in o.data.polygons:
            p.use_smooth = True
        if name:
            o.name = name
    return objs


def box(name, size, loc, material, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        mod = o.modifiers.new("bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 6
    o.data.materials.append(material)
    for p in o.data.polygons:
        p.use_smooth = bevel > 0
    return o


def lathe(name, profile, loc, material, steps=96):
    """Spin an (r, z) profile around z."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    vs = [bm.verts.new((r, 0, z)) for r, z in profile]
    edges = [bm.edges.new((vs[i], vs[i + 1])) for i in range(len(vs) - 1)]
    bmesh.ops.spin(bm, geom=vs + edges, cent=(0, 0, 0), axis=(0, 0, 1), angle=2 * math.pi, steps=steps,
                   use_merge=True)
    bm.to_mesh(me)
    o = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(o)
    o.location = loc
    me.materials.append(material)
    for p in me.polygons:
        p.use_smooth = True
    return o


# ---------------------------------------------------------------- robot
FR3_GEOMS = [  # (link index, mesh, material) from fr3.xml
    (0, "link0_0", "black"), (0, "link0_1", "white"), (0, "link0_2", "white"), (0, "link0_3", "white"),
    (0, "link0_4", "white"), (0, "link0_5", "red"), (0, "link0_6", "black"), (1, "link1", "white"),
    (2, "link2", "white"), (3, "link3_0", "white"), (3, "link3_1", "black"), (4, "link4_0", "white"),
    (4, "link4_1", "black"), (5, "link5_0", "white"), (5, "link5_1", "white"), (5, "link5_2", "black"),
    (6, "link6_0", "button_green"), (6, "link6_1", "white"), (6, "link6_2", "white"), (6, "link6_3", "gray"),
    (6, "link6_4", "button_red"), (6, "link6_5", "white"), (6, "link6_6", "black"), (6, "link6_7", "button_blue"),
    (7, "link7_0", "black"), (7, "link7_1", "white"), (7, "link7_2", "white"), (7, "link7_3", "black")]
HAND_GEOMS = [("hand_0", "off_white"), ("hand_1", "black"), ("hand_2", "black"), ("hand_3", "white"),
              ("hand_4", "off_white")]
FINGER_GEOMS = [("finger_0", "off_white"), ("finger_1", "black")]


def hand_at(Mhand, opening, material=None, tag="hand"):
    objs = []
    for mesh, m in HAND_GEOMS:
        objs += import_obj(os.path.join(PANDA, mesh + ".obj"), Mhand, material or M[m])
    for side in (0, 1):
        Mf = Mhand @ T(quat(*((1, 0, 0, 0) if side == 0 else (0, 0, 0, 1))), (0, 0, 0.0584)) @ T(p=(0, opening, 0))
        for mesh, m in FINGER_GEOMS:
            objs += import_obj(os.path.join(PANDA, mesh + ".obj"), Mf, material or M[m])
    for o in objs:
        o.name = tag
    return objs


def arm(base, q, opening=0.03):
    frames = fk(base, q)
    objs = []
    for i, mesh, m in FR3_GEOMS:
        objs += import_obj(os.path.join(FR3, mesh + ".obj"), frames[i], M[m])
    objs += hand_at(frames[-1], opening)
    return frames


def base(side):
    z = np.array([0, side, 0.0])
    x = np.array([1, 0, 0.0])
    y = np.cross(z, x)
    return T(np.column_stack([x, y, z]), (0.0, side * 0.17, 1.15))


qs = json.load(open(os.path.join(HERE, "q.json")))
fL = arm(base(1), qs["L"], 0.035)
fR = arm(base(-1), qs["R"], 0.01)

# torso (FR3 Duo style): shoulder block, column, camera mast
box("shoulder", (0.26, 0.20, 0.24), (-0.03, 0, 1.15), M["white"], bevel=0.04)
box("column", (0.22, 0.26, 1.7), (-0.22, 0, 0.85), M["white"], bevel=0.03)
box("rail", (0.01, 0.08, 1.2), (-0.105, 0, 0.75), M["black"])
bpy.ops.mesh.primitive_cylinder_add(radius=0.012, depth=0.36, location=(-0.04, 0, 1.43))
bpy.context.object.data.materials.append(M["gray"])
box("cam_bar", (0.04, 0.16, 0.03), (-0.02, 0, 1.62), M["black"], bevel=0.005)

# ---------------------------------------------------------------- scene
G = granite()
W = wood()
box("counter", (1.0, 1.9, 0.04), (0.72, 0, TABLE - 0.02), G, bevel=0.004)
box("cabinet", (0.95, 1.9, 0.76), (0.74, 0, TABLE - 0.42), mat("cab", (0.82, 0.82, 0.80), 0.5))
wall = box("wall", (0.05, 3.0, 2.2), (1.25, 0, 1.1), mat("wallm", (0.85, 0.84, 0.81), 0.8))
box("backsplash", (0.02, 1.9, 0.5), (1.215, 0, TABLE + 0.25), mat("tile", (0.9, 0.9, 0.88), 0.15, coat=0.4))
box("board", (0.24, 0.36, 0.018), (0.92, 0.42, TABLE + 0.009), W, bevel=0.006).rotation_euler.z = 0.15

plate = lathe("plate", [(0.0, 0.003), (0.075, 0.003), (0.085, 0.006), (0.095, 0.013), (0.12, 0.020),
                        (0.128, 0.021), (0.13, 0.019), (0.118, 0.012), (0.09, 0.004), (0.07, 0.0)],
              (0.66, -0.20, TABLE), mat("ceramic", (0.92, 0.92, 0.9), 0.08, coat=0.6))
mug = lathe("mug", [(0.0, 0.006), (0.036, 0.006), (0.038, 0.012), (0.04, 0.095), (0.042, 0.1), (0.036, 0.1),
                    (0.034, 0.012), (0.0, 0.012)],
            (0.95, -0.42, TABLE), mat("mugm", (0.18, 0.3, 0.45), 0.2, coat=0.6))
bpy.ops.mesh.primitive_torus_add(major_radius=0.025, minor_radius=0.006, location=(0.95, -0.37, TABLE + 0.055),
                                 rotation=(math.pi / 2, 0, 0))
bpy.context.object.data.materials.append(bpy.data.materials["mugm"])

# spoon: handle across the gripper's finger axis (fingers open along yaw 20 deg -> handle along yaw 110 deg)
steel = mat("steel", (0.8, 0.8, 0.82), 0.12, metal=1.0)
yaw = math.radians(110)
c = Vector((0.52, 0.10, TABLE))
d = Vector((math.cos(yaw), math.sin(yaw), 0))
bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=c - d * 0.085 + Vector((0, 0, 0.007)))
bowl = bpy.context.object
bowl.scale = (0.036, 0.022, 0.007)
bowl.rotation_euler.z = yaw
bowl.data.materials.append(steel)
bpy.ops.object.shade_smooth()
bpy.ops.mesh.primitive_cube_add(size=1, location=c + d * 0.02 + Vector((0, 0, 0.004)))
handle = bpy.context.object
handle.scale = (0.15, 0.011, 0.003)
handle.rotation_euler.z = yaw
handle.data.materials.append(steel)
hb = handle.modifiers.new("b", "BEVEL")
hb.width = 0.0012
hb.segments = 3
spoon = [bowl, handle]
for o in spoon:
    o.name = "spoon"


# kitchen around it: upper cabinets, a bowl, a bottle, a towel
front = mat("front", (0.42, 0.30, 0.20), 0.45)
for i, y in enumerate((-0.75, -0.25, 0.25, 0.75)):
    box(f"upper{i}", (0.34, 0.49, 0.7), (1.06, y, 1.85), front, bevel=0.01)
lathe("bowl", [(0.0, 0.004), (0.04, 0.004), (0.07, 0.03), (0.085, 0.06), (0.08, 0.06), (0.065, 0.032),
               (0.035, 0.01), (0.0, 0.01)], (1.0, 0.05, TABLE), mat("bowlm", (0.85, 0.83, 0.78), 0.2, coat=0.5))
for k, (fx, fy) in enumerate(((0.99, 0.04), (1.02, 0.08), (0.98, 0.09))):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.034, location=(fx, fy, TABLE + 0.05 + 0.01 * k))
    bpy.context.object.data.materials.append(mat(f"fruit{k}", ((0.85, 0.45, 0.05), (0.6, 0.75, 0.1), (0.75, 0.1, 0.05))[k], 0.35))
    bpy.ops.object.shade_smooth()
lathe("bottle", [(0.0, 0.0), (0.035, 0.0), (0.036, 0.18), (0.012, 0.23), (0.012, 0.27), (0.0, 0.27)],
      (1.08, -0.62, TABLE), mat("glass", (0.12, 0.30, 0.15), 0.08, coat=0.8))
towel = box("towel", (0.20, 0.28, 0.012), (0.42, 0.55, TABLE + 0.006), mat("towelm", (0.36, 0.45, 0.56), 1.0), bevel=0.005)
towel.rotation_euler.z = -0.3

# ---------------------------------------------------------------- predicted action chunk (ghost layer)
Hh = fL[-1]  # current hand pose
grasp = Hh.copy()
grasp[2, 3] = TABLE + 0.004 + 0.1034 + 0.003 - 0.0  # TCP at the handle; hand frame is 0.1034 above the TCP
lift = grasp.copy()
lift[2, 3] += 0.12
lift[0, 3] += 0.05
lift[1, 3] -= 0.12
place = grasp.copy()
place[0, 3], place[1, 3], place[2, 3] = 0.66, -0.20, TABLE + 0.03 + 0.1034
ghosts = []
for Mg, op in ((grasp, 0.006), (lift, 0.006), (place, 0.006)):
    ghosts += hand_at(Mg, op, GHOST, tag="ghost")


def tcp_of(Mh):
    return (Mh @ T(p=(0, 0, 0.1034)))[:3, 3]


pts = [tcp_of(Hh), tcp_of(grasp), tcp_of(lift), tcp_of(place)]
curve = bpy.data.curves.new("path", "CURVE")
curve.dimensions = "3D"
sp = curve.splines.new("BEZIER")
sp.bezier_points.add(len(pts) - 1)
for bp, p in zip(sp.bezier_points, pts):
    bp.co = Vector(p)
    bp.handle_left_type = bp.handle_right_type = "AUTO"
curve.bevel_depth = 0.004
path = bpy.data.objects.new("path", curve)
bpy.context.collection.objects.link(path)
path.data.materials.append(GHOST)
ghosts.append(path)

# ---------------------------------------------------------------- camera and light
cam_data = bpy.data.cameras.new("head")
cam_data.lens = 20
cam_data.sensor_width = 36
cam = bpy.data.objects.new("head", cam_data)
bpy.context.collection.objects.link(cam)
cam.location = (0.02, 0, 1.62)
direction = Vector((0.74, -0.02, TABLE)) - cam.location
cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
scene.camera = cam

world = bpy.data.worlds.new("w")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.75, 0.78, 0.82, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.15
scene.world = world


def area(name, loc, target, size, power, color=(1, 1, 1)):
    l = bpy.data.lights.new(name, "AREA")
    l.size = size
    l.energy = power
    l.color = color
    o = bpy.data.objects.new(name, l)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(o)


area("ceiling", (0.7, 0.3, 2.4), (0.6, 0, TABLE), 0.6, 70, (1.0, 0.92, 0.82))
area("window", (0.6, 1.9, 1.6), (0.6, -0.2, TABLE), 1.2, 260, (0.95, 0.97, 1.0))
area("fill", (-0.6, -1.0, 1.8), (0.6, 0, TABLE), 1.0, 30)

# ---------------------------------------------------------------- render settings
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = True
scene.cycles.device = "GPU"
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = True
scene.render.resolution_x = 2000
scene.render.resolution_y = 1250
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"

bpy.context.view_layer.update()
# 2D points for the overlay
proj = lambda p: list(world_to_camera_view(scene, cam, Vector(p)))[:2]
json.dump({"tcp_now": proj(pts[0]), "grasp": proj(pts[1]), "lift": proj(pts[2]), "place": proj(pts[3]),
           "spoon": proj(c), "plate": proj((0.66, -0.20, TABLE + 0.02))},
          open(os.path.join(OUT, "points.json"), "w"))

# pass 1: the photo, without the ghost layer
for o in ghosts:
    o.hide_render = True
scene.render.filepath = os.path.join(OUT, "base.png")
bpy.ops.render.render(write_still=True)

# pass 2: spoon mask (everything else held out, spoon flat white)
others = [o for o in scene.objects if o.type == "MESH" and o not in spoon and o not in ghosts]
for o in others:
    o.is_holdout = True
flat = mat("flat", (0, 0, 0), emit=(1, 1, 1))
flat.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 1.0
saved = [o.data.materials[0] for o in spoon]
for o in spoon:
    o.data.materials[0] = flat
scene.render.film_transparent = True
scene.cycles.samples = 16
scene.cycles.use_denoising = False
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.render.filepath = os.path.join(OUT, "mask_spoon.png")
scene.render.image_settings.color_mode = "RGBA"
bpy.ops.render.render(write_still=True)

# pass 3: ghost layer (held out by the real scene, so the arms occlude it correctly)
for o, m in zip(spoon, saved):
    o.data.materials[0] = m
for o in spoon:
    o.is_holdout = True
for o in ghosts:
    o.hide_render = False
scene.cycles.samples = 64
scene.cycles.use_denoising = True
scene.view_settings.view_transform = "AgX"
scene.render.filepath = os.path.join(OUT, "ghost.png")
bpy.ops.render.render(write_still=True)
print("DONE", OUT)
