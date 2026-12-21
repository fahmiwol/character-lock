"""Render female and male realistic base meshes, front + yaw 30/45, for estimator calibration (CC0, no real person)."""
import bpy, math, os, sys
from mathutils import Vector
OUT = os.path.abspath(sys.argv[sys.argv.index("--") + 1:][0]); os.makedirs(OUT, exist_ok=True)
sc = bpy.context.scene
keep = {"GEO-body_female_realistic", "GEO-body_male_realistic"}
for o in list(bpy.data.objects):
    if o.name not in keep:
        bpy.data.objects.remove(o, do_unlink=True)
for n in keep:
    if n not in sc.collection.objects:
        sc.collection.objects.link(bpy.data.objects[n])
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"; sc.display.shading.color_type = "SINGLE"
sc.display.shading.single_color = (0.78, 0.62, 0.52)
sc.world = sc.world or bpy.data.worlds.new("w")
sc.world.color = (0.75, 0.75, 0.75)
sc.render.resolution_x, sc.render.resolution_y = 1024, 1536
cam_data = bpy.data.cameras.new("cam"); cam_data.lens = 50
cam = bpy.data.objects.new("cam", cam_data); sc.collection.objects.link(cam); sc.camera = cam
for sex in ("female", "male"):
    o = bpy.data.objects[f"GEO-body_{sex}_realistic"]
    for other in keep:
        bpy.data.objects[other].hide_render = other != o.name
    bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
    c = sum(bb, Vector()) / 8; h = max(v.z for v in bb) - min(v.z for v in bb)
    for yaw in (0, 30, 45):
        a = math.radians(yaw); d = h * 2.6
        cam.location = Vector((c.x + d * math.sin(a), c.y - d * math.cos(a), c.z))
        cam.rotation_euler = (math.radians(90), 0, a)
        sc.render.filepath = os.path.join(OUT, f"{sex}_yaw{yaw}.png")
        bpy.ops.render.render(write_still=True)
        print("REND", sex, yaw)
