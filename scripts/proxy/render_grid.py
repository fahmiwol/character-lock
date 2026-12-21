"""Render a CC0 mannequin at known camera elevation / head bow / yaw (Blender, headless). Ground truth per image
goes to <out>/truth.jsonl. Geometry and true pitch come from character_lock.proxycal (single source).

Asset: Blender Studio "Human Base Meshes" bundle (CC0), https://mirror.blender.org/demo/asset-bundles/human-base-meshes/
Usage:
  blender -b --factory-startup <human_base_meshes_bundle.blend> -P scripts/proxy/render_grid.py -- \
      --out DIR --grid "0:0:0,30:0:0" [--body female_realistic] [--lens 35] [--dist 1.6] [--hair none|long] [--res 768]
Uses no real person's face. Writes only inside --out.
"""
import argparse
import json
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from character_lock.proxycal import parse_grid, true_pitch, true_pitch_axis  # noqa: E402

BODIES = {"female_realistic", "male_realistic", "female_stylized", "male_stylized"}


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--grid", required=True)
    p.add_argument("--body", default="female_realistic", choices=sorted(BODIES))
    p.add_argument("--lens", type=float, default=35.0)
    p.add_argument("--dist", type=float, default=1.6)
    p.add_argument("--hair", default="none", choices=["none", "long"])
    p.add_argument("--res", type=int, default=768)
    p.add_argument("--sensor-height", type=float, default=24.0,
                   help="vertical sensor size (mm); 36 = full-frame portrait. kal2 used 24 (35 mm read as 52.5 FF)")
    p.add_argument("--light-z", type=float, default=2.4, help="key light height (m); keep above the highest camera")
    p.add_argument("--aim-drop", type=float, default=0.35, help="aim this far below the eyes (m)")
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:])


def mat(name, rgb, rough=0.5, sss=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1); p.inputs["Roughness"].default_value = rough
    if "Subsurface Weight" in p.inputs:
        p.inputs["Subsurface Weight"].default_value = sss
    return m


def solid(name, loc, half, sphere=False):
    """Mesh object built with the data API (bpy.ops + active_object is unreliable in background loops:
    measured 2026-12-21, one of two cubes stayed 1 m and hid the subject)."""
    import bmesh
    bm = bmesh.new()
    if sphere:
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1.0)
    else:
        bmesh.ops.create_cube(bm, size=2.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * half[0], v.co.y * half[1], v.co.z * half[2]))
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); ob.location = loc
    bpy.context.scene.collection.objects.link(ob)
    return ob


def eye_material():
    m = bpy.data.materials.new("mata"); m.use_nodes = True
    nt = m.node_tree; p = nt.nodes["Principled BSDF"]
    oc = nt.nodes.new("ShaderNodeTexCoord"); sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    mr = nt.nodes.new("ShaderNodeMapRange"); ramp = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(oc.outputs["Object"], sep.inputs[0]); nt.links.new(sep.outputs["Y"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    cr = ramp.color_ramp; cr.interpolation = "CONSTANT"
    cr.elements[0].position = 0.0; cr.elements[0].color = (0.02, 0.015, 0.01, 1)
    cr.elements[1].position = 0.06; cr.elements[1].color = (0.20, 0.10, 0.05, 1)
    cr.elements.new(0.16).color = (0.92, 0.90, 0.88, 1)
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"]); p.inputs["Roughness"].default_value = 0.1
    return m, mr


def main():
    a = args()
    out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
    name = f"GEO-body_{a.body}"
    eyes_names = [f"{name}.eye.L", f"{name}.eye.R"]
    for o in list(bpy.data.objects):
        if o.name not in [name] + eyes_names:
            bpy.data.objects.remove(o, do_unlink=True)
    body = bpy.data.objects[name]; eyes = [bpy.data.objects[n] for n in eyes_names]
    scene = bpy.context.scene
    for o in [body] + eyes:
        if o.name not in scene.collection.objects:
            scene.collection.objects.link(o)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(body.evaluated_get(dg))  # bake multires so the neck can bend
    body.modifiers.clear(); body.data = me
    mw = body.matrix_world.copy(); inv = mw.inverted()
    base = [v.co.copy() for v in body.data.vertices]
    eye_base = {}
    for e in eyes:
        w = e.matrix_world.copy(); e.parent = None; e.matrix_world = w; eye_base[e.name] = w
    eye_c = sum((e.matrix_world.translation for e in eyes), Vector()) / 2
    ez = eye_c.z
    pivot = Vector((eye_c.x, eye_c.y + 0.12, ez - 0.115))
    z0, z1 = ez - 0.175, ez - 0.075  # neck blend zone (no rotation below z0, full above z1)

    skin = mat("kulit", (0.80, 0.58, 0.46), 0.55, 0.15); cloth = mat("kaos", (0.35, 0.36, 0.38), 0.9)
    body.data.materials.clear(); body.data.materials.append(skin); body.data.materials.append(cloth)
    for poly in body.data.polygons:
        poly.material_index = 1 if (mw @ poly.center).z < ez - 0.15 else 0
    em, mr = eye_material()
    r_eye = max(e.dimensions.x for e in eyes) / 2
    mr.inputs["From Min"].default_value = -r_eye; mr.inputs["From Max"].default_value = r_eye
    for e in eyes:
        e.data.materials.clear(); e.data.materials.append(em)

    hair = []
    if a.hair == "long":  # simple dark cap + back curtain + two front strands: occludes like long hair
        hm = mat("rambut", (0.03, 0.025, 0.02), 0.45)
        cap = solid("rambut_atas", (eye_c.x, eye_c.y + 0.085, ez + 0.065), (0.100, 0.100, 0.100), sphere=True)
        back = solid("rambut_belakang", (eye_c.x, eye_c.y + 0.10, ez - 0.20), (0.10, 0.025, 0.21))
        strands = [solid(f"rambut_depan{s}", (eye_c.x + s * 0.085, eye_c.y, ez - 0.20), (0.0175, 0.015, 0.20))
                   for s in (-1, 1)]
        hair = [cap, back] + strands
        for h in hair:
            h.data.materials.append(hm)
        bpy.context.view_layer.update()  # matrix_world is stale (identity) until the depsgraph updates
        hair_base = {h.name: h.matrix_world.copy() for h in hair}

    def set_bow(deg):
        for v, b in zip(body.data.vertices, base):
            w = mw @ b
            t = max(0.0, min(1.0, (w.z - z0) / (z1 - z0))); k = t * t * (3 - 2 * t)
            if k > 0:
                w = pivot + (Matrix.Rotation(math.radians(deg * k), 4, "X") @ (w - pivot).to_4d()).to_3d()
            v.co = inv @ w
        body.data.update()
        R = Matrix.Translation(pivot) @ Matrix.Rotation(math.radians(deg), 4, "X") @ Matrix.Translation(-pivot)
        for e in eyes:
            e.matrix_world = R @ eye_base[e.name]
        if hair:  # cap follows the head fully, curtains half (they hang)
            for h in hair:
                f = 1.0 if h is hair[0] else 0.5
                Rh = Matrix.Translation(pivot) @ Matrix.Rotation(math.radians(deg * f), 4, "X") @ Matrix.Translation(-pivot)
                h.matrix_world = Rh @ hair_base[h.name]
        return R @ eye_c

    bpy.ops.mesh.primitive_plane_add(size=20, location=(eye_c.x, 0, 0))
    fm = bpy.data.materials.new("lantai"); fm.use_nodes = True
    ck = fm.node_tree.nodes.new("ShaderNodeTexChecker"); ck.inputs["Scale"].default_value = 33.3
    ck.inputs["Color1"].default_value = (0.55, 0.55, 0.56, 1); ck.inputs["Color2"].default_value = (0.42, 0.42, 0.43, 1)
    fm.node_tree.links.new(ck.outputs["Color"], fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    bpy.context.active_object.data.materials.append(fm)
    bpy.ops.mesh.primitive_plane_add(size=20, location=(eye_c.x, 2.5, 5), rotation=(math.radians(90), 0, 0))
    bpy.context.active_object.data.materials.append(mat("dinding", (0.62, 0.62, 0.62), 0.8))
    for loc, en, rot in [((0.8, -2.0, a.light_z), 70, (55, 0, 20)), ((-1.2, -1.5, a.light_z - 0.6), 25, (60, 0, -35))]:
        bpy.ops.object.light_add(type="AREA", location=(eye_c.x + loc[0], loc[1], loc[2]))
        L = bpy.context.active_object; L.data.energy = en; L.data.size = 2.0
        L.rotation_euler = tuple(math.radians(r) for r in rot)
    scene.world = bpy.data.worlds.new("w"); scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.4

    cd = bpy.data.cameras.new("kam"); cd.lens = a.lens; cd.sensor_fit = "VERTICAL"; cd.sensor_height = a.sensor_height
    cam = bpy.data.objects.new("kam", cd); scene.collection.objects.link(cam); scene.camera = cam
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x, scene.render.resolution_y = a.res, int(a.res * 1.5)
    scene.render.image_settings.file_format = "PNG"

    tag = f"{a.body}_l{int(a.lens)}_d{a.dist:g}_h{a.hair}_s{int(a.sensor_height)}_a{a.aim_drop:g}"
    with open(os.path.join(out, "truth.jsonl"), "a", encoding="utf-8") as log:
        for elev, bow, yaw in parse_grid(a.grid):
            ec = set_bow(bow)
            e, y = math.radians(elev), math.radians(yaw)
            cam.location = ec + Vector((math.sin(y) * math.cos(e), -math.cos(y) * math.cos(e), math.sin(e))) * a.dist
            aim = ec + Vector((0, 0, -a.aim_drop))
            cam.rotation_euler = (aim - cam.location).to_track_quat("-Z", "Y").to_euler()
            f = f"{tag}_e{int(elev):+03d}_b{int(bow):02d}_y{int(yaw):+04d}.png"
            scene.render.filepath = os.path.join(out, f)
            bpy.ops.render.render(write_still=True)
            log.write(json.dumps({"f": f, "variant": tag, "body": a.body, "lens": a.lens, "dist": a.dist,
                                  "hair": a.hair, "aim_drop": a.aim_drop, "sensor_height": a.sensor_height, "light_z": a.light_z, "elev": elev, "bow": bow, "yaw": yaw,
                                  "pitch_true": round(true_pitch(elev, bow, yaw), 3),
                                  "pitch_true_axis": round(true_pitch_axis(elev, bow, yaw, a.dist, a.aim_drop), 3)}) + "\n")
            log.flush()


main()
