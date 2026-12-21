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
    p.add_argument("--scene", default="studio", choices=["studio", "room"],
                   help="studio: grey backdrop + checker floor (kal1-kal4); room: walls, door, shelf, windows, table")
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
    if a.scene == "room":
        # Structured room: straight vertical and horizontal edges (door, shelf, windows, baseboards, table) so that
        # a single-image camera calibrator (GeoCalib) has the cues it uses in real photos. Subject faces -Y; nothing
        # is placed on the camera side (y < -0.5) except the side walls at x = +-1.9 (inside a 24-35 mm portrait frame).
        X = eye_c.x
        wood, frame = mat("kayu", (0.36, 0.24, 0.15), 0.6), mat("kusen", (0.92, 0.92, 0.9), 0.4)
        side = mat("dinding_samping", (0.70, 0.66, 0.60), 0.85)
        for sx in (-1.9, 1.9):
            w = solid(f"dinding_{sx:+.0f}", (X + sx, -0.75, 2.5), (0.05, 3.25, 2.5)); w.data.materials.append(side)
            b = solid(f"plint_{sx:+.0f}", (X + sx - 0.06 * (1 if sx > 0 else -1), -0.75, 0.06), (0.02, 3.25, 0.06))
            b.data.materials.append(frame)
            for wy in (-1.8, 0.6):  # window frames on the side walls
                for dz, hz, dy, hy in ((0.9, 0.03, 0, 0.6), (2.1, 0.03, 0, 0.6), (1.5, 0.6, -0.6, 0.03),
                                       (1.5, 0.6, 0.6, 0.03), (1.5, 0.6, 0, 0.02)):
                    o = solid("jendela", (X + sx - 0.06 * (1 if sx > 0 else -1), wy + dy, dz), (0.03, hy, hz))
                    o.data.materials.append(frame)
        pb = solid("plint_belakang", (X, 2.44, 0.06), (1.9, 0.02, 0.06)); pb.data.materials.append(frame)
        for dx, hx, dz, hz in ((0.75, 0.05, 1.05, 1.05), (1.55, 0.05, 1.05, 1.05), (1.15, 0.45, 2.12, 0.05)):  # door
            o = solid("pintu", (X + dx, 2.42, dz), (hx, 0.05, hz)); o.data.materials.append(frame)
        dp = solid("daun_pintu", (X + 1.15, 2.46, 1.03), (0.35, 0.02, 1.03)); dp.data.materials.append(wood)
        for dx in (-1.6, -0.7):  # bookshelf sides
            o = solid("rak", (X + dx, 2.2, 1.0), (0.03, 0.2, 1.0)); o.data.materials.append(wood)
        for dz in (0.02, 0.5, 1.0, 1.5, 1.98):  # shelves
            o = solid("rak", (X - 1.15, 2.2, dz), (0.45, 0.2, 0.02)); o.data.materials.append(wood)
        for k, dz in enumerate((0.26, 0.76, 1.26)):  # books: vertical blocks
            for j in range(6):
                o = solid("buku", (X - 1.5 + 0.13 * j + 0.04 * k, 2.25, dz), (0.04, 0.12, 0.2 + 0.02 * ((j + k) % 3)))
                o.data.materials.append(mat(f"buku{k}{j}", (0.2 + 0.12 * j % 0.6, 0.25 + 0.1 * k, 0.35), 0.7))
        for dx, hx, dz, hz in ((-0.3, 0.45, 1.95, 0.02), (-0.3, 0.45, 1.25, 0.02), (-0.75, 0.02, 1.6, 0.36),
                               (0.15, 0.02, 1.6, 0.36)):  # picture frame on the back wall
            o = solid("bingkai", (X + dx, 2.45, dz), (hx, 0.02, hz)); o.data.materials.append(wood)
        t = solid("meja", (X + 0.95, 0.9, 0.74), (0.4, 0.3, 0.02)); t.data.materials.append(wood)
        for lx in (0.6, 1.3):
            for ly in (0.65, 1.15):
                o = solid("kaki_meja", (X + lx, ly, 0.36), (0.025, 0.025, 0.36)); o.data.materials.append(wood)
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
                                  "hair": a.hair, "aim_drop": a.aim_drop, "sensor_height": a.sensor_height, "light_z": a.light_z, "scene": a.scene, "elev": elev, "bow": bow, "yaw": yaw,
                                  "pitch_true": round(true_pitch(elev, bow, yaw), 3),
                                  "pitch_true_axis": round(true_pitch_axis(elev, bow, yaw, a.dist, a.aim_drop), 3)}) + "\n")
            log.flush()


main()
