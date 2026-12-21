"""Print joint-pivot positions of the CC0 Blender Studio "Human Base Meshes" primitive pieces (female/male realistic).

The bundle has no armature, but each primitive body piece has its origin at the joint it rotates around, so the origins
act as a rig: shoulder joints = arm_upper origins, hip joints = leg_upper origins, plus torso piece bounding widths.
Usage: blender -b --factory-startup human_base_meshes_bundle.blend -P joint_pivots.py -- OUT.json
"""
import bpy, json, sys
from mathutils import Vector

out = sys.argv[sys.argv.index("--") + 1]
res = {}
for sex in ("female", "male"):
    def o(part, side=""):
        for ob in bpy.data.objects:
            n = ob.name.replace("primitve", "primitive")
            is_sex = ("female" in n) if sex == "female" else ("_male" in n and "female" not in n)
            if n.startswith("GEO-" + part) and is_sex and "primitive" in n and "realistic" in n and n.endswith(side):
                return ob
    def bbx(ob):
        xs = [(ob.matrix_world @ Vector(c)).x for c in ob.bound_box]; return max(xs) - min(xs)
    body = bpy.data.objects[f"GEO-body_{sex}_realistic"]
    zs = [(body.matrix_world @ Vector(c)).z for c in body.bound_box]; height = max(zs) - min(zs)
    sh = abs(o("arm_upper", ".L").matrix_world.translation.x - o("arm_upper", ".R").matrix_world.translation.x)
    hp = abs(o("leg_upper", ".L").matrix_world.translation.x - o("leg_upper", ".R").matrix_world.translation.x)
    res[sex] = {"height_m": round(height, 4), "shoulder_joints_m": round(sh, 4), "hip_joints_m": round(hp, 4),
                "chest_width_m": round(bbx(o("chest")), 4), "pelvis_width_m": round(bbx(o("pelvis")), 4)}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res))
