"""character-lock CLI.

  python -m character_lock.cli lock    --root R --out kunci.json --file PATH:ROLE[:noface] ... --id ID --by NAME
  python -m character_lock.cli verify  --root R --manifest kunci.json
  python -m character_lock.cli build   --root R --manifest kunci.json --gallery g.npz [--drift DIR] [--report cal.json]
  python -m character_lock.cli score   --gallery g.npz --threshold 0.65 TARGET...
  python -m character_lock.cli video   --gallery g.npz [--cast husband=h.npz ...] CLIP.mp4...   (defaults calibrated, see video.py)
Exit code of `score` is 1 when any image fails, so it can block a pipeline.
"""
import argparse
import json
import sys

import numpy as np

from . import calibrate, lock


def cmd_lock(a):
    entries = []
    for spec in a.file:
        parts = spec.split(":")
        # allow Windows drive letters: rejoin if the 2nd part is a path continuation
        if len(parts) > 2 and len(parts[0]) == 1:
            parts = [parts[0] + ":" + parts[1]] + parts[2:]
        entries.append({"path": parts[0], "role": parts[1] if len(parts) > 1 else "",
                        "face_gallery": not (len(parts) > 2 and parts[2] == "noface")})
    m = lock.create(a.root, entries, a.id, a.version, a.by)
    json.dump(m, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"locked {len(entries)} files -> {a.out}")


def cmd_verify(a):
    probs = lock.verify(a.root, lock.load(a.manifest))
    print("OK" if not probs else "\n".join(probs))
    return 1 if probs else 0


def cmd_build(a):
    from .face import FaceEmbedder, list_images, read_image
    import os
    m = lock.load(a.manifest)
    probs = lock.verify(a.root, m)
    if probs:
        print("LOCK BROKEN:", probs); return 2
    fe = FaceEmbedder(); gal, src = [], []
    for f in m["files"]:
        if f.get("face_gallery", True):
            for e in fe.faces(read_image(os.path.join(a.root, f["path"]))):
                gal.append(e); src.append(f["path"])
    G = np.array(gal)
    pos = calibrate.leave_one_out(G)
    neg = []
    if a.drift:
        for p in list_images(a.drift):
            s = calibrate.score(fe.faces(read_image(p)), G)
            if s:
                neg.append(s["centroid_cos"])
    pick = calibrate.pick_threshold(pos, neg) if neg else None
    np.savez(a.gallery, gallery=G, centroid=calibrate.centroid(G), source=np.array(src))
    rep = {"gallery_faces": len(G),
           "true_faces_leave_one_out": {"min": round(float(pos.min()), 4), "median": round(float(np.median(pos)), 4)},
           "known_wrong": {"n": len(neg), "median": round(float(np.median(neg)), 4) if neg else None,
                           "max": round(float(max(neg)), 4) if neg else None},
           "suggested_threshold": None if not pick else {"centroid_cos": round(pick[0], 3), "accept": pick[1], "reject": pick[2]}}
    print(json.dumps(rep, indent=2))
    if a.report:
        json.dump(rep, open(a.report, "w", encoding="utf-8"), indent=2)
    return 0


def cmd_score(a):
    from .face import FaceEmbedder, list_images, read_image
    d = np.load(a.gallery); G = d["gallery"]; fe = FaceEmbedder(); bad = 0
    for t in a.target:
        for p in list_images(t):
            s = calibrate.score(fe.faces(read_image(p)), G)
            ok = bool(s and s["centroid_cos"] >= a.threshold)
            bad += not ok
            print(json.dumps({"file": p, **(s or {"centroid_cos": None}), "pass": ok}))
    return 1 if bad else 0


def cmd_video(a):
    from .calibrate import centroid
    from .face import FaceEmbedder
    from .track import assign_cast, build_tracks, character_series
    from .video import detect_clip, judge_series
    G = np.load(a.gallery)["gallery"]; fe = FaceEmbedder(); bad = 0
    cast = {"target": centroid(G)}
    for spec in a.cast or []:
        name, path = spec.split("=", 1); cast[name] = centroid(np.load(path)["gallery"])
    for p in a.target:
        dets = detect_clip(p, G, fe, a.fps)
        tracks = build_tracks(dets)
        if len(cast) > 1:
            keep = set(assign_cast(tracks, cast, "target"))
            series = [None] * len(dets)
            for tr in tracks:
                if tr.id in keep:
                    for i, _, _, _, s in tr.samples:
                        series[i] = s if series[i] is None else max(series[i], s)
        else:
            series, keep = character_series(dets, tracks, a.id_level, len(dets))
        v = judge_series(series, a.threshold, a.low, a.max_low_run, p10_min=a.p10)
        bad += not v["pass"]
        print(json.dumps({"file": p, "tracks": len(tracks), "character_tracks": len(keep), **v}))
    return 1 if bad else 0


def cmd_marks(a):
    import os
    from .face import list_images, read_image
    from .marks import DEFAULT_RULES, Pose, judge, measure
    rules = json.load(open(a.rules, encoding="utf-8")) if a.rules else DEFAULT_RULES
    pose = Pose(a.pose or os.path.join(os.environ.get("CHARACTER_LOCK_MODELS", "models"), "pose_landmarker_full.task"))
    bad = 0
    for p in [x for t in a.target for x in list_images(t)]:
        img = read_image(p); kp = pose.keypoints(img)
        if kp is None:
            print(json.dumps({"file": p, "pass": None, "reason": "no body pose found"})); continue
        st = measure(img, kp); v = judge(st, rules); bad += not v["pass"]
        print(json.dumps({"file": p, **v, "zones": st}))
    return 1 if bad else 0


def cmd_coverage(a):
    from .calibrate import centroid
    from .face import FaceEmbedder, list_images, read_image
    from .view import angles, cell, coverage
    fe = FaceEmbedder(); c = centroid(np.load(a.gallery)["gallery"]) if a.gallery else None
    cells, rows = [], []
    for p in [x for t in a.target for x in list_images(t)]:
        for d in fe.detect_full(read_image(p)):
            s = float(d["emb"] @ c) if c is not None else None
            if s is not None and s < a.min_score:
                continue                      # other people
            y, pt = angles(d["lm"]); cells.append(cell(y, pt))
            rows.append({"file": p, "yaw_index": round(y, 2), "pitch_index": round(pt, 2), "cell": cells[-1], "score": s})
    grid, gaps = coverage(cells, a.min_per_cell)
    print(json.dumps({"faces": len(cells), "grid": grid, "gaps": gaps, "rows": rows} if a.rows else {"faces": len(cells), "grid": grid, "gaps": gaps}, indent=1))
    return 0


def cmd_pose(a):
    """Angle cell (atas/datar/bawah) per image from 3D head pose, relative to the character's frontal references."""
    import os
    from .face import list_images, read_image
    from .headpose import UP_BAND_CALIBRATED, UP_BAND_MPC, YUNET_MODEL, CropHeadPose, HeadPose, hybrid_pitch, pose_cell
    lm = os.path.join(a.models, "face_landmarker.task")
    full = HeadPose(lm)
    crop = CropHeadPose(lm, os.path.join(a.models, YUNET_MODEL)) if a.reader == "hybrid" else None
    front = [read_image(p) for t in a.frontal for p in list_images(t)]
    fr = [full.poses(i) for i in front]
    base = {"full": float(np.median([p[0][0] for p in fr if len(p) == 1])) if any(len(p) == 1 for p in fr) else None}
    if crop is not None:
        cr = [c[0][0] for c in (crop.poses(i) for i in front) if c]
        base["mpc"] = float(np.median(cr)) if cr else None
    bands = {"full": a.band_up if a.band_up is not None else UP_BAND_CALIBRATED,
             "mpc": a.band_up_mpc if a.band_up_mpc is not None else UP_BAND_MPC}
    print(json.dumps({"reader": a.reader, "frontal_images": len(front), "baseline": base, "band_up": bands}))
    for p in [x for t in a.target for x in list_images(t)]:
        img = read_image(p)
        if a.reader == "hybrid":
            pitch, src = hybrid_pitch(img, full, crop)
        else:
            q = full.poses(img)
            pitch, src = (q[0][0], "full") if len(q) == 1 else (None, None)
        rel, cell, edge = pose_cell(pitch, src, base, bands)
        print(json.dumps({"file": p, "source": src, "pitch": None if pitch is None else round(pitch, 2),
                          "rel": None if rel is None else round(rel, 2), "cell": cell or "TIDAK BISA DINILAI",
                          "tepi": edge}))
    return 0


def _body(a, img):
    import os
    from .marks import Pose
    pose = Pose(a.pose or os.path.join(os.environ.get("CHARACTER_LOCK_MODELS", "models"), "pose_landmarker_full.task"),
                segmentation=True)
    return pose.body(img)


def cmd_reshape_slim(a):
    """Slim arms/hips/legs with a monotone remap; refuses (exit 1) if the map folds or touches the head rows."""
    import cv2
    import numpy as np
    from .face import read_image
    from .reshape import apply_map, is_monotone, slim_map
    img = read_image(a.image)
    got = _body(a, img)
    if got is None:
        print(json.dumps({"error": "no body pose found"})); return 2
    kp, mask = got
    try:
        src_x, info = slim_map(img.shape, kp, mask, k_arm=a.arm, k_hip=a.hip, k_leg=a.leg, k_shoulder=a.shoulder)
    except ValueError as e:
        print(json.dumps({"error": str(e)})); return 2
    rep = {"image": a.image, "out": a.out, "k_arm": a.arm, "k_hip": a.hip, "k_leg": a.leg, "k_shoulder": a.shoulder, **info,
           "monotone": is_monotone(src_x)}
    if not rep["monotone"]:
        rep["error"] = "map folds: lower the strengths"
        print(json.dumps(rep)); return 1
    out = apply_map(img, src_x)
    rep["head_rows_changed_px"] = int((out[:info["face_rows"]] != img[:info["face_rows"]]).any(axis=2).sum())
    rep["changed_px"] = int((out != img).any(axis=2).sum())
    if rep["head_rows_changed_px"]:
        rep["error"] = "head rows changed"
        print(json.dumps(rep)); return 1
    cv2.imwrite(a.out, out)
    if not np.array_equal(read_image(a.out), out):
        rep["error"] = "written file does not read back identical"; print(json.dumps(rep)); return 1
    with open(a.out + ".reshape.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep)); return 0


def cmd_body_zone(a):
    """Waist-to-calf zone mask (arms excluded) for a generative body edit; feed it to patch-crop --mask."""
    import cv2
    from .face import read_image
    from .reshape import body_zone
    img = read_image(a.image)
    got = _body(a, img)
    if got is None:
        print(json.dumps({"error": "no body pose found"})); return 2
    kp, mask = got
    z = body_zone(img.shape, kp, mask, top=a.top, arm_band=a.arm_band)
    cv2.imwrite(a.out, z)
    rows = z.any(axis=1).nonzero()[0]
    print(json.dumps({"out": a.out, "rows": [int(rows.min()), int(rows.max())] if len(rows) else None,
                      "px": int((z > 0).sum())})); return 0


def cmd_anatomy(a):
    """Silhouette width ratios + vertical proportions; with --bands, a pass/edge/fail/unmeasurable verdict (exit 1 on fail or unmeasurable)."""
    import os
    from .anatomy import judge, measure
    from .face import read_image
    from .marks import Pose
    pose = Pose(a.pose or os.path.join(os.environ.get("CHARACTER_LOCK_MODELS", "models"), "pose_landmarker_full.task"),
                segmentation=True)
    bands = {k: v for k, v in json.load(open(a.bands, encoding="utf-8")).items() if not k.startswith("_")} if a.bands else None
    worst = 0
    for p in a.images:
        got = pose.body(read_image(p))
        if got is None:
            print(json.dumps({"file": p, "verdict": "unmeasurable", "reason": "no body pose found"}))
            worst = max(worst, 1 if bands is not None else 0); continue
        kp, mask = got
        rep = {"file": p, **measure(mask, kp)}
        if bands is not None:
            rep.update(judge(rep, bands))
            worst = max(worst, 0 if rep["verdict"] in ("pass", "edge") else 1)   # fail-closed: fail and unmeasurable
        print(json.dumps(rep))
    return worst


def cmd_patch_crop(a):
    """Step 1 of a local fix: crop + zone mask + spec for an external image editor."""
    import os
    import cv2
    from .face import read_image
    from .patch import crop, sternum_box, zone_mask
    img = read_image(a.image)
    if a.mask:
        m = cv2.imread(a.mask, cv2.IMREAD_GRAYSCALE)
    else:
        if a.box:
            box = [int(v) for v in a.box.split(",")]
        else:
            from .marks import Pose
            pose = Pose(a.pose or os.path.join(os.environ.get("CHARACTER_LOCK_MODELS", "models"), "pose_landmarker_full.task"))
            kp = pose.keypoints(img)
            if kp is None:
                print(json.dumps({"error": "no body pose found; pass --box or --mask"})); return 2
            geo = {k: v for k, v in {"half_width": a.half_width, "top": a.top, "bottom": a.bottom}.items() if v is not None}
            box = list(sternum_box(kp, img.shape, **geo))
        m = zone_mask(img.shape, box, a.shape)
    asp = tuple(int(v) for v in a.aspect.split(":"))
    c, cm, spec = crop(img, m, aspect=asp, target_long=a.target, pad=a.pad, feather_px=a.feather, skin_only=a.skin_only)
    os.makedirs(a.out, exist_ok=True)
    cv2.imwrite(os.path.join(a.out, "crop.png"), c); cv2.imwrite(os.path.join(a.out, "crop_mask.png"), cm)
    cv2.imwrite(os.path.join(a.out, "zone_mask.png"), m)
    guide = c.copy(); cnt, _ = cv2.findContours((cm > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(guide, cnt, -1, (0, 0, 255), max(2, c.shape[1] // 300))
    cv2.imwrite(os.path.join(a.out, "guide.png"), guide)
    public = {k: v for k, v in spec.items() if not k.startswith("_")}
    public["base_image"] = os.path.abspath(a.image)
    json.dump(public, open(os.path.join(a.out, "spec.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(public))
    return 0


def cmd_patch_stitch(a):
    """Step 3 of a local fix: stitch the edited crop back; refuses another base; proves the outside is unchanged."""
    import os
    import cv2
    from .face import read_image
    from .patch import ink, rebuild_spec, stitch, verify
    d = os.path.dirname(os.path.abspath(a.spec))
    public = json.load(open(a.spec, encoding="utf-8"))
    base = read_image(a.base or public["base_image"])
    m = cv2.imread(os.path.join(d, "zone_mask.png"), cv2.IMREAD_GRAYSCALE)
    spec = rebuild_spec(base, m, public)
    edited = read_image(a.edited)
    match = None
    if a.strength == "match":
        from .patch import ink_match
        match = ink_match(base, edited, spec, colour_match=not a.no_colour_match); strength = match["strength"]
    else:
        strength = float(a.strength)
    out = stitch(base, edited, spec, colour_match=not a.no_colour_match, mode=a.mode, strength=strength, heal=a.heal, heal_sigma=a.heal_sigma)
    rep_mode = a.mode
    rep = verify(base, out, spec); rep["mode"] = rep_mode; rep["strength"] = strength; rep["ink_match"] = match; rep["heal"] = a.heal; rep["heal_sigma"] = a.heal_sigma if a.heal else None
    rep["ink_before"] = ink(base, spec["_effective"]); rep["ink_after"] = ink(out, spec["_effective"])
    rep["edited"] = os.path.abspath(a.edited); rep["out"] = os.path.abspath(a.out)
    cv2.imwrite(a.out, out)
    if read_image(a.out).tobytes() != out.tobytes():
        rep["error"] = "written file does not read back identical"
    json.dump(rep, open(os.path.splitext(a.out)[0] + ".patch.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps(rep))
    return 0 if rep["outside_changed_px"] == 0 and "error" not in rep else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="character-lock"); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lock"); p.add_argument("--root", required=True); p.add_argument("--out", required=True)
    p.add_argument("--file", action="append", required=True); p.add_argument("--id", required=True)
    p.add_argument("--version", default="1.0.0"); p.add_argument("--by", required=True)
    p = sub.add_parser("verify"); p.add_argument("--root", required=True); p.add_argument("--manifest", required=True)
    p = sub.add_parser("build"); p.add_argument("--root", required=True); p.add_argument("--manifest", required=True)
    p.add_argument("--gallery", required=True); p.add_argument("--drift"); p.add_argument("--report")
    p = sub.add_parser("score"); p.add_argument("--gallery", required=True); p.add_argument("--threshold", type=float, required=True)
    p.add_argument("target", nargs="+")
    p = sub.add_parser("video", help="identity gate for a clip (per-person tracks)")
    p.add_argument("--gallery", required=True); p.add_argument("--threshold", type=float, default=0.55, help="median")
    p.add_argument("--p10", type=float, default=0.45); p.add_argument("--low", type=float, default=0.45)
    p.add_argument("--max-low-run", type=int, default=3); p.add_argument("--fps", type=float, default=4.0)
    p.add_argument("--cast", action="append", help="name=gallery.npz of another person in the scene (recommended)")
    p.add_argument("--id-level", type=float, default=0.44, help="without --cast: track median needed to count as the character")
    p.add_argument("target", nargs="+")
    p = sub.add_parser("marks", help="tattoo/mark gate v0 per visible arm zone")
    p.add_argument("--rules", help="JSON rules (default: calibrated DEFAULT_RULES)"); p.add_argument("--pose")
    p.add_argument("target", nargs="+")
    p = sub.add_parser("coverage", help="view-sphere coverage (yaw/pitch cells) of a reference or output set")
    p.add_argument("--gallery", help="score faces against it and drop other people"); p.add_argument("--min-score", type=float, default=0.3)
    p.add_argument("--min-per-cell", type=int, default=3); p.add_argument("--rows", action="store_true")
    p.add_argument("target", nargs="+")
    p = sub.add_parser("pose", help="angle cell (atas/datar/bawah) from 3D head pose vs the frontal references")
    p.add_argument("--models", required=True, help="folder with face_landmarker.task (+ YuNet for --reader hybrid)")
    p.add_argument("--frontal", nargs="+", required=True, help="frontal T0 references (baseline per reader)")
    p.add_argument("--reader", choices=["full", "hybrid"], default="full",
                   help="full = calibrated full-image reading (default); hybrid = full, else YuNet crop (amendment kal7)")
    p.add_argument("--band-up", type=float); p.add_argument("--band-up-mpc", type=float)
    p.add_argument("target", nargs="+")
    p = sub.add_parser("patch-crop", help="local fix step 1: crop a body zone for an external image editor")
    p.add_argument("--image", required=True); p.add_argument("--out", required=True)
    p.add_argument("--box", help="x0,y0,x1,y1 in pixels"); p.add_argument("--mask", help="zone mask PNG (white = zone)")
    p.add_argument("--pose", help="pose_landmarker task file (zone from keypoints when no --box/--mask)")
    p.add_argument("--shape", choices=["rect", "triangle", "kite"], default="rect")
    p.add_argument("--aspect", default="1:1", help="aspect the editor outputs: 1:1, 2:3 or 3:2")
    p.add_argument("--target", type=int, default=1024); p.add_argument("--pad", type=float, default=0.25)
    p.add_argument("--feather", type=int)
    p.add_argument("--skin-only", action="store_true", help="edit visible skin only; fabric/hair stay byte-identical")
    p.add_argument("--top", type=float); p.add_argument("--bottom", type=float); p.add_argument("--half-width", type=float)
    p = sub.add_parser("patch-stitch", help="local fix step 3: stitch the edited crop back, outside the zone untouched")
    p.add_argument("--spec", required=True); p.add_argument("--edited", required=True); p.add_argument("--out", required=True)
    p.add_argument("--base", help="default: base_image recorded in the spec"); p.add_argument("--no-colour-match", action="store_true")
    p.add_argument("--mode", choices=["replace", "add-ink"], default="replace", help="add-ink: only darkening is taken")
    p.add_argument("--strength", default="1", help="scale of the change, or 'match' = fade new ink to the old ink level")
    p.add_argument("--heal", action="store_true", help="new ink takes the colour of the existing ink and a slight blur")
    p.add_argument("--heal-sigma", type=float, default=0.5)
    p = sub.add_parser("reshape-slim", help="slim arms/hips/legs with a monotone remap (face rows untouched)")
    p.add_argument("--image", required=True); p.add_argument("--out", required=True); p.add_argument("--pose")
    p.add_argument("--arm", type=float, default=0.86, help="remaining fraction of the arm's outer half-width")
    p.add_argument("--hip", type=float, default=0.93); p.add_argument("--leg", type=float, default=1.0)
    p.add_argument("--shoulder", type=float, default=1.0, help="narrow the shoulder line toward the centre")
    p = sub.add_parser("body-zone", help="waist-to-calf zone mask with arms excluded, for patch-crop --mask")
    p.add_argument("--image", required=True); p.add_argument("--out", required=True); p.add_argument("--pose")
    p.add_argument("--top", type=float, default=0.38); p.add_argument("--arm-band", type=float, default=0.035)
    p = sub.add_parser("anatomy", help="body width ratios + vertical proportions, optional frozen bands verdict")
    p.add_argument("images", nargs="+"); p.add_argument("--bands", help="JSON: name -> {pass: [lo, hi], edge: m}")
    p.add_argument("--pose")
    a = ap.parse_args(argv)
    return {"anatomy": cmd_anatomy, "reshape-slim": cmd_reshape_slim, "body-zone": cmd_body_zone, "lock": cmd_lock, "verify": cmd_verify, "build": cmd_build, "score": cmd_score, "video": cmd_video, "marks": cmd_marks, "coverage": cmd_coverage, "pose": cmd_pose, "patch-crop": cmd_patch_crop, "patch-stitch": cmd_patch_stitch}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
