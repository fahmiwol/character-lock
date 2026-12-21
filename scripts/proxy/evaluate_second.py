"""Pre-registered round kal4: second estimators (OpenVINO head pose, GeoCalib camera tilt).

freeze:   python scripts/proxy/evaluate_second.py freeze <tune dirs...> --out BEKU-OV.json [--exclude V ...]
evaluate: python scripts/proxy/evaluate_second.py evaluate <test dirs...> --frozen BEKU-OV.json --out EVALUASI.json

Reads <dir>/measured2.jsonl (measure_second.py) and, for the MediaPipe comparison, <dir>/measured.jsonl.
Criteria follow the round's PRA-DAFTAR.md with amendment A1 (independent audit, before the test set was read):
YuNet crops only for the primary criteria, frontal rows out of O2, n < 5 = not assessable, the OpenVINO truth
(axis or ray, both relative) chosen on the tune set, and hard guards against missing files and tune/test overlap.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from character_lock import proxycal as pc  # noqa: E402

HIGH_ELEVS = (35.0, 40.0, 45.0)
MAX_ELEV = 45.0
MIN_N = 5
TRUTHS = ("pitch_true_axis", "pitch_true")  # relative lens-axis truth, relative eye->camera ray truth


class GuardError(RuntimeError):
    pass


def load(dirs, name, required=True):
    rows = []
    for d in dirs:
        p = os.path.join(d, name)
        if not os.path.exists(p):
            if required:
                raise GuardError(f"missing {p}")
            continue
        got = [json.loads(l) for l in open(p, encoding="utf-8")]
        if required:
            truth, _ = pc.dedupe_last([json.loads(l) for l in open(os.path.join(d, "truth.jsonl"), encoding="utf-8")])
            if len(got) != len(truth):
                raise GuardError(f"{p}: {len(got)} rows, truth has {len(truth)} (unreadable or missing renders)")
        rows += got
    return rows


def flat(r):
    return r["yaw"] == 0 and r["bow"] == 0 and r["elev"] <= MAX_ELEV


def frontal(r):
    return r["elev"] == 0 and r["bow"] == 0 and r["yaw"] == 0


def yunet(r):
    return r.get("crop_src") == "yunet" and r.get("ov_pitch") is not None


def stats(v):
    a = np.asarray(v, float)
    if len(a) == 0:
        return {"n": 0}
    return {"n": int(len(a)), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "mae": float(np.abs(a).mean()), "max_abs": float(np.abs(a).max())}


def verdict(ok, n, min_n=MIN_N):
    return "TIDAK BISA DINILAI" if n < min_n else ("LULUS" if ok else "GAGAL")


def ov_residuals(rows, fit, truth, keep):
    """Residuals of the frozen line on relative readings, frontal rows excluded (their residual is fixed at -b/a)."""
    a, b = fit["slope"], fit["intercept"]
    if abs(a) < 1e-6:
        raise GuardError("frozen slope ~0")
    base = {r["variant"]: (r["ov_pitch"], r[truth]) for r in rows if frontal(r) and keep(r)}
    out = []
    for r in rows:
        if frontal(r) or not flat(r) or not keep(r) or r["variant"] not in base:
            continue
        out.append((r, (r["ov_pitch"] - base[r["variant"]][0] - b) / a - (r[truth] - base[r["variant"]][1])))
    return out, sorted({r["variant"] for r in rows} - set(base))


def freeze(dirs, out, exclude, expect_n=10):
    rows = load(dirs, "measured2.jsonl")
    variants = sorted({r["variant"] for r in rows})
    if set(variants) & set(exclude):
        raise GuardError(f"held-out variants in the tune set: {sorted(set(variants) & set(exclude))}")
    if expect_n and len(variants) != expect_n:
        raise GuardError(f"expected {expect_n} tune variants, got {len(variants)}")
    fits = {}
    for truth in TRUTHS:
        pairs = pc.relative_pairs([r for r in rows if yunet(r)], truth=truth, where=flat, reading="ov_pitch")
        pairs = [(t, m) for t, m in pairs if not (t == 0 and m == 0)]  # drop the frontal anchors themselves
        fits[truth] = pc.fit_slope([t for t, _ in pairs], [m for _, m in pairs])
    # residual sd in truth degrees (resid_sd / |slope|) so fits with different slopes compare fairly
    primary = min(TRUTHS, key=lambda k: fits[k]["resid_sd"] / max(abs(fits[k]["slope"]), 1e-6))
    cam = [r for r in rows if r["yaw"] == 0 and r["bow"] == 0 and r.get("gc_pitch") is not None]
    sign = pc.best_sign([r["gc_pitch"] for r in cam], [r["cam_tilt_true"] for r in cam])
    _, no_base = ov_residuals(rows, fits[primary], primary, yunet)
    rec = {"ov_fits": fits, "ov_truth_primary": primary, "gc_sign": sign,
           "gc_tune_error": stats([sign * r["gc_pitch"] - r["cam_tilt_true"] for r in cam]),
           "tune_variants": variants, "tune_variants_without_frontal_yunet": no_base, "n_tune_renders": len(rows)}
    json.dump(rec, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(rec, indent=1))
    return rec


def evaluate(dirs, frozen, out, expect_n=8):
    fz = json.load(open(frozen, encoding="utf-8"))
    truth, s = fz["ov_truth_primary"], fz["gc_sign"]
    fit = fz["ov_fits"][truth]
    rows = load(dirs, "measured2.jsonl")
    variants = sorted({r["variant"] for r in rows})
    if set(variants) & set(fz["tune_variants"]):
        raise GuardError(f"test variants overlap the tune set: {sorted(set(variants) & set(fz['tune_variants']))}")
    if expect_n and len(variants) != expect_n:
        raise GuardError(f"expected {expect_n} test variants, got {len(variants)}")
    mp_rows = load(dirs, "measured.jsonl", required=False)
    mp = {r["f"]: r for r in mp_rows}
    res = {"frozen": fz, "test_variants": variants, "n_test_renders": len(rows)}

    # O1 coverage at high elevation, long hair: YuNet crops primary; pose crops descriptive
    hi = [r for r in rows if r["yaw"] == 0 and r["bow"] == 0 and r.get("hair") == "long" and r["elev"] in HIGH_ELEVS]
    n, k = len(hi), sum(yunet(r) for r in hi)
    res["O1"] = {"n": n, "yunet_read": k, "rate": k / n if n else None, "cp95": pc.clopper_pearson(k, n) if n else None,
                 "pose_crop_read": sum(r.get("crop_src") == "pose" and r.get("ov_pitch") is not None for r in hi),
                 "mediapipe_read": (sum((mp.get(r["f"]) or {}).get("pitch_raw") is not None for r in hi)
                                    if all(r["f"] in mp for r in hi) else "unknown (measured.jsonl incomplete)"),
                 "by_elev": {str(e): [sum(yunet(r) for r in hi if r["elev"] == e), sum(1 for r in hi if r["elev"] == e)]
                             for e in HIGH_ELEVS}}
    res["O1"]["verdict"] = verdict(n and k / n >= 0.80, n, 1)

    # O2 frozen line, YuNet crops; O3 all crops by source
    pairs, no_base = ov_residuals(rows, fit, truth, yunet)
    o2 = stats([e for _, e in pairs])
    o2["verdict"] = verdict(o2["n"] and abs(o2["mean"]) <= 2.0 and o2["sd"] <= 3.0, o2["n"])
    o2["excluded_no_frontal_yunet"] = no_base
    res["O2"] = o2
    allc, _ = ov_residuals(rows, fit, truth, lambda r: r.get("ov_pitch") is not None)
    res["O3"] = {}
    for src in sorted({r["crop_src"] for r, _ in allc}):
        st = stats([e for r, e in allc if r["crop_src"] == src])
        st["usable_for_gate"] = bool(st["n"] >= MIN_N and st["sd"] <= 4.0)
        res["O3"][src] = st

    # G1 GeoCalib absolute camera tilt, G2 bow independence
    cam = [r for r in rows if r["yaw"] == 0 and r["bow"] == 0 and r.get("gc_pitch") is not None]
    err = [s * r["gc_pitch"] - r["cam_tilt_true"] for r in cam]
    g1 = stats(err)
    within = sum(abs(e) <= 5.0 for e in err)
    g1.update({"within5": within, "within5_rate": within / len(err) if err else None})
    g1["verdict"] = verdict(err and g1["mae"] <= 3.0 and within / len(err) >= 0.80, len(err))
    res["G1"] = g1
    if g1["verdict"] == "LULUS":
        flat_gc = {(r["variant"], r["elev"]): r["gc_pitch"] for r in cam}
        d = [abs(r["gc_pitch"] - flat_gc[(r["variant"], r["elev"])]) for r in rows
             if r["yaw"] == 0 and r["bow"] > 0 and r.get("gc_pitch") is not None and (r["variant"], r["elev"]) in flat_gc]
        kk = sum(x <= 2.0 for x in d)
        res["G2"] = {"n_pairs": len(d), "within2": kk, "rate": kk / len(d) if d else None,
                     "verdict": verdict(d and kk / len(d) >= 0.80, len(d))}
    else:
        res["G2"] = {"verdict": "TIDAK DINILAI", "reason": "G1 tidak lulus (pra-daftar: G2 hanya bila G1 lulus)"}
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["freeze", "evaluate"])
    p.add_argument("dirs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--frozen")
    p.add_argument("--exclude", nargs="*", default=[], help="held-out variant tags that must not be in the tune set")
    p.add_argument("--expect-variants", type=int, default=None)
    a = p.parse_args()
    if a.mode == "freeze":
        freeze(a.dirs, a.out, a.exclude, a.expect_variants if a.expect_variants is not None else 10)
    else:
        if not a.frozen:
            p.error("evaluate needs --frozen")
        evaluate(a.dirs, a.frozen, a.out, a.expect_variants if a.expect_variants is not None else 8)


if __name__ == "__main__":
    main()
