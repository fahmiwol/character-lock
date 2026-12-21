"""Pre-registered round kal6: MediaPipe on a YuNet crop (measure_mp_crop.py), relative RAY truth.

freeze:   python scripts/proxy/evaluate_mpc.py freeze <tune dirs...> --out BEKU-MPC.json --exclude <held-out tags>
evaluate: python scripts/proxy/evaluate_mpc.py evaluate <test dirs...> --frozen BEKU-MPC.json --out EVALUASI.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_second as es  # noqa: E402  (load guards, stats, verdict)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from character_lock import proxycal as pc  # noqa: E402

FILE = "measured_mpc.jsonl"
TRUTH = "pitch_true"
READ = "mpc_pitch"
HIGH = (35.0, 40.0, 45.0)


def read(r):
    return r.get(READ) is not None


def residuals(rows, fit, where):
    a, b = fit["slope"], fit["intercept"]
    if abs(a) < 1e-6:
        raise es.GuardError("frozen slope ~0")
    base = {r["variant"]: (r[READ], r[TRUTH]) for r in rows if es.frontal(r) and read(r)}
    out = [(r, (r[READ] - base[r["variant"]][0] - b) / a - (r[TRUTH] - base[r["variant"]][1]))
           for r in rows if not es.frontal(r) and read(r) and r["variant"] in base and where(r)]
    return out, sorted({r["variant"] for r in rows} - set(base))


def freeze(dirs, out, exclude, expect_n):
    rows = es.load(dirs, FILE)
    variants = sorted({r["variant"] for r in rows})
    if set(variants) & set(exclude):
        raise es.GuardError(f"held-out variants in the tune set: {sorted(set(variants) & set(exclude))}")
    if expect_n and len(variants) != expect_n:
        raise es.GuardError(f"expected {expect_n} tune variants, got {len(variants)}")
    pairs = [(t, m) for t, m in pc.relative_pairs([r for r in rows if read(r)], truth=TRUTH, where=es.flat, reading=READ)
             if not (t == 0 and m == 0)]
    fit = pc.fit_slope([t for t, _ in pairs], [m for _, m in pairs])
    rec = {"mpc_fit_ray_rel": fit, "truth": TRUTH, "tune_variants": variants, "n_tune_renders": len(rows),
           "tune_read": sum(read(r) for r in rows)}
    json.dump(rec, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(rec, indent=1))
    return rec


def evaluate(dirs, frozen, out, expect_n):
    fz = json.load(open(frozen, encoding="utf-8"))
    fit = fz["mpc_fit_ray_rel"]
    rows = es.load(dirs, FILE)
    variants = sorted({r["variant"] for r in rows})
    if set(variants) & set(fz["tune_variants"]):
        raise es.GuardError(f"test variants overlap the tune set: {sorted(set(variants) & set(fz['tune_variants']))}")
    if expect_n and len(variants) != expect_n:
        raise es.GuardError(f"expected {expect_n} test variants, got {len(variants)}")
    res = {"frozen": fz, "test_variants": variants, "n_test_renders": len(rows)}
    hi = [r for r in rows if r["yaw"] == 0 and r["bow"] == 0 and r.get("hair") == "long" and r["elev"] in HIGH]
    k = sum(read(r) for r in hi)
    res["C1"] = {"n": len(hi), "read": k, "rate": k / len(hi) if hi else None,
                 "cp95": pc.clopper_pearson(k, len(hi)) if hi else None,
                 "verdict": es.verdict(hi and k / len(hi) >= 0.90, len(hi), 1)}
    pairs, no_base = residuals(rows, fit, es.flat)
    c2 = es.stats([e for _, e in pairs])
    c2["verdict"] = es.verdict(c2["n"] and abs(c2["mean"]) <= 1.5 and c2["sd"] <= 2.0, c2["n"])
    c2["excluded_no_frontal"] = no_base
    room = lambda r: r.get("scene") == "room"
    c2["studio"] = es.stats([e for r, e in pairs if not room(r)])
    c2["room"] = es.stats([e for r, e in pairs if room(r)])
    res["C2"] = c2
    hi2, _ = residuals(rows, fit, lambda r: r["yaw"] == 0 and r["bow"] == 0 and r["elev"] > 45)
    beyond = [r for r in rows if r["yaw"] == 0 and r["bow"] == 0 and r["elev"] > 45]
    res["C3"] = {"n": len(beyond), "read": sum(read(r) for r in beyond),
                 "by_elev": {str(e): es.stats([x for r, x in hi2 if r["elev"] == e]) for e in sorted({r["elev"] for r in beyond})}}
    bowed, _ = residuals(rows, fit, lambda r: r["yaw"] == 0 and r["bow"] > 0)
    res["C4"] = {**es.stats([e for _, e in bowed]), "read": len(bowed),
                 "n_bowed": sum(1 for r in rows if r["yaw"] == 0 and r["bow"] > 0)}
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["freeze", "evaluate"])
    p.add_argument("dirs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--frozen")
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--expect-variants", type=int, required=True)
    a = p.parse_args()
    if a.mode == "freeze":
        freeze(a.dirs, a.out, a.exclude, a.expect_variants)
    else:
        if not a.frozen:
            p.error("evaluate needs --frozen")
        evaluate(a.dirs, a.frozen, a.out, a.expect_variants)


if __name__ == "__main__":
    main()
