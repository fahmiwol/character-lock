"""Local, free editor for the patch workflow: stable-diffusion.cpp (sd-cli) + an image-edit model on your own GPU.

Default model set: FLUX.2 klein 4B (Apache-2.0) GGUF + Qwen3-4B GGUF text encoder + FLUX.2 VAE. Nothing leaves the machine.
Writes the edited crop at the crop's own size, plus <out>.run.json (command, model sha256, seconds) for the runflow log.

  python scripts/editors/sdcpp_edit.py --sd D:/tools/stable-diffusion-cpp/sd-cli.exe --models D:/model-gudang \
      --crop patch/crop.png --ref motif.jpg --prompt-file prompt.txt --seed 11 --out edited.png

Seeds give independent candidates (k1, k2, k3 = three seeds). Check every candidate with `patch-stitch`.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

DEFAULTS = {"diffusion": "diffusion_models/flux-2-klein-4b-Q8_0.gguf", "llm": "text_encoders/Qwen3-4B-Q8_0.gguf",
            "vae": "vae/flux2-vae.safetensors"}


def sha256(path, cache={}):
    if path not in cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        cache[path] = h.hexdigest()
    return cache[path]


def build_cmd(a, files, size):
    w, h = size
    cmd = [a.sd, "--diffusion-model", files["diffusion"], "--llm", files["llm"], "--vae", files["vae"],
           "-r", a.crop]
    for r in a.ref or []:
        cmd += ["-r", r]
    cmd += ["-p", open(a.prompt_file, encoding="utf-8").read().strip(), "-W", str(w), "-H", str(h),
            "--steps", str(a.steps), "--cfg-scale", str(a.cfg), "--sampling-method", "euler", "--seed", str(a.seed),
            "--offload-to-cpu", "--diffusion-fa", "-o", a.out]
    return cmd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sd", required=True, help="path to sd-cli executable")
    ap.add_argument("--models", required=True, help="model folder (ComfyUI layout)")
    ap.add_argument("--crop", required=True); ap.add_argument("--ref", action="append", help="extra reference image(s)")
    ap.add_argument("--prompt-file", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=11); ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--max-side", type=int, default=1024, help="generation size cap (VRAM); multiple of 16")
    a = ap.parse_args(argv)
    from PIL import Image
    w, h = Image.open(a.crop).size
    s = min(1.0, a.max_side / max(w, h))
    gen = (int(w * s) // 16 * 16, int(h * s) // 16 * 16)
    files = {k: os.path.join(a.models, v) for k, v in DEFAULTS.items()}
    for k, p in files.items():
        if not os.path.exists(p):
            print(json.dumps({"error": f"missing {k}: {p}"})); return 2
    cmd = build_cmd(a, files, gen)
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    dt = round(time.time() - t0, 1)
    ok = r.returncode == 0 and os.path.exists(a.out)
    if ok and gen != (w, h):                         # back to the crop's own size so patch-stitch accepts it
        Image.open(a.out).convert("RGB").resize((w, h), Image.LANCZOS).save(a.out)
    run = {"ok": ok, "seconds": dt, "gen_size": list(gen), "crop_size": [w, h], "seed": a.seed, "steps": a.steps,
           "cfg": a.cfg, "cmd": [c if c != cmd[cmd.index("-p") + 1] else "<prompt-file>" for c in cmd],
           "prompt_sha256": sha256(a.prompt_file), "models": {k: {"file": p, "sha256": sha256(p)} for k, p in files.items()},
           "stderr_tail": r.stderr[-1500:] if not ok else ""}
    json.dump(run, open(a.out + ".run.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: run[k] for k in ("ok", "seconds", "gen_size", "seed")}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
