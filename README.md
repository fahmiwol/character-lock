# character-lock

Keep an AI-generated character looking like the same person across angles, outfits, hairstyles and scenes —
by **gating** every output against a locked reference set, instead of trusting any one generator.

*Bahasa Indonesia di bawah.*

## Local patch (fix one zone, keep the rest byte-identical)

```
python -m character_lock.cli patch-crop --image approved.png --box x0,y0,x1,y1 --shape triangle --skin-only --aspect 2:3 --target 1536 --out patch/
# edit patch/crop.png with any image editor (same aspect), only inside the outline shown in patch/guide.png
python -m character_lock.cli patch-stitch --spec patch/spec.json --edited edited.png --out fixed.png
```
`patch-stitch` refuses another base image (sha256) and exits 1 if any pixel outside the zone changed. Runflow and
limits: `docs/02-arsitektur/WORKFLOW-TAMBAL-LOKAL.md`.

Anatomy gate: `python -m character_lock.cli anatomy front.png --bands bands.json` reports shoulder/chest/waist/hip
widths over height, shoulder/hip balance and knee/hip height fractions, and gives pass/edge/fail against bands frozen
from the character's approved references (method and calibration: docs/02-arsitektur/ARS-002).

Body reshape (no generator): `python -m character_lock.cli reshape-slim --image in.png --out out.png --arm 0.86
--hip 0.93 --shoulder 0.8` narrows limbs, hips and shoulders with a monotone remap; head rows stay byte-identical.
`body-zone` makes a waist-to-calf zone (arms excluded) for a generative body edit with `patch-crop --mask`.

## Tattoo / mark gate (v0)

```
python -m character_lock.cli marks IMAGE_OR_FOLDER...
```
Pose keypoints (MediaPipe) give arm zones; only zones with visible skin are judged. Two calibrated rules: no vivid
(fresh, saturated) ink on any arm zone, and line marks present on the left forearm. It catches tattoos drawn on the
wrong arm in fresh colour and missing tattoos; it does NOT prove the exact motif or layout yet (planned: registered
decals + local feature matching). Rules are JSON: adapt them to your own character's tattoo map.

**ID:** gerbang tato v0 menilai zona lengan yang kulitnya terlihat: tidak boleh ada tinta berwarna terang, dan garis
tato harus ada di lengan bawah kiri. Belum membuktikan motif persisnya.

## Why
Generators drift. In the first production use (a consenting real person's character for a YouTube channel):
- A face LoRA scored 0.62–0.73 on a single-reference gate but made the person look older; the owner rejected it.
- A closed image service produced a 47-image "vault" where 0/47 matched the locked face.
- One-reference editing with FLUX.2 klein 4B (6 GB laptop) passed 0/9.
- Tattoos described in prompts appeared on the **wrong side**.

So the lock is the product: pinned references, a calibrated gate, and a human rubric. Generators are replaceable executors.

## What it does
| Step | Command | Output |
|---|---|---|
| Pin the master references (sha256) | `character-lock lock --root R --out lock.json --file front.png:front --file back.png:back:noface --id X --by NAME` | `lock.json` |
| Refuse to run if a master changed | `character-lock verify --root R --manifest lock.json` | `OK` or `changed:/missing:` |
| Build the face gallery + calibrate | `character-lock build --root R --manifest lock.json --gallery g.npz --drift rejected/` | leave-one-out spread of true faces vs known-wrong faces, suggested threshold |
| Gate new images | `character-lock score --gallery g.npz --threshold T img_or_dir...` | JSON per image, exit 1 if any fails |

**Calibration rule:** the threshold is the lowest value that rejects **all** known-wrong faces (images the owner rejected)
while keeping ≥ 90 % of leave-one-out true faces. First real run: 17 gallery faces (LOO min 0.6485, median 0.838),
43 rejected faces (median 0.458, max 0.6385) → threshold 0.648.

Face models: YuNet (MIT) + SFace (Apache-2.0) from OpenCV Zoo — `python scripts/get_models.py`. No InsightFace/ArcFace
weights (non-commercial). Templates: `templates/RUBRIC-VISION.md` (human review: identity, tattoos by visible zone, camera,
direction) and `templates/ledger.example.yaml`.

## Privacy
This repo holds **no faces, photos or embeddings**. Galleries (`*.npz`) are biometric data: keep them next to the private
vault, never commit them (`.gitignore` blocks `*.npz`, images and models). Use only with the depicted person's written consent.

## Install / test
```
pip install -e .[dev]
python scripts/get_models.py
python -m pytest -q
```

## Not done yet
Tattoo gate (registered decal + body mask + pose keypoints), multi-reference generation adapters, video frame sampling.
See `docs/01-riset/` for the licence-checked tool survey.

---

## Bahasa Indonesia
Alat untuk menjaga karakter AI tetap orang yang sama di berbagai sudut, busana, gaya rambut, dan latar. Caranya: setiap
hasil diuji terhadap set acuan yang dikunci sha256, bukan percaya pada satu generator.
- `lock` mengunci berkas acuan, `verify` menolak jalan bila ada yang berubah.
- `build` membuat galeri wajah dan menghitung ambang dari dua kelompok: wajah asli (leave-one-out) dan gambar yang sudah
  ditolak pemilik. Ambang = nilai terendah yang menolak SEMUA gambar salah dan menerima ≥ 90 % wajah asli.
- `score` menilai gambar baru; kode keluar 1 bila ada yang gagal, jadi bisa memblokir alur produksi.
- Repo ini tidak berisi wajah, foto, atau embedding. Galeri (`*.npz`) adalah data biometrik: simpan di vault privat.
  Pakai hanya dengan izin tertulis orang yang wajahnya dipakai.

License: MIT.
