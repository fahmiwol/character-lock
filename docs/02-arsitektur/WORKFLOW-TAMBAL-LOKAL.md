---
id: workflow-tambal-lokal
jenis: arsitektur
judul: "Local patch and body reshape workflow (runtime, runflow, lessons)"
status: aktif
cluster: harness
terkait: [method-360, playbook-karakter]
dibuat: 2026-12-21
diubah: 2026-12-22
---

# Local patch workflow (crop -> external edit -> stitch back)

Use this when ONE small zone of an approved image is wrong (a faint tattoo part, a misplaced mark, a smudge) and the
rest of the image must stay exactly as approved. Regenerating the whole image re-rolls the face, the pose and every
other mark; a local patch cannot touch them.

Pattern: "inpaint crop and stitch" (ComfyUI Inpaint Crop & Stitch nodes and similar). Image-editor masks are only
hints: masked edits of current editors may repaint the whole frame, so stitching is done here, outside the editor,
and the result is proven pixel by pixel.

## Runtime

| Part | What | Where |
|---|---|---|
| `character_lock.patch` | crop, alpha, stitch (delta transfer), verify, ink, sternum zone | this repo |
| `character-lock patch-crop` | step 1 CLI | `src/character_lock/cli.py` |
| `character-lock patch-stitch` | step 3 CLI, exit 1 if anything outside the zone changed | same |
| Pose model (optional) | MediaPipe `pose_landmarker_full.task`, only for automatic body zones | owner's model folder |
| Editor | any image editor that returns the crop at the same aspect (tested: Codex `image_gen`, 2:3) | outside |

Requirements: Python >= 3.10, numpy, opencv-python, pillow; mediapipe only for `--pose`.

## Runflow

1. **Pin the base.** The approved image is the base. `patch-crop` stores its sha256; `patch-stitch` refuses any other
   image (a patch cannot land on the wrong version).
2. **Zone.** `--box x0,y0,x1,y1`, `--mask zone.png`, or a body zone from pose keypoints (`sternum_box`, shoulder span
   and torso length fractions). `--shape triangle` for downward sternum motifs. `--skin-only` cuts the zone to visible
   skin (skin hull, ink inside it counts as skin): fabric, hair and background inside the box stay byte-identical,
   and a motif that runs under clothing ends at the fabric edge.
3. **Check `guide.png` by eye before sending.** Keypoint zones are anchored on the shoulder midline; in three-quarter
   views that midline is shifted by perspective (21 Dec 2026: 36 px at 1024 px width). Fix with `--box`; a midline cue
   such as a pendant on a necklace is a good anchor.
4. **Crop.** Padded box snapped to the editor's aspect (`--aspect 1:1 | 2:3 | 3:2`), upscaled to `--target` so the
   editor draws at full detail. Outputs `crop.png`, `crop_mask.png`, `guide.png` (zone outline), `zone_mask.png`,
   `spec.json`.
5. **Edit (external).** Send `crop.png` + `guide.png` + motif references. One attempt per image; the brief says what
   may change inside the outline and what must not change (sides of asymmetric marks in IMAGE terms).
6. **Stitch.** `out = base + alpha * (down(edited) - down(crop))`, alpha = feathered zone (feather 6 % of zone size).
   Unchanged editor output returns the base exactly; resampling loss cancels. Colour drift of the editor is measured on
   the crop ring outside the zone and subtracted (`--no-colour-match` to turn off).
7. **Verify (automatic).** `outside_changed_px` must be 0 (exit code 1 otherwise); the written PNG is read back and
   compared. Report also: `inside_mean_abs`, `seam_mean_abs`, ink before/after in the zone (`dark_ratio`,
   `colour_ratio`, `ink_edges`, same measures as the marks gate).
8. **Eye review by the owner.** Machine checks prove the patch stayed in its zone; they do not prove the motif is
   right. The owner approves or rejects; the base stays the approved version until then.

## Guarantees and limits

- Faces outside a body zone are untouched, so face/identity scores cannot change.
- Seam quality depends on the editor keeping lighting; `seam_mean_abs` reports it, the owner judges it.
- Pose-keypoint zones were set on two development images; they are a starting point, not a measurement.

## Tests

`tests/unit/test_patch.py`, `tests/unit/test_patch_cli.py`: identity, outside unchanged under full repaint, planted
leak detected, refusal of another base and wrong aspect, colour drift removed, skin-only keeps fabric, CLI round trip.
Mutation check (21 Dec 2026): 13 mutants of the rules, all killed.

## Lessons from the first production run (21 Dec 2026)

- The editor changed 98.5 % of the pixels OUTSIDE the outline (mean 4/255): stitching outside the editor is required.
- A flat zone edge is traced by the editor as a straight line across the motif: use `--shape kite` (pointed top).
- The editor washed out existing shading inside the zone: adding a mark uses `--mode add-ink` (only darkening is
  taken; small re-render noise below 8 levels is damped; rounding never lightens a pixel).
- One attempt is not studio grade: make 3 independent candidates per image from the same crop and choose by eye
  with the stitch report beside each.

## Round 3-4 (21 Dec 2026): free local editor and healed ink

- Three arms on the same zones and gates: closed editor (round 2), free local FLUX.2 klein 4B via stable-diffusion.cpp
  (`scripts/editors/sdcpp_edit.py`), hosted studio (not run: it trains on uploads by default). All 9 stitched
  candidates had 0 pixels changed outside the zone.
- The local editor drew the requested geometric motif; the closed editor drew an organic spray. Local: 60-117 s
  per candidate, free, private.
- New ink looked new because it was razor-sharp and neutral grey, not because it was darker (`ink_match`: new
  28-42 vs old 55-57 levels). `--heal` recolours new ink along the darkest 30 % of the old ink (line ink, washes
  excluded) and blurs 0.5 px. Failed variant first: colour from all old ink + 0.9 px blur erased 1-px lines and
  turned the motif teal.

## Round 5 (22 Dec 2026): changing the body shape

- Goal: a slimmer silhouette matching an owner body reference, with face and tattoos untouched.
- Failed: small open editor + full-body reference on a waist-to-calf crop drew a tiny full person inside the zone
  (outside-zone change still 0: that gate proves containment, not content). Same editor without a reference, on a
  full-body crop: coherent but barely slimmer.
- Failed: zone starting at 62 % shoulder-to-hip and a 6 %-wide arm exclusion left a ghost of the old silhouette at
  the tank-top sides and an old hem piece by the hand. Fixed with the zone starting at 38 % and a 3.5 % arm band.
- Worked: closed editor on the full image (crop = whole frame at full resolution, `--target 1536 --aspect 2:3`), zone
  stitched back; seam 6.8-7.8; owner approved.

## Body reshape tool (`character_lock.reshape`, CLI `reshape-slim` / `body-zone`), 22 Dec 2026

| Command | What it does | Guarantees checked every run |
|---|---|---|
| `reshape-slim --image IN --out OUT --arm K --hip K --leg K --shoulder K` | monotone horizontal remap: arms and legs narrowed from the outer side, hips and shoulders toward the body centre (K = remaining fraction, 0.70-1.00) | map strictly monotone (no fold), head and upper-neck rows byte-identical, output reads back identical; else exit 1 and no file |
| `body-zone --image IN --out zone.png [--top 0.38 --arm-band 0.035]` | waist-to-calf zone with the arms removed, for `patch-crop --mask` before a generative body edit | - |

Runflow for "too heavy" feedback: (1) `reshape-slim` for arms and shoulders (pixels moved, tattoos compressed not
redrawn); (2) if thighs touch or the target needs a gap, `body-zone` -> `patch-crop --mask zone --aspect 2:3 --pad 3
--target <full height>` -> strong editor with the body reference -> `patch-stitch`; (3) zoom 100 % at the zone edges;
(4) owner decides. Measured: shoulders -20 % (K 0.80) on two views, monotone, head rows 0 changed.

Mutation (22 Dec, after gate round 1): rule mutants killed include the fold check, plateau, inner side, strength
ranges, arm exclusion, zone start, hip and shoulder terms, CLI fold and head refusals, the head-row reset (proved by a
raised-arm figure whose limb map would otherwise reach the face rows, and by k_shoulder 0.8 through the CLI) and the
face-row line (must sit at least half-way from nose to shoulders). One equivalent survivor is kept as defence in
depth: the byte copy of unmoved pixels (cubic remap at integer coordinates returns the same value).

Limit learned on the owner's eye: corrections stacked on one image (arms, then hips by an editor, then shoulders) each
passed their own gate but the whole body read "strange". Use reshape for one moderate correction; when the body needs
several, regenerate the whole sheet with the body reference and gate it with the anatomy ratios instead.
