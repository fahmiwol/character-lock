# Changelog — character-lock

Format: semver, tiap entri menulis WHY.

## Unreleased — anatomy gate (branch cldx/gerbang-anatomi)
- Why: sheets passing identity and tattoo gates were rejected for body proportions three times ("too heavy",
  "shoulders like a man", "not proportional"); each maps to a measurable ratio.
- `character_lock.anatomy` (`measure`, `judge`) + CLI `anatomy [--bands]`: D/H, C/H, W/H, B/H, D/B from mask widths;
  hip_frac, knee_frac, thigh_calf; merged arms -> unmeasurable; verdict pass/edge/fail/unmeasurable, exit 1 on fail.
- Calibration recorded in ARS-002: ANSUR II ratios, CC0 base-mesh rig (`scripts/rig/joint_pivots.py`,
  `render_base_mesh.py`) measured through the same estimator (female 1.30 vs male 1.50 shoulder/hip silhouette).
- 139 tests; 8/8 rule mutants killed.

## Unreleased — body reshape (branch cldx/alat-langsing)
- Why: a full-body sheet passed the tattoo checks but the owner rejected it as "too heavy" and then "shoulders too
  broad"; regenerating would redraw face and tattoos. A monotone remap moves the original pixels instead.
- `character_lock.reshape`: `slim_map` (arms/legs from the outer side, hips and shoulders toward the centre),
  `is_monotone`, `apply_map`, `body_zone`. CLI `reshape-slim` (refuses folds and any change in head rows) and
  `body-zone`. `marks.Pose(segmentation=True).body()` returns full-body keypoints and the person mask.
- 126 unit tests; 9 of 11 rule mutants killed, 2 equivalent (documented in WORKFLOW-TAMBAL-LOKAL).
- Docs: frontmatter for both workflow documents, status of METHOD-360/PLAYBOOK set to aktif (`buat.mjs cek` OK).

## Unreleased — local patch: crop, external edit, stitch back (branch cldx/tambal-lokal)
- `character_lock.patch` + `character-lock patch-crop` / `patch-stitch`; runflow in
  `docs/02-arsitektur/WORKFLOW-TAMBAL-LOKAL.md`.
- WHY: an approved sheet had one faint zone (sternum motif of a chest tattoo). Regenerating the whole image re-rolls the
  face and every other mark; editor masks are only hints. Stitching outside the editor with delta transfer keeps every
  pixel outside the zone byte-identical (proven per run: `outside_changed_px` = 0, exit 1 otherwise), refuses a
  different base (sha256), and `--skin-only` keeps clothing untouched. `--shape kite` and `--mode add-ink` after the first
  production run (editor traced the flat zone edge as a line and washed out existing shading). 17 tests; 13 rule
  mutants killed.

## Unreleased — amendment proposal: crop reader as fallback for the angle cell (branch claude-pic-d/amandemen-mpc)
- `headpose.CropHeadPose`, `crop_face_yunet`, `hybrid_pitch`, `pose_cell`, `UP_BAND_MPC`; `character-lock pose` command
  (`--reader full` default, `--reader hybrid` opt-in).
- WHY: round kal7 on AFLW2000-3D real photos (pre-registered, split by file name, B held out): the crop reader matches
  the full-image reader (caught 84.6 vs 86.5 %, false-above 0.5 vs 0.5 %, sd 4.76 vs 4.73 deg) and the hybrid equals
  the full reader while filling its misses; on proxies the crop reads long hair at 35-45 deg 20/20 vs 1/14.
  The full-image band reproduced on the new split (+11.56 vs +11.5). Default behaviour unchanged until the owner
  accepts the amendment.

## Unreleased — proxy calibration (branch claude-pic-d/proksi-kalibrasi-pose)
- `proxycal` + `scripts/proxy/` (render_grid, measure_grid, evaluate_holdout): calibrate the head-pose estimator on CC0
  mannequins (Blender Human Base Meshes) rendered at known camera elevation, head bow and yaw.
- WHY: image generators do not deliver requested camera angles (0/12 for a pre-registered >= 25 deg "camera above"
  request) and AFLW2000-3D has 7 samples above 30 deg; renders give exact truth for any angle.
- Panel review (Fable, Neon, Astra) changed the method before the next round: truth on the camera OPTICAL AXIS (the
  matrix is expressed in camera axes; ray truth mixed in a 4.6-6.4 deg off-axis term), piecewise calibration curve
  (slope 0.88 over 0-30 deg, 0.66 over 25-40), body ratios in pixels (normalised x,y on 2:3 images are off by 1.5x),
  regression sd with n-2, dedupe of appended truth rows. First grid: detection drops at 40 deg (3/4) and is 0 above.
- Round 2 (432 renders, 12 variants) and confirmation round 3 (120 renders, 6 unseen variants): with relative axis
  truth the estimator reads camera-above at slope 0.991; a frozen line passed on unseen variants (mean -0.38, sd
  1.67 deg) and the off-axis correction recovers the eye-camera ray (mean -0.22, sd 1.67). WHY it matters: the
  binding limit is face detection (20-40 deg with hair/body), not calibration. See docs/02-arsitektur/ARS-001-head-pose-calibration-on.md.
- Rounds 4-6 (second estimators, each pre-registered; kal4 evaluator audited by Fable before the test set was read,
  which caught a loader that silently skipped unmeasured folders): OpenVINO head-pose-estimation-adas-0001 reads
  long-haired faces at 35-45 deg (14/14) but is too coarse (sd 7.0 deg, failed); GeoCalib fails in the plain studio
  (MAE 13.8) and in a structured room (`--scene room`) holds to ~40 deg (under-reads ~0.15 x elevation) but collapses at
  50-60 deg (failed). WHY the fix works: YuNet still finds the face where the landmarker's own detector does not, so
  `measure_mp_crop.py` feeds the landmarker a fixed 1.6x YuNet crop; on 14 unseen variants (incl. the room) it read
  20/20 long-haired renders at 35-45 deg with a frozen ray-relative line: mean +0.85, sd 1.46 deg (passed).

## 0.1.0 - 2026-12-19
- Proyek dibuat dengan Standar Proyek Tiranyx v1 (profil ai).

## 2026-12-20 — v0.1.0
- lock/verify (sha256 manifest), build (gallery + leave-one-out vs owner-rejected calibration), score (exit 1 on fail).
- WHY: in production a LoRA, a closed image service and 1-ref FLUX.2 klein all drifted from the locked face; a calibrated gate is the only stable part.
- Tests caught two calibration bugs before release: a 95% reject rule let one rejected face pass (now default 100%), and rounded candidates pushed the threshold above a true face (now exact values).
- Verified on the first real vault: same numbers as the private in-vault tool (17 faces, threshold 0.648).

## 2026-12-20 — v0.2.0
- `video` command: sample N fps, per-frame gallery score, verdict = median >= threshold AND no run of >= 3 consecutive low frames AND enough face frames.
- WHY: first real data showed the median alone cannot separate an accepted clip (0.594) from a drifted one (0.606); the run of low frames does (2 vs 5-31). Video thresholds must be calibrated separately from stills (still threshold 0.65 rejects the accepted clip). Multi-person frames are a known confounder (no per-person tracking yet).

## 2026-12-20 — v0.3.0
- Per-person face tracks (IoU + embedding), `--cast name=gallery.npz` assigns each track to the nearest cast member; fallback `--id-level`.
- Video defaults calibrated on eye-labelled tracks (4 samples/s): median >= 0.55, p10 >= 0.45, no run of 3+ samples < 0.45. 7/7 clips match labels (2 accepted pass, 5 drifted fail).
- WHY: per-frame best face mixed other people into the series; and the character own extreme expressions (eyes shut, hands on face) score 0.17-0.30, the same band as other people (0.07-0.43), so score alone cannot tell who is who. Mutation check: flipping cast assignment turns the suite red.

## 2026-12-20 — v0.4.0
- `marks` gate v0: MediaPipe pose -> arm zones -> skin surface -> colour_ratio (vivid ink) and ink_edges (line density inside the skin, outline eroded away). Defaults calibrated on 20 eye-labelled images: 20/20 match (12 correct pass; 6 vivid/mirrored roses and 2 no-tattoo fail).
- WHY not darkness: clean arms scored like tattooed ones (shadows, sleeve edges), found by eye-checking the negatives. Mutation checks: eroding->dilating the surface and judging covered zones both turn the suite red.
- Video `--cast`: tested with 6 cast galleries; 0 wrong tracks assigned to the character on 7 clips (4 short character tracks missed, conservative).

## 2026-12-20 — v0.4.1 (amendment, NOT yet validated)
- marks: vivid ink measured inside the eroded skin surface only; presence rule skipped on far-side limbs (body turned: shoulder/torso < 0.55 AND limb z behind the other by > 0.3).
- Tuned AFTER seeing the labelled set (still 22/22 there). Held-out check on 8 new generated images: 5 agree with eye review, 3 FALSE FAILS (lilac long sleeve read as skin+ink; green foliage behind the arm, twice). Status: v0.4.1 is a draft; do not treat a marks FAIL as final without an eye check until a fix passes a fresh held-out set.

## 2026-12-20 — v0.5.0
- `coverage`: view-sphere map (5 yaw x 3 pitch cells from the 5 YuNet landmarks), reports cells with < 3 references.
- `docs/02-arsitektur/METHOD-360.md`: 360 method (view sphere, anatomy/asymmetry markers, camera, colour, physiology, statistics, reference tiers T0/T1).
- WHY: the first vault gallery covered front + one three-quarter side only, all level pitch; correct profiles failed the face gate. Prompts asking for low/high camera still produced level pitch (26/26 measured level).

## 2026-12-20 — v0.6.0
- `headpose.py`: 3D head pose (MediaPipe Face Landmarker), pitch RELATIVE to the character frontal baseline (raw frontal reads about +21 deg).
- `view.py` cells renamed by facing direction in the image (hadap-kiri / hadap-kanan).
- WHY: the 5-point pitch index is blind to from-above/below (ratios survive vertical foreshortening): a clear from-below shot read level, so the earlier claim "generator produced level pitch" was an instrument error. 3D pose separates it (-45..-49 deg relative from below). A subject looking up INTO a high camera is still a frontal face.
- Round-table input applied: 3-state verdict (match / no match / cannot judge), face-size pre-gate (eye distance >= 40 px), |yaw| > 60 -> markers + owner eye.

## 2026-12-21 — v0.7.0
- headpose: separate calibrated upper band `UP_BAND_CALIBRATED = 11.5` and `pitch_cell(..., band_up=)`. WHY: the estimator under-reads camera-above tilt (slope 0.79 on AFLW2000-3D); at +15 only 60% of true from-above faces landed in the "atas" cell, at +11.5 84% (held-out half, false-above 3% -> 9%). Default behaviour unchanged. Script `scripts/calibrate_pitch.py`, method note in METHOD-360.md.
