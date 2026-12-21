---
id: ARS-001
jenis: arsitektur
judul: Head-pose calibration on 3D proxies
status: draft
cluster: inti
terkait: [ARS-000]
dibuat: 2026-12-21
diubah: 2026-12-21
---

# Head-pose calibration on 3D proxies (reusable runtime)

Measured 21 Dec 2026 on CC0 mannequins (Blender Studio "Human Base Meshes" v1.4.1), six pre-registered rounds
(kal1-kal6, 708 renders), plus round kal7 on AFLW2000-3D real photos. No real person's face from a vault is used.
Code: `src/character_lock/proxycal.py`, `src/character_lock/headpose.py`, `scripts/proxy/`, `scripts/calibrate_*.py`.

## Why
- Image generators do not deliver a requested camera angle: 0/12 renders of a pre-registered "camera >= 25 deg
  above" request passed a measured check.
- AFLW2000-3D has 7 samples between 30 and 40 deg of camera-above pitch.
- A render has exact truth for any angle, body, hair, lens and framing.

## Workflow per round
```
pre-register (variants, grid, tune/test split, pass rules; clock from `date`/mtime, never typed)
  -> render_grid.py (Blender headless, truth.jsonl; --scene studio|room)
  -> measure on the TUNE set only (measure_grid / measure_second / measure_mp_crop)
  -> independent read-only audit of the evaluator (another model) BEFORE the test set is read
       -> findings become a dated amendment + hard guards + synthetic tests (mini mutants must die)
  -> freeze (BEKU-*.json, sha256 recorded)
  -> measure the TEST set, evaluate ONCE -> HASIL.md with a verdict per rule
  -> record: vault HANDOFF, markas ledger, Omiga, skill `kalibrasi-pose-proksi-3d`, CHANGELOG, PR
  -> anything learned from the test set = a NEW pre-registered round (never re-score a hold-out)
```
Hard guards every evaluator must have (round kal4 audit found a loader that silently skipped unmeasured folders):
missing measurement file, row count != deduplicated truth, tune/test variant overlap, wrong variant count -> error.
Filter variant names with full anchors: `male_...` is a substring of `female_...` (caught by the count guard).

## Runtime
| Part | Where | Role |
|---|---|---|
| truth geometry, stats, calibration records | `src/character_lock/proxycal.py` | `true_pitch(_axis)`, `relative_pairs(reading=)`, `fit_slope` (bootstrap CI, sd n-2), `clopper_pearson`, `best_sign`, `ray_relative` |
| head pose readers | `src/character_lock/headpose.py` | `HeadPose` (full image), `CropHeadPose` + `crop_face_yunet` (YuNet 1.6x crop -> 512 px), `hybrid_pitch` (full if exactly one face, else crop), `pitch_cell` |
| renders | `scripts/proxy/render_grid.py` | Blender 5.2 headless, CC0 body, hair proxy, lens/sensor/aim/light, `--scene studio\|room` |
| measurement | `scripts/proxy/measure_grid.py`, `measure_second.py`, `measure_mp_crop.py` | MediaPipe full image + pose; OpenVINO head pose + GeoCalib; MPC |
| evaluators (once per round) | `evaluate_holdout.py`, `evaluate_confirm.py`, `evaluate_second.py`, `evaluate_room.py`, `evaluate_mpc.py` | pre-registered criteria, guards |
| real-photo calibration | `scripts/calibrate_pitch.py`, `scripts/calibrate_aflw_hybrid.py` | AFLW2000-3D (local only; research licence; never copied into a repo) |
| models (local, not in git) | MediaPipe `face_landmarker.task`, `pose_landmarker_full.task`; OpenCV Zoo `face_detection_yunet_2023mar.onnx`; OpenVINO `head-pose-estimation-adas-0001` FP16 (Apache-2.0, bin sha256 035c41b0...); GeoCalib `pinhole` (weights CC BY 4.0, sha256 86d6aeac...) | point `--models` at a folder holding them |
| tests | `tests/unit/test_proxycal.py`, `test_evaluate_second.py`, `test_evaluate_mpc.py`, `test_calibrate_aflw_hybrid.py` | synthetic rows; each evaluator's filters checked by mini mutants |

## Truth definitions (the main lesson)
- `pitch_true`: angle of the eye->camera RAY above the head's own horizontal plane (what the face embedding sees).
- `pitch_true_axis`: the same for the camera OPTICAL AXIS. The Face Landmarker matrix is expressed in camera axes,
  so this is what it measures. They differ by the off-axis angle of the face in the frame (aiming 0.18 m below the
  eyes from 1.6 m: 6.4 deg; 0.35 m from 1.1 m: 17.7 deg).
- Compare RELATIVE readings with RELATIVE truth (`relative_pairs`): both sides minus the variant's frontal render.
  Round 2 compared relative readings with absolute axis truth and failed its rule on that error alone.
- Convert a relative reading to the ray with the face position and vertical FOV (`ray_relative`). Without a known
  FOV (photo without EXIF) do not correct.

## Measured (proxy)
| Quantity | Value |
|---|---|
| camera-above, axis truth, relative (12 variants, <= 35 deg) | slope 0.991 [0.970, 1.015], residual sd 0.98 deg, n=86 |
| frozen line on 6 NEW variants (sensor, light, aim, lens unseen) | mean -0.38 deg, sd 1.67 deg, n=33: PASS |
| ray recovered by off-axis correction on the new variants | mean -0.22 deg, sd 1.67 deg, n=33: PASS |
| head bow, relative | slope 1.04 [1.00, 1.07] |
| earlier "under-reading" 0.79 (AFLW) / 0.82 (one proxy, ray truth) | mostly the off-axis term, not the estimator |
| face detection limit | bald female >= 40 deg; long hair 30-40 deg; male 20-30 deg; nothing at >= 45 |

So the binding limit is DETECTION, not calibration. Cells above about 25-30 deg for long-haired characters are
NOT ASSESSABLE by this estimator on the full image.

## Second estimators (rounds kal4-kal6)
| Round | Reader | Result on unseen variants | Verdict |
|---|---|---|---|
| kal4 | YuNet detection, long hair 35-45 deg | 14/14 (full-image landmarker: 1/14) | coverage PASS |
| kal4 | OpenVINO head-pose-estimation-adas-0001, frozen line | sd 6.97 deg (limit 3) | FAIL |
| kal4 | GeoCalib camera tilt, plain studio | MAE 13.8 deg | FAIL |
| kal5 | GeoCalib camera tilt, structured room (`--scene room`) | 0-40 deg: under-reads ~0.15 x elevation (sd <= 2.8); 50-60 deg: collapses (-48, -80) | FAIL |
| kal6 | **MPC**: landmarker on a 1.6x YuNet crop, frozen ray-relative line (slope 0.740) | long hair 35-45 deg 20/20; mean +0.85, sd 1.46 deg (n=90; studio sd 1.38, room sd 1.53); 50 deg 6/6 | PASS |

The landmarker fails at its own face detector, not at pose. A crop hides the face position in the frame, so MPC
follows the eye->camera RAY. Bow vs camera-above separation (MPC minus GeoCalib, <= 40 deg, room) is exploratory
only: 87.7 % with a threshold chosen after seeing the data.

## Discarded or not yet proven
- 2D torso ratio (hip-mid to shoulder-mid over shoulder width, in PIXELS): separates camera-above from head bow on
  the proxy (20/20 hold-out) but the proxy body does not move when the head bows, and yaw breaks it. Not a gate.
- Ear-to-shoulder ratio: 16/20 hold-out. Failed.
- Normalised landmark coordinates on non-square images are off by the aspect ratio (x1.5 on 2:3); use pixels.
- Untested: generated character images at > 30 deg with owner labels, camera below, yaw != 0 beyond 30 deg.
  Rejected for licence: img2pose (CC BY-NC), Perspective Fields / ParamNet
  (Adobe research licence); 6DRepNet, WHENet, TokenHPE, SynergyNet, 3DDFA_V2 weights carry no stated licence.

## Rules
- Thresholds change only by a dated amendment that passes a fresh held-out set. Proxy evidence alone does not
  change a gate used on real images.
- Pre-register before rendering; amendments are allowed only before any measurement and are dated.
- Record per row: body, lens, sensor, distance, aim, light, truth (ray and axis), image size, FOV, nose position,
  estimator version and model sha256.
