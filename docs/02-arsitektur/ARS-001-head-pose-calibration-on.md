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

Measured 21 Dec 2026 on CC0 mannequins (Blender Studio "Human Base Meshes" v1.4.1), three pre-registered rounds,
612 renders. No real person's face is used. Code: `src/character_lock/proxycal.py`, `scripts/proxy/`.

## Why
- Image generators do not deliver a requested camera angle: 0/12 renders of a pre-registered "camera >= 25 deg
  above" request passed a measured check.
- AFLW2000-3D has 7 samples between 30 and 40 deg of camera-above pitch.
- A render has exact truth for any angle, body, hair, lens and framing.

## Loop
```
pre-register (variants, grid, hold-out, pass rules)
  -> render_grid.py (Blender headless, truth.jsonl)
  -> measure_grid.py (MediaPipe face + pose landmarkers, measured.jsonl, calibration.json)
  -> evaluate_holdout.py / evaluate_confirm.py (once) -> HASIL with verdict per rule
  -> fix -> NEW pre-registered round (never re-score a hold-out)
```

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
NOT ASSESSABLE by this estimator; a second estimator is needed there.

## Discarded or not yet proven
- 2D torso ratio (hip-mid to shoulder-mid over shoulder width, in PIXELS): separates camera-above from head bow on
  the proxy (20/20 hold-out) but the proxy body does not move when the head bows, and yaw breaks it. Not a gate.
- Ear-to-shoulder ratio: 16/20 hold-out. Failed.
- Normalised landmark coordinates on non-square images are off by the aspect ratio (x1.5 on 2:3); use pixels.
- Untested: real photos, yaw != 0, camera below, a second estimator (candidates with clean weight licences:
  OpenVINO head-pose-estimation-adas-0001, Apache-2.0, +-70 deg pitch; GeoCalib for camera gravity from the scene,
  code Apache-2.0, weights CC BY 4.0). Rejected for licence: img2pose (CC BY-NC), Perspective Fields / ParamNet
  (Adobe research licence); 6DRepNet, WHENet, TokenHPE, SynergyNet, 3DDFA_V2 weights carry no stated licence.

## Rules
- Thresholds change only by a dated amendment that passes a fresh held-out set. Proxy evidence alone does not
  change a gate used on real images.
- Pre-register before rendering; amendments are allowed only before any measurement and are dated.
- Record per row: body, lens, sensor, distance, aim, light, truth (ray and axis), image size, FOV, nose position,
  estimator version and model sha256.
