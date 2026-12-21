---
id: method-360
jenis: arsitektur
judul: "360° character lock: views, anatomy, camera, colour, statistics"
status: aktif
cluster: harness
dibuat: 2026-12-20
diubah: 2026-12-20
---

# 360° character lock

Goal: the same person from every direction (left, right, above, below, back), proven by measurement, not by
eye alone. Each layer below names the science it comes from, what is measured, and its status in this repo
(ADA = built and tested, DRAF = built but not validated, RENCANA = planned).

## 0. Ground rules (from the first production vault)

- A gate is only as wide as its references. A gallery of front faces cannot judge a profile: two correct
  profiles scored 0.55 and 0.61 against a 0.65 threshold.
- Thresholds are set BEFORE looking at the test data. Changes after seeing labels are dated amendments, and they
  count only after they pass a fresh held-out set (an amendment tuned on 22 labels failed 3 of 8 new images).
- Reference tiers: **T0** real photos and locked files; **T1** generated images the owner approved by eye.
  Generated images never enter the gallery on a machine verdict alone (that would make the gate circular).

## 1. View sphere (head geometry) — ADA (coverage), RENCANA (per-cell gates)

- 5 yaw bins × 3 pitch bins = 15 cells, from the 5 face landmarks (`view.py`, `cli coverage`).
- Rule: each cell needs ≥ 3 T0/T1 references before it gets its own gallery and threshold; until then images in
  that cell are judged by eye and logged as "manual".
- **Mirroring:** a face embedding is close to symmetric, so a mirrored reference may fill the opposite yaw cell
  for the FACE gate only. Never mirror for tattoos, hair parting, moles, jewellery: they are the asymmetric markers
  that catch mirrored generations.
- Profiles beyond ~90° and backs have no usable face: identity there comes from hair, ear, neck marks and body.

## 2. Anatomy and anthropometry — RENCANA

- **Bilateral asymmetry markers** are the strongest mirror test: tattoo side, hair parting, moles, ear piercings.
  Each is a ledger entry with side + body zone, judged per visible cell.
- **Proportion canon** from pose landmarks on T0 references: shoulder width / head height, upper arm / forearm,
  torso / leg, arm width / shoulder width (the "slim arms" rule as a number). Tolerance = spread across the
  references, not a guess. Ratios change with view, so they are compared within the same view cell.
- **Surface map:** tattoos placed in body-surface coordinates (UV of a CC0 body such as MPFB2/MakeHuman; not
  SMPL-X, whose licence is non-commercial). The "visible per view" list is then computed from the 3D body for
  each cell instead of written by hand.

## 3. Camera optics — RENCANA

- Short camera distance (selfie) widens the nose and narrows the face; telephoto flattens it. Gates are compared
  within framing classes (selfie / half body / full body), and the face must be ≥ 60 px wide to be scored.
  (Claim to verify with a source before using numbers.)
- Small faces in full-body shots are not identity evidence; the coverage report drops them.

## 4. Colour science — DRAF (tattoo saturation), RENCANA (skin)

- Tattoo fade = saturation of ink inside the skin surface (`marks.py`); vivid ink means fresh or wrong art.
  Known false fails: coloured long sleeves, foliage behind the arm.
- Skin tone: compare in CIELAB against T0 under a neutral white reference; report ΔE, flag drift (older/duller
  skin was a real failure mode).

## 5. Motion and physiology (video) — ADA (identity per track), RENCANA (blink, head motion, lipsync)

- Identity per person-track, calibrated per clip (`video.py`, `track.py`).
- Blink rate and duration, head-turn speed, mouth-audio sync: rates must sit inside human ranges taken from a
  cited source before they become gates.

## 6. Statistics and governance — ADA

- Pre-registered thresholds, leave-one-out on references, known-wrong sets that must all be rejected.
- Every verdict is logged per image with its tier (automatic / manual / redo) and reason.
- Mutation checks: break the rule, the suite must go red.

## Order of work (highest impact first)

1. Fill empty view cells with T1 references (generate per cell, owner approves by eye), then per-cell face gates.
2. Asymmetry markers per cell (tattoo side, hair parting) with a held-out set.
3. Proportion ratios from pose on T0 references.
4. Body-surface tattoo map (CC0 body) → computed visibility.
5. Skin ΔE; video physiology gates.

## Calibrating the pitch bands (2026-12-21)
The Face Landmarker matrix under-reads tilt when the camera is above the face. Measured on AFLW2000-3D
(public research set, non-commercial licence; not redistributed here), near-frontal faces (|yaw|<25, |roll|<20),
n=1012, split half/half:

| side | slope (read / true) | true 15 deg reads as |
|---|---|---|
| camera above | 0.79 | +11.5 relative |
| camera below | 1.06 | -15.5 relative |

Held-out half, "from above" cell: threshold +15 caught 60% of true-above faces (3% false), +11.5 caught 84%
(9% false), accuracy 87% -> 89%. Per-image error is about +-5 deg in true angle, so a reading within a few degrees
of the band is "edge" and needs a human look. Use `pitch_cell(..., band_up=UP_BAND_CALIBRATED)`.
Reproduce: `python scripts/calibrate_pitch.py <AFLW2000 folder> <face_landmarker.task> out.json` (only reads .jpg/.mat;
never run the dataset's bundled code). A cell's angle must come from this tool, never from a generator's own claim.
