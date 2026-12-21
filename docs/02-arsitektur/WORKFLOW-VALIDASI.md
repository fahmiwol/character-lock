---
id: workflow-validasi
jenis: arsitektur
judul: "Validation workflow and formulas (reusable runtime)"
status: aktif
cluster: harness
terkait: [method-360, playbook-karakter]
dibuat: 2026-12-20
diubah: 2026-12-22
---

# Validation workflow and formulas (reusable runtime)

Measured on the first character vault (20 Dec 2026). Every number below is from a real run; thresholds are
pre-registered and change only by a dated amendment validated on a fresh held-out set.

## 1. Loop per round
```
brief (per view cell, plain direction words) -> generator -> measure -> 3-state verdict -> owner eye -> inventory
```
1. `cli verify` the lock manifest first (sha256 of every lock file). Broken lock = stop.
2. Generate. A call that times out may still have written files: list the folder before re-running.
3. Measure each image: head pose (3D), face size, face score, marks, body.
4. Verdict per image: MATCH / NO MATCH / CANNOT JUDGE (never "fail" when the gate cannot see).
5. Cross-validate new references before they become references (section 4).
6. Inventory: path + sha256 + tier + cell + numbers + verdict, in the vault ledger. Owner eye rating is a
   separate field; a machine verdict never replaces it.

## 2. Formulas
Face (SFace 128-d, L2-normalised embeddings):
- `centroid = normalise(mean(gallery))`; `score = e . centroid` (cosine).
- Leave-one-out: `loo_i = e_i . normalise(mean(gallery without i))`.
- Threshold pick: highest t with all known-wrong `< t` and `>= 90%` of LOO `>= t` (first vault: 0.65).
- Cast margin: `margin = score_character - max_k score_cast_k`; first vault new references: +0.18..+0.32.

Video (per-person tracks, 4 samples/s): accept if `median >= 0.55`, `p10 >= 0.45`, no run of `>= 3` samples
`< 0.45`, face share `>= 30%`. Tracks: IoU >= 0.3 or embedding >= 0.35, max gap 2 samples; a whole track is
assigned to the nearest cast centroid.

Head pose (`headpose.py`, MediaPipe Face Landmarker matrix R):
- `pitch = atan2(R21, R22)`, `yaw = asin(-R20)`, `roll = atan2(R10, R00)` in degrees.
- `pitch_rel = pitch - median(pitch of frontal T0)` (raw frontal reads about +21 deg).
- Cells: yaw `< -20` hadap-kiri, `> 20` hadap-kanan (image terms); pitch_rel `> 15` atas, `< -15` bawah.
- 5-point ratio pitch is REJECTED: a clear from-below shot read level.
- Command: `character-lock pose --models DIR --frontal <T0 frontal> [--reader full|hybrid] <targets>` prints the
  reader, `rel`, cell and a `tepi` flag (within 3 deg of the upper band: needs the owner's eye).
- `--reader hybrid` (amendment kal7, 21 Dec 2026, passed on AFLW2000-3D held-out half; in force only when the owner
  accepts it): full-image reading when it finds exactly one face, else the landmarker on a 1.6x YuNet crop with its
  OWN frontal baseline and band (`UP_BAND_MPC` = +11.4). Proxy: long hair at 35-45 deg 20/20 vs 1/14 full image.

Pre-gates (cannot judge): inter-eye distance `< 40 px`; `|yaw| > 60` -> face embedding unreliable, judge by
marks + owner eye; no body pose -> marks cannot judge.

Marks (tattoo) v0: inside the eroded skin surface of each arm zone, `colour_ratio <= 0.002` on all zones and
`ink_edges >= 0.018` on the left forearm; presence rules skipped on far-side limbs
(`turn < 0.55` and limb z behind by `> 0.3`). v0.2 amendment NOT valid (3/8 false fails on fabric/foliage).

## 3. Reference tiers
- T0: real photos and lock files. T1: generated, cross-validated AND owner-approved (or owner-delegated).
- Mirroring is allowed for the face embedding only, never for marks, hair parting, moles or jewellery.

## 4. Cross-validation before a new reference is accepted
Per candidate and per cell:
1. Within-cell LOO between candidates (first vault: 0.87-0.94).
2. Known-wrong faces against the cell centroid (max 0.48-0.64): must stay clearly below the within-cell LOO.
3. Cast margin positive and large.
4. **Merge test**: add candidates to the main gallery and re-score known-wrong faces. If any crosses the
   threshold, DO NOT merge; keep per-cell galleries. First vault: merging lifted one rejected face 0.639 -> 0.683.
5. Owner eye. Reject cells where the face is not identifiable (top-of-head shots).

Per-cell gates stay "not in force" until set A (tune) / sealed set B (verdict) give FRR/FAR with
Clopper-Pearson bounds; n = 3 per cell is not enough.

## 5. Generator brief rules (measured)
- Directions in image terms ("facing image LEFT"), never subject left/right.
- From above/below: the CAMERA moves; head upright, eyes to the horizon past the lens. A subject looking up into
  a high camera is a frontal face and adds nothing to the "above" cell.
- Cinematic positions (aerial, drone, ant view, dutch, OTS, POV, ECU, wide) are content shots, not identity
  references: small faces are CANNOT JUDGE; check hair, outfit, body proportion and mark side by eye.
