# Changelog — character-lock

Format: semver, tiap entri menulis WHY.

## 0.1.0 - 2026-12-19
- Proyek dibuat dengan Standar Proyek Tiranyx v1 (profil ai).

## 2026-12-20 — v0.1.0
- lock/verify (sha256 manifest), build (gallery + leave-one-out vs owner-rejected calibration), score (exit 1 on fail).
- WHY: in production a LoRA, a closed image service and 1-ref FLUX.2 klein all drifted from the locked face; a calibrated gate is the only stable part.
- Tests caught two calibration bugs before release: a 95% reject rule let one rejected face pass (now default 100%), and rounded candidates pushed the threshold above a true face (now exact values).
- Verified on the first real vault: same numbers as the private in-vault tool (17 faces, threshold 0.648).
