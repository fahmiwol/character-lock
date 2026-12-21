---
id: ARS-002
jenis: arsitektur
judul: "Anatomy gate: female body proportions from silhouette, rig and anthropometry"
status: aktif
cluster: harness
terkait: [method-360, playbook-karakter, workflow-tambal-lokal]
dibuat: 2026-12-22
diubah: 2026-12-22
---

# Anatomy gate: female body proportions from silhouette, rig and anthropometry

Built on the first production vault (22 Dec 2026). Sheets that passed the identity and tattoo gates were still
rejected by the owner three times: "too heavy", "shoulders/chest broad like a man", and, after local fixes stacked on
one image, "strange, all of it"; finally "draw straight lines from the reference: the body is not proportional".
Every one of those complaints turned out to be a measurable ratio. This document fixes the definitions, the
calibration and the runflow so the next character starts with the gate instead of reaching it by rejection.

## 1. Measurements (module `character_lock.anatomy`, CLI `anatomy`)

Inputs: MediaPipe Pose Landmarker keypoints + person segmentation mask (`marks.Pose(segmentation=True).body()`).
`sh`, `hp`, `kn`, `an` = mean y of shoulders, hips, knees; lowest ankle. `top` = first mask row (head top, hair incl.).

| Name | Formula | What it catches |
|---|---|---|
| D/H | median mask run through the hip midline at t = 0, 0.04, 0.08 of sh->hp, divided by H = an - sh | broad shoulders ("like a man") |
| C/H | same at t = 0.26, 0.30, 0.34 | broad upper chest |
| W/H | same at t = 0.55, 0.60, 0.65 | heavy waist |
| B/H | same at t = 0.98, 1.03, 1.08 | wide hips |
| D/B | D / B | shoulder-to-hip balance (the sex cue) |
| hip_frac, knee_frac | (y - top) / (an - top) | low waist, short legs |
| thigh_calf | (kn - hp) / (an - kn) | short calves (knee too low) |

H for widths excludes hair (shoulder to ankle). Arms glued to the torso merge into one run; the module flags
`merged_torso` and reports widths as unmeasurable instead of passing them.

## 2. Calibration

### 2.1 Anthropometry (measured, secondary table)
ANSUR II 2012 (US Army, NATICK/TR-15/007), read from the NC State Ergonomics Center summary tables
(ergocenter.ncsu.edu, 01-Anthropometry-Summary-Tables.pdf); the primary DTIC report was not reachable (403).

| Dimension (cm) | Women mean (SD) | Men mean (SD) |
|---|---|---|
| Bideltoid breadth | 45.0 (2.9) | 50.9 (3.3) |
| Biacromial breadth | 36.5 (1.8) | 41.5 (1.9) |
| Hip breadth, standing | 35.3 (2.7) | 34.4 (2.4) |

Derived: bideltoid/hip 1.275 (women) vs 1.480 (men); biacromial/hip 1.034 vs 1.207. Shoulders differ ~12 %, hips
almost not at all: the cue is the ratio, not narrow shoulders alone. Waist-to-hip ratio (Hughes & Gallup 2003, n=116):
women 0.77, men 0.86. Q-angle and carrying-angle differences are too small and overlapping to gate on.

### 2.2 Rig (CC0 Blender Studio "Human Base Meshes" v1.4.1, realistic female and male)
The bundle has no armature; each primitive body piece has its origin at its joint, so origins act as the rig
(`scripts/rig/joint_pivots.py`):

| | Height m | Shoulder joints m | Hip joints m | Chest piece m | Pelvis piece m |
|---|---|---|---|---|---|
| Female | 1.640 | 0.331 | 0.185 | 0.296 | 0.337 |
| Male | 1.690 | 0.428 | 0.176 | 0.408 | 0.329 |

Shoulder-joint/height 0.202 vs 0.253; chest/pelvis 0.88 vs 1.24.

### 2.3 Same estimator on rendered rigs (`scripts/rig/render_base_mesh.py`, front view)

| | D/B | D/H | knee_frac | thigh_calf |
|---|---|---|---|---|
| Female mesh | 1.24 (deltoid/hip mask 1.30 at the older row choice) | 0.354 | 0.769 | 1.13 |
| Male mesh | 1.43 (1.50) | 0.400 | 0.782 | 1.16 |

The rendered female/male gap in the shoulder/hip silhouette ratio (1.30 vs 1.50) reproduces the anthropometric gap
(1.28 vs 1.48): the mask-based ratio measures the right thing. Landmark-only shoulder/hip distance does NOT separate
(1.72 vs 1.81): the estimator places male hip landmarks wider; use mask widths, not landmark spans.

### 2.4 The character's own references set the band
A specific character is not the population mean. The approved body references for the first character measured
D/H 0.345-0.364 (population female mean 0.354), knee_frac 0.737-0.777, thigh_calf 0.92-1.10. Rejected sheets:
D/H 0.368 ("broad"), 0.290 after a 20 % shoulder warp ("strange"); thigh_calf 1.15-1.21 ("not proportional").

## 3. Bands and pre-registration
Bands are a JSON file (`{"D/H": {"pass": [lo, hi], "edge": m or [below, above]}, ...}`) built from the approved references and frozen
(dated, committed) before any candidate is measured; a later change is a dated amendment that only applies to images
measured after it. Verdict per measure: pass, edge (inside the margin: the owner's eye decides), fail, unmeasurable;
the worst wins; an empty band set is unmeasurable (fail-closed). `anatomy --bands` exits 1 on fail or unmeasurable; keys starting with `_` are comments.

Use the front view as the gate. In three-quarter view the female/male gap shrinks (panel estimate: from 0.21 to 0.13
at 45 degrees yaw), so 3/4 is report-only and judged by eye.

## 4. What the gate does not see (eye check stays)
Shoulder slope and trapezius height (hair down covers the contour), clavicle line, deltoid shape, ribcage taper,
pelvic tilt, fat placement, muscle shading. Two independent model panels agreed on this list.

## 5. Runflow
1. Body references approved by the owner (>= 3 standing, full body, arms clear of the torso; 10+ is better).
2. `anatomy` on the references -> bands JSON -> commit (pre-registration).
3. Generate the full sheet in ONE pass per view from face + body + tattoo references (no stacked local fixes).
4. `anatomy --bands` on every front candidate; identity gate; tattoo-side eye check; send only pass/edge.
5. Owner decides; record the choice in the preference log.

Lesson: three local corrections stacked on one image each passed their own gate and the whole body still read
"strange". Use `reshape-slim` for one moderate correction; regenerate when the body needs several.

## 6. Limits
Pilot band from 3-4 references. Low-resolution references (266x400) measured natively differ by ~0.003 in D/H from
upscaled runs. Hair and loose clothing widen the mask. Camera pitch changes vertical fractions (about 4 % at 15
degrees). No published validated 2D shoulder-hip classifier was found (learned models 66-81 %).
