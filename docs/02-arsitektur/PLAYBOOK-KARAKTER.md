---
id: playbook-karakter
jenis: arsitektur
judul: "Character playbook: idea -> character sheet -> gates -> harness -> runtime"
status: aktif
cluster: harness
dibuat: 2026-12-21
diubah: 2026-12-22
---

# Character playbook (end to end)

One path for any new character (a real person with consent, or a synthetic one), built from the first production
vault (20-21 Dec 2026). Every step names its tool and the measured lesson behind it. Detail lives in:
`METHOD-360.md` (view sphere, anatomy, statistics), `WORKFLOW-VALIDASI.md` (formulas and thresholds),
`WORKFLOW-TAMBAL-LOKAL.md` (local patch), `ARS-001` (head-pose calibration).

## 0. Rules that never change

1. A real person's face/body only with written consent; no sexual content in any view; photos, embeddings and
   LoRAs never go to public repos or to services that train on uploads (see the privacy matrix, section 6).
2. Thresholds are fixed before the data; a change is a dated amendment that must pass a fresh held-out set.
3. Generated images enter the reference set only after the owner approves them by eye (no circular gates).
4. A machine gate proves a narrow fact (same person, nothing changed outside a zone, mark on the right side).
   The owner's eye decides quality. Record both.
5. Approved files are pinned by sha256; a new version is a new file plus a recorded decision.

## 1. Idea -> character bible

Write one file per character (private vault): identity (name, age range, look), wardrobe set, **marks map**
(each tattoo/mole/scar: body location, motif, style, colour, and asymmetric rules in the character's own sides),
voice and personality, consent record, hard limits. Give every mark an id (R1, L4, C1 ...).

Lesson: sides must be written twice when briefing a generator - in body terms (character's right) AND image terms
(left of the image when facing the camera). A mirrored selfie in the references flipped a chest tattoo; removing it
and stating the rule in image terms fixed it on the first try.

## 2. Lock the references (T0)

`character-lock lock --root VAULT --out manifest.json` then `verify` before every round. Measure view coverage
(`coverage`): a gate exists only where a cell has >= 3 references.

## 3. Character sheet

Views: front, three-quarter left and right, profile left and right, back. Two wardrobes: the canon outfit, and a
**modest marks outfit** (tank top + shorts) so every tattoo and the body shape can be checked without nudity.
One image per view, each generated from the T0 references (not chained from another generated image).

**Body shape is a gate, not a detail.** Write the body in the bible with an owner-approved body reference (photos or
renders of the intended proportions) and check every full-body sheet against it before handing it over. A sheet that
got the tattoos right was still rejected as "too heavy" because nobody compared the silhouette with the canon.

Generator choice (measured): for identity, a strong closed editor kept the face 24/24 (median 0.812) where an
open 4B model kept it 5/24. For a body zone without the face, the free local open model drew the motif more
faithfully than the closed editor. Route by job, not by brand.

## 4. Gates (in this order)

| Gate | Tool | Pass rule | Status |
|---|---|---|---|
| Identity | `score` / vault gallery | centroid cosine >= threshold set by `build` (reject-all-wrong rule) | ADA |
| View cell | `pose` | per cell; the "camera above" cell is judged by eye (machine band caught 0/15 owner labels) | ADA, upper cell manual |
| Marks | `marks` | presence + side per visible zone | ADA v0 |
| Local fix | `patch-crop` / `patch-stitch` | 0 pixels changed outside the zone, base sha pinned | ADA |
| Owner eye | blind label sheet (codes shuffled, sealed map) | owner decision recorded before any machine reading | ADA (process) |

Local fix recipe for an added or faint tattoo part: zone `--shape kite --skin-only`, 3 independent candidates,
stitch with `--mode add-ink --heal`, compare v-old | candidates in one sheet, owner picks.

Body fix recipe (when only the silhouette is wrong): arms by a smooth monotone local warp from the outer side
(tattoos are compressed, not redrawn; face rows unchanged), waist-to-calf by a strong closed editor given the base
image plus the body reference, stitched back with `patch-stitch` on a zone that starts high enough to cover the
torso sides and excludes the arms with a narrow band. A small open editor (4B) either ignores "slimmer" or, given a
full-body reference on a lower-body crop, draws a whole tiny person inside the zone: the outside-zone gate still
passes, so the owner's eye on the stitched result is required.

## 5. Harness

- Pre-registration before data (hypothesis with two failure directions, thresholds, stop rule, power simulation;
  stop early when the best case cannot win - a 48-image calibration was cancelled at P(win) <= 0.44).
- Blind labelling: random codes, sha256-sealed code map committed before the owner labels.
- Every rule in a gate has a mutation test (restore files in try/finally - a mutation script that crashed once
  left a mutant in the code).
- Preference log: every candidate (path, sha256, gate numbers, Claude's pick, owner's decision) is appended to a
  JSONL file. It is the training set for an automatic ranker later; gate numbers alone did not rank motif quality
  (the edge metric ranked the worse motif higher).

## 6. Runtime

| Path | What | Cost | Privacy for a real person |
|---|---|---|---|
| Local GPU (stable-diffusion.cpp Vulkan + FLUX.2 klein 4B GGUF Q8 + Qwen3-4B Q8 + FLUX.2 VAE) | image edit, 60-117 s per 672x1024 candidate on a 6 GB laptop GPU | free | stays on the machine (preferred) |
| `scripts/editors/sdcpp_edit.py` | adapter: crop as first reference, seeds = candidates, run log with model sha256 | - | - |
| Closed editor via a coding agent (image_gen) | identity-critical sheets | subscription | check the account's training setting first |
| Notebook GPU (Colab) | batch / training on synthetic or public data | subscription | its FAQ bans deepfakes: synthetic faces only |
| Hosted video/image studios | motion, talking clips | credits | consumer tiers may train on uploads or take a licence: synthetic faces only unless switched off and verified |

Licences checked before download: FLUX.2 klein 4B Apache-2.0; Qwen3-4B Apache-2.0; FLUX.3 Image Klein uses a
community licence with a revenue cap and a gated repo (owner decides before use).

## 7. Runflow (one character, one round)

1. `verify` T0 -> 2. brief per view (sides in image terms) -> 3. generate (one attempt per image per round) ->
4. identity + marks + pose gates -> 5. local patch for faint/wrong zones -> 6. blind sheet -> 7. owner decision ->
8. pin approved files (sha256 manifest) + decision record + preference log -> 9. next round only for what failed.

## 8. Open (RENCANA)

- Ranker trained on the preference log (needs ~100 owner decisions).
- Per-cell galleries for profile and back views.
- Image-to-video for a real person on owner hardware: no measured path on a 6 GB GPU yet.
