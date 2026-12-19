# Vision review rubric (producer · director · camera operator)

Machine gate first, then eyes. Any FAIL in A or B = discard and regenerate. C and D scored 1–5.

## A. Machine gate
- `character-lock verify` = OK (masters unchanged).
- `character-lock score` centroid_cos ≥ calibrated threshold.

## B. Identity (all must be YES; compare side by side with the locked masters)
1. Face shape, brows, eyes, lips match; apparent age and makeup match the character sheet.
2. Hair colour and length match (styling may change when the shot asks for it).
3. Body proportions match the full-body master.
4. Tattoos/marks — only zones whose skin is VISIBLE in this shot: same side, same position, same motif, same ink age;
   no new marks, none missing, none mirrored.
5. Wardrobe within the character's allowed scope.

## C. Camera (1–5)
9:16 composition with text-safe margins · plausible focal length (no face distortion) · focus/depth · light direction and
colour temperature consistent with the set · hands and fingers correct · no artefacts (plastic skin, merged jewellery, odd teeth).

## D. Director / producer (1–5)
Expression fits the beat and the persona · natural gesture · believable location · continuity of wardrobe and props
between shots · publishable for the channel.

Pass = A and B all pass, mean(C, D) ≥ 4. Log one JSON line per file: file, gate score, failed B items, C, D, note.
