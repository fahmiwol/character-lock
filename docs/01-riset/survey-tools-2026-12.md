---
id: RISET-001
jenis: riset
judul: Licence-checked tool survey for character identity locking (Dec 2026)
status: draft
cluster: identitas
terkait: []
dibuat: 2026-12-20
diubah: 2026-12-20
---

# Tool survey (licences read from primary LICENSE files / model cards, 20 Dec 2026)

| Need | Tool | Code / weights | Verdict |
|---|---|---|---|
| Face embedding gate | OpenCV Zoo SFace + YuNet | Apache-2.0 / MIT | ADOPT (used here) |
| Second face gate | AuraFace-v1 | tagged Apache-2.0; training data not audited | TRY, calibrate separately |
| LoRA training | ostris/ai-toolkit | MIT, active Dec 2026 | ADOPT |
| LoRA training | musubi-tuner | no LICENSE file | SKIP until licensed |
| LoRA training | OneTrainer | AGPL-3.0 | SKIP for closed pipelines |
| Multi-reference edit | FLUX.2 klein 4B | Apache-2.0 / Apache-2.0 | TRY multi-ref (1-ref, 6 GB: 0/9 pass) |
| Multi-reference edit | Qwen-Image-Edit-2511 | Apache-2.0 / Apache-2.0 | TRY on rented GPU |
| Body/pose for marks | SAM2, DWPose | Apache-2.0 code; weights not yet checked | TRY after weight licence check |
| Body/pose for marks | Sapiens | CC BY-NC 4.0 | SKIP (non-commercial) |
| Image-to-video | Wan2.2 TI2V-5B | Apache-2.0 / Apache-2.0, ≥24 GB | ADOPT on rented GPU |
| Identity adapters | PuLID, InstantID, IP-Adapter FaceID | depend on InsightFace weights (non-commercial) | SKIP |

No active open-source repo was found for pose-following tattoo transfer; it has to be built (decal + mask + keypoints).
