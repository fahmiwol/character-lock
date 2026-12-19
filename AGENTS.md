# AGENTS.md — character-lock

Satu berkas aturan untuk semua agen (Claude, Codex, Cursor, Copilot, Gemini, Ollama, agen server).
Struktur mengikuti Standar Proyek Tiranyx v1 (profil `ai`). Jaga berkas ini < 150 baris.

## Mulai sesi
1. Bila tersedia, panggil Omiga: `brain_context` (task + project "character-lock").
2. Baca `docs/09-log/HANDOFF.md` → `docs/00-NORTH-STAR.md` → `docs/INDEX.md` → dokumen yang relevan saja.

## Peta
- `docs/00-NORTH-STAR.md` arah (LOCK) · `docs/INDEX.md` peta per cluster (dibangkitkan)
- `docs/01-riset` … `docs/07-keputusan`: satu dokumen per riset/arsitektur/cluster/PRD/epic/fungsi/keputusan
- `.agents/skills/<nama>/SKILL.md` prosedur yang bisa diulang
- `docs/08-ops` runbook & error · `docs/09-log` jurnal & handoff

## Perintah
- Dokumen baru: `node <standar>/buat.mjs tambah <jenis> "judul"` (jangan buat id manual)
- Setelah mengubah dokumen: `node <standar>/buat.mjs indeks` lalu `cek`
- Test: (isi perintah test proyek)

## Aturan
- Satu hal, satu berkas. Cari yang sudah ada sebelum membuat baru; jangan buat berkas kedua untuk hal yang sama.
- Mandatory loop: catat → uji → iterasi → review → push → deploy → verifikasi live → catat.
- Tandai ADA/TIDAK ADA, NYATA/STUB, "belum diuji". Commit ≠ live.
- Rahasia tidak pernah di repo, dokumen, atau chat. Hook: `git config core.hooksPath .githooks`.
- Akhir sesi: perbarui HANDOFF.md + CHANGELOG.md; temuan → dokumen + skill (bila berulang) + `brain_learn`.
- Bahasa: komunikasi Indonesia, komentar kode Inggris.
