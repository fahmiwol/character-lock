from character_lock import lock


def test_lock_detects_changed_and_missing(tmp_path):
    (tmp_path / "a.png").write_bytes(b"one"); (tmp_path / "b.png").write_bytes(b"two")
    m = lock.create(str(tmp_path), [{"path": "a.png", "role": "front"}, {"path": "b.png", "role": "back", "face_gallery": False}],
                    "x", "1.0.0", "tester")
    assert lock.verify(str(tmp_path), m) == []
    (tmp_path / "a.png").write_bytes(b"ONE")
    (tmp_path / "b.png").unlink()
    assert lock.verify(str(tmp_path), m) == ["changed: a.png", "missing: b.png"]


def test_load_accepts_indonesian_manifest(tmp_path):
    p = tmp_path / "k.json"
    p.write_text('{"berkas":[{"path":"a.png","sha256":"x","peran":"depan","galeri_wajah":false}]}', encoding="utf-8")
    m = lock.load(str(p))
    assert m["files"][0] == {"path": "a.png", "sha256": "x", "role": "depan", "face_gallery": False}
