"""Lock manifest: pin a character's master reference files by sha256 so no agent or generator can silently swap them."""
import hashlib
import json
import os
from dataclasses import dataclass


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class LockedFile:
    path: str          # relative to the manifest root
    sha256: str
    role: str
    face_gallery: bool = True   # False for views without a face (e.g. back view)


def create(root: str, entries: list[dict], lock_id: str, version: str, locked_by: str) -> dict:
    """entries: [{"path": ..., "role": ..., "face_gallery": bool}] -> manifest dict (paths relative to root)."""
    files = []
    for e in entries:
        p = os.path.join(root, e["path"])
        files.append({"path": e["path"].replace("\\", "/"), "sha256": sha256_file(p), "role": e.get("role", ""),
                      "face_gallery": bool(e.get("face_gallery", True))})
    return {"id": lock_id, "version": version, "locked_by": locked_by, "files": files,
            "rules": ["Locked files are never edited; a new version is a new manifest plus a recorded decision.",
                      "Every generated image is scored against the gallery built from these files before use.",
                      "Generators are executors only; the verdict comes from the gates."]}


def verify(root: str, manifest: dict) -> list[str]:
    """Return a list of problems (empty = all locked files present and unchanged)."""
    problems = []
    for f in manifest["files"]:
        p = os.path.join(root, f["path"])
        if not os.path.exists(p):
            problems.append(f"missing: {f['path']}")
        elif sha256_file(p) != f["sha256"]:
            problems.append(f"changed: {f['path']}")
    return problems


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        m = json.load(fh)
    # accept the Indonesian field names used in the first production vault
    if "berkas" in m and "files" not in m:
        m["files"] = [{"path": b["path"], "sha256": b["sha256"], "role": b.get("peran", ""),
                       "face_gallery": b.get("galeri_wajah", True)} for b in m["berkas"]]
    return m
