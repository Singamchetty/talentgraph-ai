"""The resume library shown in the app: list, add and remove resumes.

Uploads go to ``uploads/``, which git ignores, so real resumes are never
committed next to the fictional samples in ``resumes/``.
"""

from __future__ import annotations

import re
from pathlib import Path

from fs_tools import read_file
from rag import RESUME_EXTENSIONS, SAMPLE_FOLDER, UPLOAD_FOLDER, ResumeIndex, candidate_id

MAX_UPLOAD_BYTES = 5_000_000


def load_resumes() -> dict[str, dict]:
    """Parse every resume locally (no Cohere calls)."""
    index = ResumeIndex()
    index.load()
    return index.resumes


def fingerprint() -> tuple:
    """Changes whenever a resume is added, edited or removed; used as a cache key."""
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size)
                 for folder in (SAMPLE_FOLDER, UPLOAD_FOLDER)
                 for p in sorted(Path(folder).glob("*")) if p.is_file())


def add_resume(filename: str, data: bytes) -> str:
    """Save one uploaded resume and return its path. Raises ``ValueError`` with a clear reason."""
    source = Path(filename.replace("\\", "/")).name
    extension = Path(source).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9]+", "_", Path(source).stem).strip("_")[:80]
    if extension not in RESUME_EXTENSIONS:
        raise ValueError(f"{source}: use a PDF, DOCX, TXT or MD file.")
    if not stem:
        raise ValueError(f"{source}: rename the file using letters or numbers.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"{source}: the file is over 5 MB.")
    name = stem + extension
    existing = {candidate_id(Path(path).name) for path, *_ in fingerprint()}
    if candidate_id(name) in existing:
        raise ValueError(f"{source}: a resume with this name is already in the library.")

    path = Path(UPLOAD_FOLDER) / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    doc = read_file(str(path))
    if not doc["success"] or not doc["content"]:
        path.unlink()
        raise ValueError(f"{source}: no readable text. It may be damaged or a scanned image.")
    return str(path)


def is_upload(resume: dict) -> bool:
    return Path(resume["file"]).parts[0] == UPLOAD_FOLDER


def remove_upload(resume: dict) -> None:
    """Delete an uploaded resume. Samples cannot be removed from the app."""
    if is_upload(resume):
        (Path(UPLOAD_FOLDER) / Path(resume["file"]).name).unlink(missing_ok=True)
