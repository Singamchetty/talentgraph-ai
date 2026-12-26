"""Resume search (the Milestone 2 RAG tool), extended from one PDF to a whole folder.

Resumes are split by section, embedded with Cohere and searched by cosine
similarity. Vectors are cached on disk by content hash, so only new or edited
resumes cost an API call. Without embeddings the index still works on keywords.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

from fs_tools import list_files, read_file
from llm import EMBED_DIMENSION, EMBED_MODEL, LLMError
from scoring import _pattern, parse_resume, scoring_text, skill_terms

RESUME_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
SAMPLE_FOLDER, UPLOAD_FOLDER = "resumes", "uploads"
CACHE_PATH = Path("data/resume_vectors.npz")
MAX_CHUNK_CHARS = 1500
RRF_K = 60  # standard constant for reciprocal rank fusion
MODES = ("keyword", "semantic", "hybrid")


def candidate_id(filename: str) -> str:
    stem = Path(filename).stem.lower()
    return re.sub(r"[^a-z0-9]+", "_", stem.removeprefix("resume_")).strip("_")


class ResumeIndex:
    def __init__(self, llm=None, cache_path: Path | None = CACHE_PATH):
        self.llm = llm
        self.cache_path = cache_path
        self.resumes: dict[str, dict] = {}
        self.skipped: list[str] = []
        self.note = ""  # set when semantic search is unavailable
        self._chunks: list[dict] = []
        self._vectors: np.ndarray | None = None
        self._queries: dict[str, np.ndarray] = {}
        self._tiebreak: dict[str, str] = {}

    def load(self) -> None:
        """Read every resume and embed any chunk that is not cached yet."""
        self.resumes, self.skipped, self._chunks = {}, [], []
        self._vectors, self.note = None, ""
        files = list_files(SAMPLE_FOLDER)
        if Path(UPLOAD_FOLDER).is_dir():
            files += list_files(UPLOAD_FOLDER)
        for f in files:
            if f.get("success") is False:
                raise FileNotFoundError(f["error"])
            if f["extension"] not in RESUME_EXTENSIONS:
                continue
            doc = read_file(f["path"])
            if not doc["success"] or not doc["content"]:
                self.skipped.append(f["name"])
                continue
            cid = candidate_id(f["name"])
            if cid in self.resumes:  # e.g. jane.pdf and jane.docx
                cid = f"{cid}_{f['extension'].lstrip('.')}"
            resume = parse_resume(cid, f["path"], doc["content"])
            if not resume["sections"]:  # no recognisable headings: treat the body as experience
                resume = parse_resume(cid, f["path"], _with_heading(doc["content"]))
            self.resumes[cid] = resume
            # Ties are broken by resume content. Using the id would favour names early in the alphabet.
            self._tiebreak[cid] = hashlib.sha256(scoring_text(resume).encode()).hexdigest()
            for name, body in resume["sections"].items():
                for i in range(0, len(body), MAX_CHUNK_CHARS):
                    self._chunks.append({"id": cid, "section": name,
                                         "text": f"{name}: {body[i:i + MAX_CHUNK_CHARS]}"})
        self._embed()

    def refresh(self) -> None:
        """Read the folders again at the next use, after a resume is added or removed."""
        self.resumes = {}

    def _embed(self) -> None:
        if not self.llm or not self._chunks:
            self.note = "keyword search only"
            return
        keys = [hashlib.sha256(f"{EMBED_MODEL}|{EMBED_DIMENSION}|{c['text']}".encode()).hexdigest()
                for c in self._chunks]
        cache = self._read_cache()
        missing = {k: c["text"] for k, c in zip(keys, self._chunks) if k not in cache}
        if missing:
            try:
                cache.update(zip(missing, self.llm.embed(list(missing.values()), "search_document")))
            except LLMError as exc:
                self.note = f"keyword search only: {exc}"
                return
        vectors = np.array([cache[k] for k in keys], dtype="float32")
        if missing and self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.cache_path, keys=np.array(keys), vectors=vectors)
        self._vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)

    def _read_cache(self) -> dict:
        if not self.cache_path or not self.cache_path.exists():
            return {}
        try:
            with np.load(self.cache_path, allow_pickle=False) as data:
                return dict(zip(data["keys"].tolist(), data["vectors"]))
        except (OSError, ValueError, KeyError):
            return {}  # unreadable cache: rebuild it

    # ----------------------------------------------------------------- search
    def _semantic(self, query: str) -> list[dict]:
        """Best chunk per resume, most similar first."""
        if self._vectors is None:
            return []
        if query not in self._queries:
            try:
                self._queries[query] = np.array(self.llm.embed([query], "search_query")[0], dtype="float32")
            except LLMError as exc:
                self.note = f"keyword search only: {exc}"
                return []
        self.note = ""
        q = self._queries[query]
        scores = self._vectors @ (q / max(float(np.linalg.norm(q)), 1e-9))
        best: dict[str, dict] = {}
        for i in np.argsort(-scores):
            chunk = self._chunks[int(i)]
            best.setdefault(chunk["id"], {**chunk, "similarity": round(float(scores[i]), 3)})
        return list(best.values())

    def _keyword(self, skills: list[str]) -> dict[str, int]:
        """How many of the skills each resume mentions, leaving out resumes with none."""
        patterns = [[_pattern(t) for t in skill_terms(s)] for s in skills]
        hits = {}
        for cid, resume in self.resumes.items():
            text = "\n".join(resume["sections"].values())
            count = sum(any(p.search(text) for p in group) for group in patterns)
            if count:
                hits[cid] = count
        return hits

    def search(self, query: str, skills: list[str] | None = None, top_k: int = 30,
               mode: str = "hybrid") -> list[dict]:
        """Fuse the semantic and keyword rankings. ``mode`` can isolate one, for evaluation."""
        semantic = self._semantic(query) if mode != "keyword" else []
        words = skills or [w for w in re.findall(r"[\w+#.]{2,}", query) if w.lower() not in _STOP]
        fused: dict[str, float] = {}
        for scores in ({c["id"]: c["similarity"] for c in semantic},
                       self._keyword(words) if mode != "semantic" else {}):
            for cid, rank in _ranks(scores).items():
                fused[cid] = fused.get(cid, 0) + 1 / (RRF_K + rank)
        chunks = {c["id"]: c for c in semantic}
        top = sorted(fused, key=lambda c: (-round(fused[c], 12), self._tiebreak[c]))[:top_k]
        return [{"candidate_id": cid, "name": self.resumes[cid]["name"],
                 "similarity": chunks.get(cid, {}).get("similarity"),
                 "excerpt": chunks[cid]["text"][:300] if cid in chunks else ""} for cid in top]


_STOP = set("a an and any are at candidate candidates experience find for from have in is me of on or "
            "people resume resumes show some that the to who whose with year years".split())


def _ranks(scores: dict[str, float]) -> dict[str, int]:
    """Rank by score, with equal scores sharing a rank."""
    position = {}
    for i, value in enumerate(sorted(scores.values(), reverse=True), start=1):
        position.setdefault(value, i)
    return {cid: position[value] for cid, value in scores.items()}


def _with_heading(text: str) -> str:
    first, _, rest = text.partition("\n")
    return f"{first}\nEXPERIENCE\n{rest or first}"
