"""Retrieval over the knowledge base.

Primary: FAISS inner-product search over MiniLM sentence embeddings.
Fallback: TF-IDF cosine similarity (no torch / model download needed), used when the
embedding model cannot be loaded (e.g. memory limits on free hosting) or when
AHAI_RETRIEVER=tfidf.

Each hit carries title, URL and section reference for citation. When the best
score is below the backend's relevance threshold, ``search`` reports that the
evidence is insufficient instead of returning weak passages as support.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

from core import config
from knowledge_base.safety import scan_for_instructions

THRESHOLDS = {"faiss": 0.40, "tfidf": 0.10}


@dataclass
class RetrievalResult:
    query: str
    passages: list[dict]
    backend: str
    sufficient: bool
    note: str = ""


class Retriever:
    def __init__(self, index_dir=config.KB_INDEX_DIR, backend: str | None = None):
        self.index_dir = index_dir
        with open(index_dir / "chunks.jsonl", encoding="utf-8") as fh:
            self.chunks = [json.loads(line) for line in fh]
        for c in self.chunks:  # re-scan with current rules; never trust stored flags alone
            c["injection_flags"] = scan_for_instructions(c["text"])
        self.manifest = json.loads((index_dir / "manifest.json").read_text())
        wanted = backend or os.environ.get("AHAI_RETRIEVER", "faiss")
        self.backend = None
        if wanted == "faiss":
            try:
                import faiss
                from sentence_transformers import SentenceTransformer

                self.index = faiss.read_index(str(index_dir / "faiss.index"))
                self.model = SentenceTransformer(self.manifest["embedding_model"], device="cpu")
                self.backend = "faiss"
            except Exception as exc:  # pragma: no cover - environment dependent
                self.load_error = str(exc)
        if self.backend is None:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=1)
            self.matrix = self.vectorizer.fit_transform([f"{c['title']} {c['section']} {c['text']}" for c in self.chunks])
            self.backend = "tfidf"

    def _scores(self, query: str, k: int) -> list[tuple[int, float]]:
        if self.backend == "faiss":
            q = self.model.encode([query], normalize_embeddings=True).astype("float32")
            d, i = self.index.search(q, k)
            return [(int(ii), float(dd)) for ii, dd in zip(i[0], d[0]) if ii >= 0]
        qv = self.vectorizer.transform([query])
        sims = (self.matrix @ qv.T).toarray().ravel()
        top = np.argsort(-sims)[:k]
        return [(int(t), float(sims[t])) for t in top]

    def search(self, query: str, k: int = 5, max_per_source: int = 2) -> RetrievalResult:
        if not query or not query.strip():
            return RetrievalResult(query, [], self.backend, False, "Empty query.")
        hits, per_source = [], {}
        for idx, score in self._scores(query, k * 4):
            c = self.chunks[idx]
            if per_source.get(c["source_id"], 0) >= max_per_source:
                continue
            per_source[c["source_id"]] = per_source.get(c["source_id"], 0) + 1
            hits.append({**c, "score": round(score, 4)})
            if len(hits) >= k:
                break
        thr = THRESHOLDS[self.backend]
        relevant = [h for h in hits if h["score"] >= thr]
        if not relevant:
            return RetrievalResult(query, hits[:2], self.backend, False,
                                   "Insufficient evidence: no knowledge-base passage met the relevance "
                                   f"threshold ({thr}) for this query. Passages shown are low-relevance "
                                   "context only and must not be cited as support.")
        return RetrievalResult(query, relevant, self.backend, True)


def citation(p: dict) -> str:
    return f"{p['title']}, {p['section']}. {p['url']}"
