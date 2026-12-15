"""Steps 3, 4 & 5 - Embeddings (Sentence Transformers), FAISS index, and hybrid retrieval."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# FAISS is the primary index. Some locked-down machines (Windows Application Control) block its
# native DLL, so we fall back to an exact NumPy cosine search that returns identical results
# to FAISS IndexFlatIP. Set RAG_DISABLE_FAISS=1 to force the fallback.
try:
    if os.getenv("RAG_DISABLE_FAISS") == "1":
        raise ImportError("FAISS disabled by RAG_DISABLE_FAISS")
    import faiss
except (ImportError, OSError):
    faiss = None
from rank_bm25 import BM25Okapi

from .config import INDEX_DIR
from .data_loader import Document, fingerprint


@dataclass
class RetrievedChunk:
    document: Document
    score: float            # final (hybrid) score used for ranking, 0..1
    semantic_score: float   # raw cosine similarity
    keyword_score: float    # normalised BM25 score
    rank: int


_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an the is are was were of to in on for and or what which who how do does can i my me we our "
            "you your it at by be with from this that there any".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class Embedder:
    """Thin wrapper around SentenceTransformer that returns L2-normalised float32 vectors."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        # BGE models work best with an instruction prefix on the query side.
        self.query_prefix = "Represent this sentence for searching relevant passages: " if "bge" in model_name.lower() else ""

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")

    def encode_query(self, text: str) -> np.ndarray:
        vec = self.model.encode([self.query_prefix + text], normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vec, dtype="float32")


class NumpyIndex:
    """Exact inner-product index (same maths as faiss.IndexFlatIP) used when FAISS is unavailable."""

    def __init__(self, vectors: np.ndarray):
        self.vectors = vectors
        self.d = vectors.shape[1]

    def search(self, q: np.ndarray, k: int):
        sims = (self.vectors @ q[0]).astype("float32")
        order = np.argsort(-sims)[:k]
        return sims[order][None, :], order[None, :]


class VectorStore:
    """FAISS inner-product index over normalised vectors (= cosine similarity) + BM25 for hybrid search."""

    def __init__(self, embedder: Embedder, documents: list[Document], cache: bool = True):
        self.embedder = embedder
        self.documents = documents
        self.fingerprint = fingerprint(documents, embedder.model_name)
        self.index = self._load_or_build(cache)
        self.bm25 = BM25Okapi([tokenize(d.text) for d in documents])

    # ----------------------------------------------------------------- index build / cache
    def _load_or_build(self, cache: bool):
        self.backend = "FAISS IndexFlatIP" if faiss is not None else "NumPy exact cosine (FAISS unavailable)"
        ext = "faiss" if faiss is not None else "npy"
        path = INDEX_DIR / f"{self.fingerprint}.{ext}"
        if cache and path.exists():
            return faiss.read_index(str(path)) if faiss is not None else NumpyIndex(np.load(path))

        vectors = self.embedder.encode_documents([d.text for d in self.documents])
        if faiss is not None:
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
        else:
            index = NumpyIndex(vectors)

        if cache:
            INDEX_DIR.mkdir(parents=True, exist_ok=True)
            if faiss is not None:
                faiss.write_index(index, str(path))
            else:
                np.save(path, vectors)
        return index

    @property
    def dimension(self) -> int:
        return self.index.d

    # ----------------------------------------------------------------- search
    def search(self, query: str, top_k: int = 4, alpha: float = 0.3) -> list[RetrievedChunk]:
        """Hybrid search: score = (1 - alpha) * cosine + alpha * normalised BM25.

        alpha = 0 -> pure semantic (FAISS only). Keyword matching helps with exact
        terms such as names, codes and numbers that embeddings sometimes blur.
        """
        n = len(self.documents)
        if n == 0:
            return []
        q = self.embedder.encode_query(query)
        # Search all docs (datasets here are small) so both signals can be fused fairly.
        sims, ids = self.index.search(q, n)
        semantic = np.zeros(n, dtype="float32")
        semantic[ids[0]] = sims[0]

        keyword = np.zeros(n, dtype="float32")
        if alpha > 0:
            raw = np.asarray(self.bm25.get_scores(tokenize(query)), dtype="float32")
            if raw.max() > 0:
                keyword = raw / raw.max()

        final = (1 - alpha) * semantic + alpha * keyword
        order = np.argsort(-final)[:top_k]
        return [
            RetrievedChunk(
                document=self.documents[i],
                score=float(final[i]),
                semantic_score=float(semantic[i]),
                keyword_score=float(keyword[i]),
                rank=r + 1,
            )
            for r, i in enumerate(order)
        ]


def clear_cache() -> int:
    removed = 0
    if INDEX_DIR.exists():
        for f in INDEX_DIR.iterdir():
            f.unlink()
            removed += 1
    return removed
