"""Lightweight RAG engine supporting .txt, .md, and .pdf manuals.

Includes:
  - Pure helper functions (`chunk_text`, `normalize_vectors`, `cosine_top_k`)
    that can be unit-tested offline without calling any external API.
  - SHA-256 fingerprint-based local embedding cache (`.rag_cache/`) so repeated
    runs skip redundant embedding requests.
  - Confidence-threshold filtering to reduce hallucinations on out-of-scope queries.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np


def chunk_text(text: str, source: str, chunk_size: int = 350, overlap: int = 50) -> list[dict[str, Any]]:
    """Split document text into overlapping chunks with stable source/chunk IDs."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = (text or "").strip()
    if not cleaned:
        return []

    chunks: list[dict[str, Any]] = []
    start = 0
    idx = 0
    step = chunk_size - overlap
    while start < len(cleaned):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(
                {
                    "chunk_id": f"{source}#c{idx}",
                    "source": source,
                    "text": piece,
                }
            )
            idx += 1
        start += step
    return chunks


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D array of embedding vectors safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("Expected a 2D array of embeddings.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-10, None)


def cosine_top_k(
    normalized_matrix: np.ndarray,
    query_vector: np.ndarray,
    chunks: list[dict[str, Any]],
    top_k: int = 3,
    min_score: float = 0.45,
) -> list[dict[str, Any]]:
    """Return top-k chunk matches meeting the minimum cosine similarity threshold."""
    if normalized_matrix.size == 0 or not chunks or top_k <= 0:
        return []

    q_vec = np.asarray(query_vector, dtype=np.float32)
    q_norm = max(float(np.linalg.norm(q_vec)), 1e-10)
    q_vec = q_vec / q_norm

    scores = normalized_matrix @ q_vec
    top_indices = np.argsort(scores)[::-1][:top_k]

    results: list[dict[str, Any]] = []
    for idx in top_indices:
        score = float(scores[idx])
        if score >= min_score:
            item = chunks[int(idx)]
            results.append(
                {
                    "chunk_id": item["chunk_id"],
                    "source": item["source"],
                    "score": round(score, 3),
                    "text": item["text"],
                }
            )
    return results


def keyword_retrieve(query: str, chunks: list[dict[str, Any]], top_k: int = 3) -> list[dict[str, Any]]:
    """Simple lexical fallback scorer for offline testing and keyword diagnostics."""
    terms = set(re.findall(r"[a-z0-9]+", (query or "").lower()))
    if not terms or not chunks:
        return []

    scored = []
    for item in chunks:
        haystack = set(re.findall(r"[a-z0-9]+", item["text"].lower()))
        overlap = len(terms & haystack)
        if overlap > 0:
            score = round(overlap / len(terms), 3)
            scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [
        {
            "chunk_id": item["chunk_id"],
            "source": item["source"],
            "score": score,
            "text": item["text"],
        }
        for score, item in scored[:top_k]
    ]


def read_supported_documents(folder_path: str) -> list[tuple[str, str]]:
    """Read `.txt`, `.md`, and `.pdf` files from `folder_path` deterministically."""
    folder = Path(folder_path)
    if not folder.is_dir():
        raise FileNotFoundError(f"Knowledge base folder not found: {folder_path}")

    docs: list[tuple[str, str]] = []
    for filename in sorted(os.listdir(folder)):
        file_path = folder / filename
        if not file_path.is_file():
            continue
        lower = filename.lower()
        if lower.endswith((".txt", ".md")):
            docs.append((filename, file_path.read_text(encoding="utf-8")))
        elif lower.endswith(".pdf"):
            from pypdf import PdfReader

            reader = PdfReader(str(file_path))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            docs.append((filename, text))
    return docs


class SimpleRAG:
    """RAG engine with SHA-256 cached embeddings and cosine confidence gating."""

    def __init__(
        self,
        client: Any,
        embed_model: str = "gemini-embedding-001",
        cache_dir: str = ".rag_cache",
    ):
        self.client = client
        self.embed_model = embed_model
        self.cache_dir = Path(cache_dir)
        self.chunks: list[dict[str, Any]] = []
        self.embeddings: np.ndarray | None = None

    def _fingerprint(self, chunks: list[dict[str, Any]]) -> str:
        payload = json.dumps({"model": self.embed_model, "chunks": chunks}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def load_documents(
        self,
        folder_path: str,
        chunk_size: int = 350,
        overlap: int = 50,
        use_cache: bool = True,
    ) -> int:
        raw_docs = read_supported_documents(folder_path)
        self.chunks = []
        for source, text in raw_docs:
            self.chunks.extend(chunk_text(text, source, chunk_size=chunk_size, overlap=overlap))

        if not self.chunks:
            self.embeddings = None
            return 0

        fp = self._fingerprint(self.chunks)
        vec_cache = self.cache_dir / f"{fp}.npy"
        if use_cache and vec_cache.is_file():
            self.embeddings = np.load(vec_cache)
            return len(self.chunks)

        texts = [c["text"] for c in self.chunks]
        resp = self.client.models.embed_content(model=self.embed_model, contents=texts)
        vectors = np.array([e.values for e in resp.embeddings], dtype=np.float32)
        self.embeddings = normalize_vectors(vectors)

        if use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(vec_cache, self.embeddings)

        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.45) -> list[dict[str, Any]]:
        if self.embeddings is None or not self.chunks:
            return []

        q_resp = self.client.models.embed_content(model=self.embed_model, contents=query)
        q_vec = np.array(q_resp.embeddings[0].values, dtype=np.float32)
        return cosine_top_k(self.embeddings, q_vec, self.chunks, top_k=top_k, min_score=min_score)
