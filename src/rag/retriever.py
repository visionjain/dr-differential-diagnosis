from __future__ import annotations

import os
from pathlib import Path
from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


GUIDELINES_DIR = Path(__file__).parent / "guidelines"


def _chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i: i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks


class ClinicalGuidelinesRetriever:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.encoder = SentenceTransformer(model_name)
        self.chunks: List[str] = []
        self.sources: List[str] = []
        self.index: faiss.IndexFlatIP | None = None
        self._build_index()

    def _build_index(self) -> None:
        guideline_files = list(GUIDELINES_DIR.glob("*.txt"))
        for path in guideline_files:
            source = path.stem.replace("_", " ").upper()
            text = path.read_text(encoding="utf-8")
            for chunk in _chunk_text(text):
                self.chunks.append(chunk)
                self.sources.append(source)

        embeddings = self.encoder.encode(self.chunks, normalize_embeddings=True, show_progress_bar=False)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype(np.float32))

    def retrieve(self, query: str, top_k: int = 4) -> List[dict]:
        query_emb = self.encoder.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, idx = self.index.search(query_emb, top_k)
        results = []
        for score, i in zip(scores[0], idx[0]):
            results.append({
                "text": self.chunks[i],
                "source": self.sources[i],
                "score": float(score),
            })
        return results
