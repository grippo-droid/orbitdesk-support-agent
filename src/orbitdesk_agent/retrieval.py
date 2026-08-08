"""Retrieval: embeds the document/case chunks once at startup, then answers
each query with a cosine-similarity top-k search. This is the "local Hugging
Face embedding model" leg of the Retrieval responsibility in the assignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .document_store import Chunk
from .models import Embedder


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, chunks: List[Chunk], embedder: Embedder):
        self.chunks = chunks
        self.embedder = embedder
        texts = [f"{c.title} - {c.section}: {c.text}" for c in chunks]
        self._matrix = embedder.encode(texts)

    def search(self, query: str, top_k: int = 5) -> List[ScoredChunk]:
        q_vec = self.embedder.encode([query])[0]
        # matrix rows are already normalized by the embedder implementations,
        # so a dot product is cosine similarity.
        sims = self._matrix @ q_vec
        order = np.argsort(-sims)[:top_k]
        return [ScoredChunk(chunk=self.chunks[i], score=float(sims[i])) for i in order]
