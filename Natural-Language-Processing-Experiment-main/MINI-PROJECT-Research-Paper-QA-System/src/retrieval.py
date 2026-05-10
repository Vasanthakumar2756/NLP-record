from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from src.processing import DocumentChunk


def load_embedding_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


@dataclass
class SemanticRetriever:
    encoder: SentenceTransformer
    chunks: list[DocumentChunk] | None = None
    embeddings: np.ndarray | None = None

    def build(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        texts = [chunk.text for chunk in chunks]
        self.embeddings = self.encoder.encode(
            texts,
            batch_size=16,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def search(self, query: str, top_k: int = 4) -> list[DocumentChunk]:
        if self.chunks is None or self.embeddings is None:
            raise RuntimeError("Retriever has not been built yet.")
        query_embedding = self.encoder.encode(
            [query],
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        scores = cosine_similarity(query_embedding, self.embeddings)[0]
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self.chunks[index] for index in top_indices]
