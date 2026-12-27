import math

from pydantic import HttpUrl

from podcast_rag.contracts import RetrievalQuery, RetrievedChunk
from podcast_rag.indexing.embeddings import Embedder
from podcast_rag.indexing.store import IndexStore


def cosine_similarity(first: list[float], second: list[float]) -> float:
    if len(first) != len(second):
        raise ValueError("Embedding dimensions do not match")
    first_norm = math.sqrt(sum(value * value for value in first))
    second_norm = math.sqrt(sum(value * value for value in second))
    if not first_norm or not second_norm:
        return 0.0
    return sum(a * b for a, b in zip(first, second, strict=True)) / (first_norm * second_norm)


def normalized_positive(scores: dict[str, float]) -> dict[str, float]:
    positive = {chunk_id: max(0.0, score) for chunk_id, score in scores.items()}
    maximum = max(positive.values(), default=0.0)
    if not maximum:
        return {chunk_id: 0.0 for chunk_id in positive}
    return {chunk_id: score / maximum for chunk_id, score in positive.items()}


class HybridRetriever:
    def __init__(
        self,
        store: IndexStore,
        embedder: Embedder,
        *,
        vector_weight: float = 0.5,
    ) -> None:
        if not 0 <= vector_weight <= 1:
            raise ValueError("vector_weight must be between zero and one")
        self.store = store
        self.embedder = embedder
        self.vector_weight = vector_weight

    def retrieve(
        self,
        query: RetrievalQuery,
        *,
        feed_url: str,
    ) -> list[RetrievedChunk]:
        normalized_feed_url = str(HttpUrl(feed_url))
        stored_chunks = self.store.current_chunks(
            normalized_feed_url,
            query.episode_guid,
        )
        if not stored_chunks:
            return []

        query_vector = self.embedder.embed([query.query])[0]
        raw_vector_scores = {
            stored.chunk.chunk_id: cosine_similarity(query_vector, stored.embedding)
            for stored in stored_chunks
        }
        vector_scores = normalized_positive(raw_vector_scores)
        raw_bm25_scores = self.store.bm25_scores(
            normalized_feed_url,
            query.episode_guid,
            query.query,
        )
        bm25_scores = normalized_positive(
            {chunk_id: -score for chunk_id, score in raw_bm25_scores.items()}
        )

        results: list[RetrievedChunk] = []
        for stored in stored_chunks:
            chunk_id = stored.chunk.chunk_id
            vector_score = vector_scores.get(chunk_id, 0.0)
            bm25_score = bm25_scores.get(chunk_id, 0.0)
            hybrid_score = self.vector_weight * vector_score + (1 - self.vector_weight) * bm25_score
            results.append(
                RetrievedChunk(
                    chunk=stored.chunk,
                    vector_score=vector_score,
                    bm25_score=bm25_score,
                    hybrid_score=hybrid_score,
                )
            )
        results.sort(
            key=lambda result: (
                -result.hybrid_score,
                result.chunk.ordinal,
                result.chunk.chunk_id,
            )
        )
        return results[: query.top_k]
