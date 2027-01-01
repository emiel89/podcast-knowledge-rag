from podcast_rag.contracts import SourceLimitedRetrievalQuery, SourceLimitedRetrievedChunk
from podcast_rag.indexing.embeddings import Embedder
from podcast_rag.indexing.source_limited_store import SourceLimitedStore
from podcast_rag.retrieval.hybrid import cosine_similarity, normalized_positive


class SourceLimitedHybridRetriever:
    def __init__(
        self,
        store: SourceLimitedStore,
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
        query: SourceLimitedRetrievalQuery,
    ) -> list[SourceLimitedRetrievedChunk]:
        stored_chunks = self.store.current_chunks(
            query.local_episode_key,
            query.source_sha256,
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
            query.local_episode_key,
            query.source_sha256,
            query.query,
        )
        bm25_scores = normalized_positive(
            {chunk_id: -score for chunk_id, score in raw_bm25_scores.items()}
        )

        results: list[SourceLimitedRetrievedChunk] = []
        for stored in stored_chunks:
            chunk_id = stored.chunk.chunk_id
            vector_score = vector_scores.get(chunk_id, 0.0)
            bm25_score = bm25_scores.get(chunk_id, 0.0)
            hybrid_score = self.vector_weight * vector_score + (1 - self.vector_weight) * bm25_score
            results.append(
                SourceLimitedRetrievedChunk(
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
