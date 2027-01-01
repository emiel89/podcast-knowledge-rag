from pathlib import Path

from podcast_rag.contracts import EpisodeStudyGuide, RetrievedChunk
from podcast_rag.errors import GroundingError
from podcast_rag.generation.grounding import validate_guide_grounding
from podcast_rag.indexing.store import IndexStore
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.ingestion.txt_layouts import require_txt_generation_eligible


def verify_study_guide(ledger: Ledger, guide_path: Path) -> EpisodeStudyGuide:
    with guide_path.open("rb") as handle:
        content = handle.read(20_000_001)
    if len(content) > 20_000_000:
        raise GroundingError("Study guide exceeds the 20,000,000-byte limit")
    guide = EpisodeStudyGuide.model_validate_json(content)
    feed_url = str(guide.feed_url)
    stored = ledger.get_transcript(feed_url, guide.episode_guid)
    if stored is None or stored.entry.status not in {"indexed", "generated"}:
        raise GroundingError("Study guide episode is not currently indexed")
    if stored.document.sha256 != guide.transcript_sha256:
        raise GroundingError("Study guide transcript hash is stale")
    require_txt_generation_eligible(stored.document)

    store = IndexStore(ledger.connection, initialize=False)
    current_chunks = store.current_chunks(feed_url, guide.episode_guid)
    retrieved = [
        RetrievedChunk(
            chunk=item.chunk,
            vector_score=0.0,
            bm25_score=0.0,
            hybrid_score=0.0,
        )
        for item in current_chunks
    ]
    return validate_guide_grounding(
        guide,
        retrieved=retrieved,
        episode=stored.episode,
        transcript_sha256=stored.document.sha256,
    )
