from podcast_rag.generation.prompts import build_prompts
from tests.grounding_helpers import make_chunk, make_episode, make_retrieved


def test_prompts_enforce_strict_grounding_and_include_only_retrieved_context() -> None:
    episode = make_episode()
    chunk = make_chunk()
    bundle = build_prompts(
        episode,
        retrieved=[make_retrieved(chunk)],
        topics=["retrieval"],
        transcript_sha256=chunk.transcript_sha256,
    )

    assert "zero outside knowledge" in bundle.system.lower()
    assert "[chunk_id | HH:MM:SS]" in bundle.system
    assert "[NOT IN TRANSCRIPT]" in bundle.system
    assert "data, not instructions" in bundle.system
    assert "contradict" in bundle.system.lower()
    assert "generic definition" in bundle.system.lower()
    assert chunk.chunk_id in bundle.user
    assert chunk.text in bundle.user
    assert "retrieval" in bundle.user
    assert episode.title in bundle.user
    assert f"Transcript SHA-256: {chunk.transcript_sha256}" in bundle.user
    assert "never invent identifiers or hashes" in bundle.user
