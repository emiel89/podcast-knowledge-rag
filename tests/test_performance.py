import pytest

from podcast_rag.generation import grounding
from podcast_rag.generation.grounding import validate_guide_grounding
from tests.grounding_helpers import (
    cited_text,
    make_chunk,
    make_citation,
    make_episode,
    make_guide,
    make_retrieved,
)


def test_grounding_normalizes_each_retrieved_chunk_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode = make_episode()
    chunk = make_chunk()
    guide = make_guide(chunk, episode)
    guide.summary.major_points.append(cited_text("A second supported point", make_citation(chunk)))
    calls: list[str] = []
    original = grounding.normalized_space

    def tracking_normalize(text: str) -> str:
        calls.append(text)
        return original(text)

    monkeypatch.setattr(grounding, "normalized_space", tracking_normalize)
    validate_guide_grounding(
        guide,
        retrieved=[make_retrieved(chunk)],
        episode=episode,
        transcript_sha256=chunk.transcript_sha256,
    )

    assert calls.count(chunk.text) == 1
