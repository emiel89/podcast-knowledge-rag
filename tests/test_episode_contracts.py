from typing import Any

import pytest
from pydantic import ValidationError

from podcast_rag.contracts import (
    Abstention,
    ActiveRecall,
    Citation,
    CitedText,
    CoreSummary,
    EpisodeStudyGuide,
    HostUniqueFraming,
    RetrievalQuery,
)


def cited_text(text: str = "A supported claim") -> CitedText:
    return CitedText(
        text=f"{text} [chunk-1 | 00:00:00]",
        citations=[Citation(chunk_id="chunk-1", start_ms=0, end_ms=1_000, quote="Transcript")],
    )


def guide_data() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "episode_guid": "episode-1",
        "feed_url": "https://example.com/feed.xml",
        "episode_title": "Episode One",
        "transcript_sha256": "a" * 64,
        "summary": {
            "episode_guid": "episode-1",
            "major_points": [cited_text().model_dump(mode="json")],
            "concepts": [],
        },
        "host_framing": {"episode_guid": "episode-1", "entries": []},
        "active_recall": {
            "episode_guid": "episode-1",
            "flashcards": [],
            "quiz_items": [],
        },
        "abstentions": [],
    }


def test_episode_study_guide_rejects_mismatched_episode_ids() -> None:
    data = guide_data()
    data["summary"]["episode_guid"] = "episode-2"

    with pytest.raises(ValidationError, match="episode_guid"):
        EpisodeStudyGuide.model_validate(data)


def test_episode_study_guide_accepts_consistent_ids() -> None:
    guide = EpisodeStudyGuide.model_validate(guide_data())

    assert guide.schema_version == 1
    assert guide.summary.episode_guid == guide.episode_guid


def test_abstention_uses_required_marker() -> None:
    abstention = Abstention(topic="Unmentioned topic", reason="No supporting chunk")

    assert abstention.marker == "[NOT IN TRANSCRIPT]"


def test_retrieval_query_bounds_top_k() -> None:
    with pytest.raises(ValidationError):
        RetrievalQuery(episode_guid="episode-1", query="topic", top_k=0)

    query = RetrievalQuery(episode_guid="episode-1", query="topic", top_k=5)
    assert query.top_k == 5


def test_output_collections_default_to_empty() -> None:
    summary = CoreSummary(episode_guid="episode-1")
    framing = HostUniqueFraming(episode_guid="episode-1")
    recall = ActiveRecall(episode_guid="episode-1")

    assert summary.major_points == []
    assert framing.entries == []
    assert recall.flashcards == []
    assert recall.quiz_items == []
