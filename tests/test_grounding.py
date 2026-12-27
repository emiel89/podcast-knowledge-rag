import pytest

from podcast_rag.contracts import (
    Abstention,
    ActiveRecall,
    CoreSummary,
    HostUniqueFraming,
)
from podcast_rag.errors import GroundingError
from podcast_rag.generation.grounding import validate_guide_grounding
from tests.grounding_helpers import (
    cited_text,
    make_chunk,
    make_citation,
    make_episode,
    make_guide,
    make_retrieved,
)


def test_valid_guide_passes_grounding_verification() -> None:
    episode = make_episode()
    chunk = make_chunk()
    guide = make_guide(chunk, episode)

    validated = validate_guide_grounding(
        guide,
        retrieved=[make_retrieved(chunk)],
        episode=episode,
        transcript_sha256=chunk.transcript_sha256,
    )

    assert validated == guide


def test_fabricated_chunk_id_is_rejected() -> None:
    episode = make_episode()
    chunk = make_chunk()
    guide = make_guide(chunk, episode)
    citation = make_citation(chunk).model_copy(update={"chunk_id": "missing"})
    guide.summary.major_points[0] = cited_text("Unsupported", citation)

    with pytest.raises(GroundingError, match="retrieved context"):
        validate_guide_grounding(
            guide,
            retrieved=[make_retrieved(chunk)],
            episode=episode,
            transcript_sha256=chunk.transcript_sha256,
        )


def test_out_of_range_timestamp_and_mismatched_quote_are_rejected() -> None:
    episode = make_episode()
    chunk = make_chunk()

    bad_time_guide = make_guide(chunk, episode)
    bad_time = make_citation(chunk, start_ms=20_000, end_ms=21_000)
    bad_time_guide.summary.major_points[0] = cited_text("Bad time", bad_time)
    with pytest.raises(GroundingError, match="timestamp"):
        validate_guide_grounding(
            bad_time_guide,
            retrieved=[make_retrieved(chunk)],
            episode=episode,
            transcript_sha256=chunk.transcript_sha256,
        )

    bad_quote_guide = make_guide(chunk, episode)
    bad_quote = make_citation(chunk, quote="Text absent from the chunk")
    bad_quote_guide.summary.major_points[0] = cited_text("Bad quote", bad_quote)
    with pytest.raises(GroundingError, match="quote"):
        validate_guide_grounding(
            bad_quote_guide,
            retrieved=[make_retrieved(chunk)],
            episode=episode,
            transcript_sha256=chunk.transcript_sha256,
        )


def test_cross_episode_context_and_wrong_transcript_hash_are_rejected() -> None:
    episode = make_episode()
    chunk = make_chunk()
    guide = make_guide(chunk, episode)
    other_chunk = chunk.model_copy(update={"episode_guid": "other"})

    with pytest.raises(GroundingError, match="episode"):
        validate_guide_grounding(
            guide,
            retrieved=[make_retrieved(other_chunk)],
            episode=episode,
            transcript_sha256=chunk.transcript_sha256,
        )

    with pytest.raises(GroundingError, match="transcript"):
        validate_guide_grounding(
            guide,
            retrieved=[make_retrieved(chunk)],
            episode=episode,
            transcript_sha256="b" * 64,
        )


def test_empty_output_fails_but_abstention_only_output_passes() -> None:
    episode = make_episode()
    chunk = make_chunk()
    guide = make_guide(chunk, episode)
    guide.summary = CoreSummary(episode_guid=episode.guid)
    guide.host_framing = HostUniqueFraming(episode_guid=episode.guid)
    guide.active_recall = ActiveRecall(episode_guid=episode.guid)

    with pytest.raises(GroundingError, match="empty"):
        validate_guide_grounding(
            guide,
            retrieved=[make_retrieved(chunk)],
            episode=episode,
            transcript_sha256=chunk.transcript_sha256,
        )

    guide.abstentions = [
        Abstention(topic="Unmentioned topic", reason="No supporting retrieved context")
    ]
    validated = validate_guide_grounding(
        guide,
        retrieved=[],
        episode=episode,
        transcript_sha256=chunk.transcript_sha256,
    )
    assert validated.abstentions[0].marker == "[NOT IN TRANSCRIPT]"


def test_conflicting_positions_remain_independently_cited() -> None:
    episode = make_episode()
    chunk = make_chunk()
    guide = make_guide(chunk, episode)
    contradiction = make_citation(
        chunk,
        quote="A contrasting view is also stated.",
        start_ms=5_000,
        end_ms=10_000,
    )
    guide.summary.major_points.append(
        cited_text("Bob presents a contrasting position", contradiction)
    )

    validated = validate_guide_grounding(
        guide,
        retrieved=[make_retrieved(chunk)],
        episode=episode,
        transcript_sha256=chunk.transcript_sha256,
    )
    assert len(validated.summary.major_points) == 2
