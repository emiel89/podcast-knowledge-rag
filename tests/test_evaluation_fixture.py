from collections import Counter

import pytest

from podcast_rag.evaluation.fixture import REGIONS, build_evaluation_fixture
from podcast_rag.indexing.chunking import chunk_transcript


def test_evaluation_fixture_is_deterministic_and_has_unique_facts() -> None:
    first = build_evaluation_fixture(12)
    second = build_evaluation_fixture(12)

    assert first == second
    assert len(first.document.segments) == 12
    assert len(first.facts) == 12
    assert len({fact.fact_id for fact in first.facts}) == 12
    assert len({fact.text for fact in first.facts}) == 12
    assert Counter(fact.region for fact in first.facts) == {
        "begin": 4,
        "middle": 4,
        "end": 4,
    }
    assert sum(fact.kind == "host_frame" for fact in first.facts) == 2
    assert sum(fact.kind == "conflict" for fact in first.facts) == 2
    assert first.abstention_topics


def test_evaluation_facts_are_in_their_expected_regions() -> None:
    fixture = build_evaluation_fixture(120)
    chunks = chunk_transcript(fixture.episode, fixture.document)
    transcript_text = "\n".join(segment.text for segment in fixture.document.segments)

    for topic in fixture.abstention_topics:
        assert topic not in transcript_text

    for fact in fixture.facts:
        matching = [chunk for chunk in chunks if fact.text in chunk.text]
        assert len(matching) == 1, fact.fact_id
        matching_segments = [
            index
            for index, segment in enumerate(fixture.document.segments)
            if fact.text in segment.text
        ]
        assert len(matching_segments) == 1, fact.fact_id
        segment_index = matching_segments[0]
        expected_region = REGIONS[min(2, segment_index * 3 // len(fixture.document.segments))]
        assert expected_region == fact.region


def test_evaluation_fixture_rejects_invalid_segment_counts() -> None:
    for count in (0, 11, 121):
        with pytest.raises(ValueError, match="segment_count"):
            build_evaluation_fixture(count)
