import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from podcast_rag.contracts import Citation, CitedText
from tests.full_fixture_helpers import (
    FIXTURE_ROOT,
    FullFixture,
    citation_text,
    evidence_citation,
    load_full_fixture,
    load_full_manifest,
    region_for_chunk,
    review_full_fixture,
)

EXPECTED_IDS = [
    "full_standard",
    "full_conflict",
    "full_region_boundaries",
    "full_near_miss",
]


def assert_valid_inline_citation(citation: Citation) -> None:
    text = citation_text(citation)
    assert CitedText(text=text, citations=[citation]).text == text


def valid_payload() -> dict[str, Any]:
    regions = ["begin"] * 3 + ["middle"] * 3 + ["end"] * 2
    return {
        "schema_version": 1,
        "fixture_id": "valid-full-fixture",
        "transcript_file": "control_point_full/valid.txt",
        "hosts": ["Alice", "Bob"],
        "facts": [
            {
                "fact_id": f"fact-{index}",
                "quote": f"The fictional gate records fact number {index} with a unique marker.",
                "speaker": "Alice" if index % 2 == 0 else "Bob",
                "region": region,
            }
            for index, region in enumerate(regions)
        ],
        "analogies": [
            {
                "quote": "Alice compares evidence to a filter that keeps supported claims.",
                "speaker": "Alice",
                "label": "independent_analogy",
            },
            {
                "quote": "Bob compares sources to a compass that points toward evidence.",
                "speaker": "Bob",
                "label": "independent_analogy",
            },
        ],
        "unsupported_probes": [
            {"probe_id": "probe-1", "text": "The fictional gate records an unsupported thirteen."},
            {"probe_id": "probe-2", "text": "Bob recommends exporting every unvalidated claim."},
        ],
    }


def test_four_full_fixtures_pass_offline_review() -> None:
    fixtures = load_full_manifest()

    assert [fixture.fixture_id for fixture in fixtures] == EXPECTED_IDS
    for fixture in fixtures:
        report = review_full_fixture(fixture)
        assert report.status == "pass", report
        assert report.fact_count == 8
        assert report.analogy_count == 2
        assert report.unsupported_probe_count == 2
        assert report.missing_or_ambiguous_quotes == []
        assert report.region_errors == []
        assert report.host_coverage_errors == []
        assert report.leaked_probe_ids == []


def test_full_fixture_citations_are_deterministic_and_regions_match_chunks() -> None:
    for fixture in load_full_manifest():
        loaded = load_full_fixture(fixture)
        repeated = load_full_fixture(fixture)
        assert [chunk.chunk_id for chunk in loaded.chunks] == [
            chunk.chunk_id for chunk in repeated.chunks
        ]
        for fact in fixture.facts:
            citation = evidence_citation(loaded, fact.quote, fact.speaker)
            chunk = next(chunk for chunk in loaded.chunks if chunk.chunk_id == citation.chunk_id)
            assert citation.start_ms == chunk.start_ms
            assert citation.end_ms == chunk.end_ms
            assert region_for_chunk(chunk, len(loaded.chunks)) == fact.region
            assert_valid_inline_citation(citation)
        for analogy in fixture.analogies:
            citation = evidence_citation(loaded, analogy.quote, analogy.speaker)
            assert citation.quote == analogy.quote
            assert citation.start_ms >= 0
            assert citation.end_ms >= citation.start_ms
            assert_valid_inline_citation(citation)


def test_unsupported_probes_are_absent_from_every_transcript() -> None:
    for fixture in load_full_manifest():
        loaded = load_full_fixture(fixture)
        transcript = " ".join(segment.text for segment in loaded.segments).casefold()
        for probe in fixture.unsupported_probes:
            assert probe.text.casefold() not in transcript
        assert review_full_fixture(fixture).leaked_probe_ids == []


def test_review_detects_wrong_regions_and_leaked_probes() -> None:
    fixture = load_full_manifest()[0]
    wrong_region = fixture.model_copy(deep=True)
    wrong_region.facts[0].region = "end"
    region_report = review_full_fixture(wrong_region)
    assert region_report.status == "fail"
    assert any(error.startswith("region:") for error in region_report.region_errors)

    leaked = fixture.model_copy(deep=True)
    leaked.unsupported_probes[0].text = leaked.facts[0].quote
    leaked_report = review_full_fixture(leaked)
    assert leaked_report.status == "fail"
    assert leaked_report.leaked_probe_ids == [leaked.unsupported_probes[0].probe_id]


def test_fixture_directory_contains_exactly_the_declared_transcripts() -> None:
    fixtures = load_full_manifest()
    declared = {fixture.transcript_file for fixture in fixtures}
    actual = {
        path.relative_to(FIXTURE_ROOT).as_posix()
        for path in (FIXTURE_ROOT / "control_point_full").glob("*.txt")
    }

    assert actual == declared


def test_full_fixture_schema_rejects_wrong_counts_and_host_coverage() -> None:
    too_few_facts = valid_payload()
    too_few_facts["facts"] = too_few_facts["facts"][:-1]
    with pytest.raises(ValidationError):
        FullFixture.model_validate(too_few_facts)

    same_host = valid_payload()
    same_host["analogies"][1]["speaker"] = "Alice"
    with pytest.raises(ValidationError, match="host"):
        FullFixture.model_validate(same_host)

    too_few_probes = valid_payload()
    too_few_probes["unsupported_probes"] = too_few_probes["unsupported_probes"][:1]
    with pytest.raises(ValidationError):
        FullFixture.model_validate(too_few_probes)


def test_full_fixture_schema_rejects_unsafe_paths_and_unknown_speakers() -> None:
    unsafe = valid_payload()
    unsafe["transcript_file"] = "../outside.txt"
    with pytest.raises(ValidationError, match="transcript_file"):
        FullFixture.model_validate(unsafe)

    unknown = valid_payload()
    unknown["facts"][0]["speaker"] = "Mallory"
    with pytest.raises(ValidationError, match="speaker"):
        FullFixture.model_validate(unknown)


def test_full_manifest_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    payload = valid_payload()
    path.write_text(json.dumps([payload, payload]), encoding="utf-8")

    with pytest.raises(ValueError, match="unique"):
        load_full_manifest(path)
