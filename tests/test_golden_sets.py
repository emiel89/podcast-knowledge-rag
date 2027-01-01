import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import podcast_rag.verification.golden_sets as golden_sets_module
from podcast_rag.contracts import (
    Citation,
    CitedText,
    EpisodeRef,
    HostFraming,
    TranscriptDocument,
    TranscriptRef,
    format_timestamp,
)
from podcast_rag.errors import GroundingError
from podcast_rag.generation.control_points import (
    ControlPointFactGroups,
    UnsupportedTopicCandidate,
)
from podcast_rag.indexing.chunking import chunk_transcript
from podcast_rag.ingestion.txt_layouts import parse_txt_result, txt_document_from_result
from podcast_rag.verification.golden_sets import GoldenSet, build_golden_set, main

FEED_URL = "https://example.com/golden.xml"
TRANSCRIPT_URL = "https://example.com/golden.txt"
TOPIC = "Definitive synthetic mortality results"
HOSTS = ["Alice Example", "Bob Example"]


@dataclass(slots=True)
class SyntheticEvidence:
    source_payload: dict[str, Any]
    register_payload: dict[str, Any]
    transcript: bytes
    episode: EpisodeRef
    document: TranscriptDocument
    replacement_chunk_id: str
    excluded_chunk_id: str

    @property
    def source_bytes(self) -> bytes:
        return json.dumps(self.source_payload, sort_keys=True).encode()

    @property
    def register_bytes(self) -> bytes:
        return json.dumps(self.register_payload, sort_keys=True).encode()


def cited(quote: str, chunks, *, text: str | None = None) -> CitedText:
    chunk = next(chunk for chunk in chunks if quote in chunk.text)
    citation = Citation(
        chunk_id=chunk.chunk_id,
        start_ms=chunk.start_ms,
        end_ms=chunk.end_ms,
        quote=quote,
    )
    display = quote if text is None else text
    return CitedText(
        text=f"{display} [{chunk.chunk_id} | {format_timestamp(chunk.start_ms)}]",
        citations=[citation],
    )


def clock(seconds: int) -> str:
    return f"{seconds // 60}:{seconds % 60:02d}"


def make_evidence() -> SyntheticEvidence:
    texts = [
        "Alice uses a filter for grounded claims.",
        "Alice records the first synthetic beginning fact.",
        "Bob records the second synthetic beginning fact.",
        "Alice records the third synthetic beginning fact.",
        "Bob records the first synthetic middle fact.",
        "Alice records the second synthetic middle fact.",
        "Bob records the third synthetic middle fact.",
        "Bob uses a compass for sources.",
        "Alice records the first synthetic ending fact.",
        "Bob records the second synthetic ending fact.",
        "Alice uses a party gatekeeper for hierarchical testing.",
        "The team will wait for the final results.",
    ]
    speakers = [
        "Alice",
        "Alice",
        "Bob",
        "Alice",
        "Bob",
        "Alice",
        "Bob",
        "Bob",
        "Alice",
        "Bob",
        "Alice",
        "Alice",
    ]
    paragraphs = []
    for index, (speaker, text) in enumerate(zip(speakers, texts, strict=True)):
        start = clock(index * 10)
        end = clock((index + 1) * 10)
        paragraphs.append(f"[{speaker}] ({start} - {end})\n{text}")
    transcript = ("\n\n".join(paragraphs) + "\n").encode()
    episode = EpisodeRef(
        guid="synthetic-golden",
        feed_url=FEED_URL,
        title="Synthetic golden episode",
        transcript=TranscriptRef(
            url=TRANSCRIPT_URL,
            format="txt",
            source="podcast_ns",
        ),
    )
    parsed = parse_txt_result(
        transcript,
        episode_metadata=episode,
        source_url=TRANSCRIPT_URL,
    )
    document = txt_document_from_result(
        parsed,
        episode_guid=episode.guid,
        source_url=TRANSCRIPT_URL,
    )
    chunks = chunk_transcript(episode, document, max_chars=80, overlap=0)
    assert len(chunks) == 12

    def framing(host: str, kind: str, quote: str) -> HostFraming:
        return HostFraming(host=host, kind=kind, framing=cited(quote, chunks))

    facts = ControlPointFactGroups(
        begin=[cited(texts[index], chunks) for index in (1, 2, 3)],
        middle=[cited(texts[index], chunks) for index in (4, 5, 6)],
        end=[cited(texts[index], chunks) for index in (8, 9)],
    )
    unsupported = UnsupportedTopicCandidate(
        topic=TOPIC,
        reason=cited(texts[11], chunks, text=f"[NOT IN TRANSCRIPT] {texts[11]}"),
    )
    source_payload = {
        "schema_version": 2,
        "provenance": "mistral_candidate_not_independent_ground_truth",
        "episode_guid": episode.guid,
        "feed_url": str(episode.feed_url),
        "episode_title": episode.title,
        "transcript_sha256": document.sha256,
        "facts": facts.model_dump(mode="json"),
        "analogies": [
            framing("Alice Example", "analogy", texts[0]).model_dump(mode="json"),
            framing("Bob Example", "mental_model", texts[7]).model_dump(mode="json"),
        ],
        "unsupported_topic": unsupported.model_dump(mode="json"),
    }
    locations = [
        "facts.begin[0]",
        "facts.begin[1]",
        "facts.begin[2]",
        "facts.middle[0]",
        "facts.middle[1]",
        "facts.middle[2]",
        "facts.end[0]",
        "facts.end[1]",
        "analogies[0]",
        "analogies[1]",
    ]
    replacement_chunk = next(chunk for chunk in chunks if texts[10] in chunk.text)
    excluded_chunk = next(chunk for chunk in chunks if texts[7] in chunk.text)
    unsupported_chunk = next(chunk for chunk in chunks if texts[11] in chunk.text)
    register_payload = {
        "known_omissions": ["Synthetic omitted rating."],
        "reviews": [
            {
                "number": index + 1,
                "json_location": location,
                "verdict": "verified" if index < 9 else "excluded",
                "comment": None,
            }
            for index, location in enumerate(locations)
        ],
        "unsupported_review": {
            "topic": TOPIC,
            "verdict": "verified",
            "scope": "absence_within_this_episode_only",
            "chunk_id": unsupported_chunk.chunk_id,
        },
        "replacements": [
            {
                "replaces": 10,
                "status": "verified_offline_export_approved",
                "host": "Alice Example",
                "kind": "analogy",
                "independence": "independent_of_item_9",
                "chunk_id": replacement_chunk.chunk_id,
                "chunk_start_ms": replacement_chunk.start_ms,
                "chunk_end_ms": replacement_chunk.end_ms,
                "quote": texts[10],
                "verdict": "verified",
                "export_eligible": True,
            }
        ],
    }
    return SyntheticEvidence(
        source_payload=source_payload,
        register_payload=register_payload,
        transcript=transcript,
        episode=episode,
        document=document,
        replacement_chunk_id=replacement_chunk.chunk_id,
        excluded_chunk_id=excluded_chunk.chunk_id,
    )


def build(evidence: SyntheticEvidence, **overrides):
    arguments = {
        "source_artifact_data": evidence.source_bytes,
        "review_register_data": evidence.register_bytes,
        "transcript_data": evidence.transcript,
        "transcript_url": TRANSCRIPT_URL,
        "transcript_source": "podcast_ns",
        "hosts": HOSTS,
        "expected_source_artifact_sha256": hashlib.sha256(evidence.source_bytes).hexdigest(),
        "expected_review_register_sha256": hashlib.sha256(evidence.register_bytes).hexdigest(),
        "chunk_max_chars": 80,
        "chunk_overlap": 0,
    }
    arguments.update(overrides)
    return build_golden_set(**arguments)


def write_inputs(tmp_path: Path, evidence: SyntheticEvidence) -> tuple[Path, Path, Path]:
    source = tmp_path / "source.json"
    register = tmp_path / "register.json"
    transcript = tmp_path / "transcript.txt"
    source.write_bytes(evidence.source_bytes)
    register.write_bytes(evidence.register_bytes)
    transcript.write_bytes(evidence.transcript)
    return source, register, transcript


def cli_arguments(
    tmp_path: Path,
    evidence: SyntheticEvidence,
    output: Path,
) -> list[str]:
    source, register, transcript = write_inputs(tmp_path, evidence)
    return [
        "--source-artifact",
        str(source),
        "--review-register",
        str(register),
        "--transcript",
        str(transcript),
        "--transcript-url",
        TRANSCRIPT_URL,
        "--transcript-source",
        "podcast_ns",
        "--host",
        HOSTS[0],
        "--host",
        HOSTS[1],
        "--source-sha256",
        hashlib.sha256(evidence.source_bytes).hexdigest(),
        "--review-sha256",
        hashlib.sha256(evidence.register_bytes).hexdigest(),
        "--chunk-max-chars",
        "80",
        "--chunk-overlap",
        "0",
        "--output",
        str(output),
    ]


def test_build_golden_set_projects_verified_selective_artifact() -> None:
    evidence = make_evidence()

    golden = build(evidence)

    assert golden.schema_version == 1
    assert golden.provenance == "human_reviewed_selective_not_comprehensive"
    assert golden.analogy_host_policy == "any_rss_hosts"
    assert golden.source_artifact_sha256 == hashlib.sha256(evidence.source_bytes).hexdigest()
    assert (
        golden.source_review_register_sha256 == hashlib.sha256(evidence.register_bytes).hexdigest()
    )
    assert [len(golden.facts.begin), len(golden.facts.middle), len(golden.facts.end)] == [3, 3, 2]
    assert [analogy.host for analogy in golden.analogies] == ["Alice Example", "Alice Example"]
    assert golden.analogies[1].framing.citations[0].chunk_id == evidence.replacement_chunk_id
    assert golden.analogies[1].framing.citations[0].start_ms == 100_000
    assert evidence.excluded_chunk_id not in json.dumps(golden.model_dump(mode="json"))
    assert golden.review.verified_source_numbers == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert golden.review.excluded_source_numbers == [10]
    assert golden.review.replacement.verdict == "verified"
    assert golden.review.selective is True
    assert golden.review.comprehensive is False
    assert golden.review.real_world_truth_verified is False
    assert golden.validation.segment_count == 12
    assert golden.validation.chunk_count == 12
    assert golden.validation.citation_references == 11
    assert golden.validation.unique_cited_chunks == 11
    assert golden.validation.validation_status == "passed"
    assert build(evidence).model_dump_json() == golden.model_dump_json()


def test_golden_set_rejects_stale_input_hashes() -> None:
    evidence = make_evidence()

    with pytest.raises(GroundingError, match="source artifact hash"):
        build(evidence, expected_source_artifact_sha256="0" * 64)
    with pytest.raises(GroundingError, match="review register hash"):
        build(evidence, expected_review_register_sha256="0" * 64)


def test_golden_set_rejects_unverified_reviews_and_replacement() -> None:
    evidence = make_evidence()
    evidence.register_payload["reviews"][0]["verdict"] = "deels"
    with pytest.raises(GroundingError, match="verified"):
        build(evidence)

    evidence = make_evidence()
    evidence.register_payload["replacements"][0]["verdict"] = "deels"
    with pytest.raises(GroundingError, match="replacement"):
        build(evidence)

    evidence = make_evidence()
    evidence.register_payload["replacements"][0]["export_eligible"] = False
    with pytest.raises(GroundingError, match="export"):
        build(evidence)


def test_golden_set_rejects_bad_replacement_quote_and_transcript_hash() -> None:
    evidence = make_evidence()
    evidence.register_payload["replacements"][0]["quote"] = "Quote absent from the transcript."
    with pytest.raises(GroundingError, match="quote|evidence"):
        build(evidence)

    evidence = make_evidence()
    evidence.source_payload["transcript_sha256"] = "0" * 64
    with pytest.raises(GroundingError, match="transcript hash"):
        build(evidence)


def test_golden_set_rejects_invalid_source_schema_and_review_locations() -> None:
    evidence = make_evidence()
    evidence.source_payload["schema_version"] = 3
    with pytest.raises(ValueError):
        build(evidence)

    evidence = make_evidence()
    evidence.register_payload["reviews"][0]["json_location"] = "facts.end[0]"
    with pytest.raises(GroundingError, match="location"):
        build(evidence)


def test_golden_set_cli_writes_only_valid_deterministic_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    evidence = make_evidence()
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"

    assert main(cli_arguments(tmp_path, evidence, first)) == 0
    first_payload = capsys.readouterr().out
    assert main(cli_arguments(tmp_path, evidence, second)) == 0
    second_payload = capsys.readouterr().out

    assert json.loads(first_payload)["schema_version"] == 1
    assert json.loads(second_payload)["schema_version"] == 1
    assert first.read_bytes() == second.read_bytes()
    assert json.loads(first.read_text())["validation"]["validation_status"] == "passed"


def test_golden_set_cli_failure_has_no_export_and_refuses_overwrite(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    evidence = make_evidence()
    evidence.register_payload["replacements"][0]["quote"] = "Missing quote."
    output = tmp_path / "invalid.json"

    assert main(cli_arguments(tmp_path, evidence, output)) == 2
    assert not output.exists()
    assert "golden-set export failed" in capsys.readouterr().err

    evidence = make_evidence()
    output.write_text("do not overwrite", encoding="utf-8")
    assert main(cli_arguments(tmp_path, evidence, output)) == 2
    assert output.read_text(encoding="utf-8") == "do not overwrite"


def test_golden_set_cli_never_overwrites_output_created_during_validation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = make_evidence()
    output = tmp_path / "racing.json"
    original_build = golden_sets_module.build_golden_set

    def build_then_create_output(**kwargs: Any) -> GoldenSet:
        golden = original_build(**kwargs)
        output.write_text("concurrent writer", encoding="utf-8")
        return golden

    monkeypatch.setattr(golden_sets_module, "build_golden_set", build_then_create_output)

    assert main(cli_arguments(tmp_path, evidence, output)) == 2
    assert output.read_text(encoding="utf-8") == "concurrent writer"
    assert "refusing to overwrite" in capsys.readouterr().err


def test_golden_set_validates_excluded_original_before_projection() -> None:
    evidence = make_evidence()
    excluded = evidence.source_payload["analogies"][1]["framing"]
    excluded["citations"][0]["quote"] = "Quote absent from the excluded original item."

    with pytest.raises(GroundingError, match="quote"):
        build(evidence)


def test_golden_set_rejects_duplicate_replacement_chunk_and_quote() -> None:
    evidence = make_evidence()
    kept = evidence.source_payload["analogies"][0]["framing"]["citations"][0]
    replacement = evidence.register_payload["replacements"][0]
    replacement.update(
        chunk_id=kept["chunk_id"],
        chunk_start_ms=kept["start_ms"],
        chunk_end_ms=kept["end_ms"],
        quote=kept["quote"],
    )

    with pytest.raises(GroundingError, match="distinct chunk IDs and quotes"):
        build(evidence)


def test_golden_set_rejects_bad_replacement_time_and_host() -> None:
    evidence = make_evidence()
    evidence.register_payload["replacements"][0]["chunk_start_ms"] += 1
    with pytest.raises(GroundingError, match="timestamps"):
        build(evidence)

    evidence = make_evidence()
    evidence.register_payload["replacements"][0]["host"] = "Unknown Host"
    with pytest.raises(GroundingError, match="approved RSS host"):
        build(evidence)


def test_golden_set_rejects_invalid_original_citation_timestamp() -> None:
    evidence = make_evidence()
    citation = evidence.source_payload["facts"]["begin"][0]["citations"][0]
    citation["start_ms"] = 0

    with pytest.raises(ValueError, match="inline citation"):
        build(evidence)


def test_golden_set_schema_rejects_analogy_policy_mismatch() -> None:
    golden = build(make_evidence())
    payload = golden.model_dump(mode="json")
    payload["analogy_host_policy"] = "all_rss_hosts"

    with pytest.raises(ValueError):
        GoldenSet.model_validate(payload)
