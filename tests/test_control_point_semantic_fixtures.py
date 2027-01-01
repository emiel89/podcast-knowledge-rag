import json
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Self

import pytest
from pydantic import Field, ValidationError, model_validator

from podcast_rag.contracts import StrictModel, TranscriptSegment
from podcast_rag.ingestion.transcripts import parse_text_segments

FIXTURE_ROOT = Path(__file__).parent / "fixtures"
MANIFEST_PATH = FIXTURE_ROOT / "control_point_semantics" / "manifest.json"

FrameLabel = Literal["independent_analogy", "analogy_extension", "reaction", "mental_model"]
FixtureOutcome = Literal["pass", "host_coverage_error", "no_supported_analogy"]


class SemanticFrame(StrictModel):
    quote: str = Field(min_length=1)
    speaker: str = Field(min_length=1)
    label: FrameLabel


class SemanticFixture(StrictModel):
    schema_version: Literal[1] = 1
    fixture_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    transcript_file: str = Field(min_length=1)
    hosts: list[str] = Field(min_length=2, max_length=2)
    frames: list[SemanticFrame] = Field(default_factory=list)
    expected_independent_hosts: list[str]
    expected_outcome: FixtureOutcome

    @model_validator(mode="after")
    def validate_fixture(self) -> Self:
        host_names = {host.casefold() for host in self.hosts}
        if len(host_names) != 2 or any(not host.strip() for host in self.hosts):
            raise ValueError("hosts must contain two distinct nonempty names")
        path = PurePosixPath(self.transcript_file)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".txt":
            raise ValueError("transcript_file must be a relative .txt path")
        if any(frame.speaker.casefold() not in host_names for frame in self.frames):
            raise ValueError("frame speaker must be one of the fixture hosts")
        if len({frame.quote for frame in self.frames}) != len(self.frames):
            raise ValueError("frame quotes must be unique within a fixture")
        expected_hosts = [host.casefold() for host in self.expected_independent_hosts]
        if len(set(expected_hosts)) != len(expected_hosts):
            raise ValueError("expected_independent_hosts must be unique")
        if any(host not in host_names for host in expected_hosts):
            raise ValueError("expected independent hosts must be fixture hosts")
        return self


def load_manifest(path: Path = MANIFEST_PATH) -> list[SemanticFixture]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("semantic fixture manifest must be a list")
    fixtures = [SemanticFixture.model_validate(item) for item in payload]
    fixture_ids = [fixture.fixture_id for fixture in fixtures]
    if len(set(fixture_ids)) != len(fixture_ids):
        raise ValueError("fixture_id values must be unique")
    return fixtures


def load_segments(fixture: SemanticFixture) -> list[TranscriptSegment]:
    root = FIXTURE_ROOT.resolve()
    path = (root / fixture.transcript_file).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError("transcript_file escapes the fixture root") from exc
    return parse_text_segments(path.read_text(encoding="utf-8"))


def independent_hosts(fixture: SemanticFixture) -> set[str]:
    return {frame.speaker for frame in fixture.frames if frame.label == "independent_analogy"}


def valid_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "fixture_id": "valid-fixture",
        "transcript_file": "control_point_semantics/valid.txt",
        "hosts": ["Alice", "Bob"],
        "frames": [
            {
                "quote": "Alice uses a filter analogy.",
                "speaker": "Alice",
                "label": "independent_analogy",
            }
        ],
        "expected_independent_hosts": ["Alice"],
        "expected_outcome": "host_coverage_error",
    }


EXPECTED = {
    "two_independent_host_analogies": ({"Alice", "Bob"}, "pass"),
    "extension_without_independent_bob": ({"Alice"}, "host_coverage_error"),
    "reaction_only": ({"Alice"}, "host_coverage_error"),
    "mental_model_not_analogy": ({"Alice"}, "pass"),
    "two_same_host_analogies": ({"Alice"}, "host_coverage_error"),
    "no_supported_analogy": (set(), "no_supported_analogy"),
}


def test_manifest_is_complete_and_every_quote_has_the_declared_speaker() -> None:
    fixtures = load_manifest()

    assert [fixture.fixture_id for fixture in fixtures] == list(EXPECTED)
    for fixture in fixtures:
        segments = load_segments(fixture)
        assert segments
        for frame in fixture.frames:
            matches = [
                segment
                for segment in segments
                if segment.speaker == frame.speaker and frame.quote in segment.text
            ]
            assert len(matches) == 1, (fixture.fixture_id, frame.quote)
        expected_hosts, expected_outcome = EXPECTED[fixture.fixture_id]
        assert independent_hosts(fixture) == expected_hosts
        assert fixture.expected_outcome == expected_outcome


def test_fixture_directory_contains_exactly_the_declared_transcripts() -> None:
    fixtures = load_manifest()
    declared = {fixture.transcript_file for fixture in fixtures}
    actual = {
        path.relative_to(FIXTURE_ROOT).as_posix()
        for path in (FIXTURE_ROOT / "control_point_semantics").glob("*.txt")
    }

    assert actual == declared


def test_extensions_reactions_and_mental_models_are_not_independent_analogies() -> None:
    fixtures = {fixture.fixture_id: fixture for fixture in load_manifest()}

    extension = fixtures["extension_without_independent_bob"]
    assert [(frame.speaker, frame.label) for frame in extension.frames] == [
        ("Alice", "independent_analogy"),
        ("Bob", "analogy_extension"),
    ]
    reaction = fixtures["reaction_only"]
    assert reaction.frames[-1].label == "reaction"
    assert independent_hosts(reaction) == {"Alice"}
    mental_model = fixtures["mental_model_not_analogy"]
    assert mental_model.frames[-1].label == "mental_model"
    assert independent_hosts(mental_model) == {"Alice"}
    assert mental_model.expected_outcome == "pass"


def test_same_host_and_unsupported_cases_have_explicit_oracles() -> None:
    fixtures = {fixture.fixture_id: fixture for fixture in load_manifest()}

    same_host = fixtures["two_same_host_analogies"]
    assert len(same_host.frames) == 2
    assert {frame.speaker for frame in same_host.frames} == {"Alice"}
    assert same_host.expected_outcome == "host_coverage_error"
    unsupported = fixtures["no_supported_analogy"]
    assert unsupported.frames == []
    assert unsupported.expected_independent_hosts == []
    assert unsupported.expected_outcome == "no_supported_analogy"


@pytest.mark.parametrize("transcript_file", ["../outside.txt", "/outside.txt", "manifest.json"])
def test_fixture_schema_rejects_unsafe_transcript_paths(transcript_file: str) -> None:
    payload = valid_payload()
    payload["transcript_file"] = transcript_file

    with pytest.raises(ValidationError, match="transcript_file"):
        SemanticFixture.model_validate(payload)


def test_fixture_schema_rejects_unknown_speakers_and_duplicate_hosts() -> None:
    unknown_speaker = valid_payload()
    unknown_speaker["frames"] = [
        {"quote": "Mallory uses an analogy.", "speaker": "Mallory", "label": "independent_analogy"}
    ]
    with pytest.raises(ValidationError, match="speaker"):
        SemanticFixture.model_validate(unknown_speaker)

    duplicate_hosts = valid_payload()
    duplicate_hosts["hosts"] = ["Alice", "Alice"]
    with pytest.raises(ValidationError, match="hosts"):
        SemanticFixture.model_validate(duplicate_hosts)


def test_manifest_rejects_duplicate_fixture_ids(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    payload = valid_payload()
    path.write_text(json.dumps([payload, payload]), encoding="utf-8")

    with pytest.raises(ValueError, match="unique"):
        load_manifest(path)
