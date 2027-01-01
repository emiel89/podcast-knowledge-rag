import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from podcast_rag.contracts import (
    Chunk,
    Citation,
    CitedText,
    HostFraming,
    TranscriptDocument,
    format_timestamp,
)
from podcast_rag.errors import GenerationError, GroundingError
from podcast_rag.evaluation.contracts import EvaluationFixture
from podcast_rag.evaluation.fixture import build_evaluation_fixture
from podcast_rag.generation import control_points
from podcast_rag.generation.control_points import (
    AnalogyHostPolicy,
    ControlPointCandidates,
    ControlPointDraft,
    ControlPointFactGroups,
    ControlPointPlan,
    EvidenceSelector,
    HostEvidenceSelector,
    UnsupportedTopicCandidate,
    build_control_point_plan,
    materialize_control_points,
    resolve_host_labels,
    validate_control_point_grounding,
)
from podcast_rag.generation.grounding import normalized_space
from podcast_rag.indexing.embeddings import HashingEmbedder
from podcast_rag.indexing.pipeline import run_indexing
from podcast_rag.ingestion.ledger import Ledger


def indexed_fixture(tmp_path: Path) -> tuple[EvaluationFixture, Path]:
    fixture = build_evaluation_fixture(12)
    database_path = tmp_path / "ledger.sqlite3"
    with Ledger(database_path) as ledger:
        ledger.save_transcript(fixture.episode, fixture.document)
        result = run_indexing(
            ledger,
            embedder=HashingEmbedder(dimensions=64),
            episode_guid=fixture.episode.guid,
        )
        assert result.failed == 0
    return fixture, database_path


def make_plan(database_path: Path, fixture: EvaluationFixture) -> ControlPointPlan:
    with Ledger(database_path) as ledger:
        return build_control_point_plan(
            ledger,
            feed_url=str(fixture.episode.feed_url),
            episode_guid=fixture.episode.guid,
            hosts=["Alice", "Bob"],
            unsupported_topic=fixture.abstention_topics[0],
            max_context_chars=120_000,
        )


def make_policy_plan(
    database_path: Path,
    fixture: EvaluationFixture,
    policy: AnalogyHostPolicy,
) -> ControlPointPlan:
    with Ledger(database_path) as ledger:
        return build_control_point_plan(
            ledger,
            feed_url=str(fixture.episode.feed_url),
            episode_guid=fixture.episode.guid,
            hosts=["Alice", "Bob"],
            unsupported_topic=fixture.abstention_topics[0],
            max_context_chars=120_000,
            analogy_host_policy=policy,
        )


def make_cited(text: str, quote: str, chunks: list[Chunk]) -> CitedText:
    chunk = next(item for item in chunks if normalized_space(quote) in normalized_space(item.text))
    citation = Citation(
        chunk_id=chunk.chunk_id,
        start_ms=chunk.start_ms,
        end_ms=chunk.end_ms,
        quote=quote,
    )
    return CitedText(
        text=f"{text} [{chunk.chunk_id} | {format_timestamp(chunk.start_ms)}]",
        citations=[citation],
    )


def make_candidates(
    plan: ControlPointPlan,
    fixture: EvaluationFixture,
) -> ControlPointCandidates:
    facts_by_id = {fact.fact_id: fact for fact in fixture.facts}
    begin_ids = ["begin-host-retrieval", "begin-alpha", "begin-beta"]
    middle_ids = ["middle-host-checklist", "middle-conflict-alice", "middle-evidence-marker"]
    end_ids = ["end-epsilon", "end-zeta"]

    def facts_for(fact_ids: list[str]) -> list[CitedText]:
        return [
            make_cited(facts_by_id[fact_id].text, facts_by_id[fact_id].text, plan.chunks)
            for fact_id in fact_ids
        ]

    alice = facts_by_id["begin-host-retrieval"]
    bob = facts_by_id["middle-host-checklist"]
    evidence = facts_by_id["end-zeta"]
    return ControlPointCandidates(
        analogy_host_policy=plan.analogy_host_policy,
        episode_guid=plan.episode.guid,
        feed_url=plan.episode.feed_url,
        episode_title=plan.episode.title,
        transcript_sha256=plan.transcript_sha256,
        facts=ControlPointFactGroups(
            begin=facts_for(begin_ids),
            middle=facts_for(middle_ids),
            end=facts_for(end_ids),
        ),
        analogies=[
            HostFraming(
                host="Alice",
                kind="analogy",
                framing=make_cited(alice.text, alice.text, plan.chunks),
            ),
            HostFraming(
                host="Bob",
                kind="mental_model",
                framing=make_cited(bob.text, bob.text, plan.chunks),
            ),
        ],
        unsupported_topic=UnsupportedTopicCandidate(
            topic=plan.unsupported_topic,
            reason=make_cited(
                f"[NOT IN TRANSCRIPT] {evidence.text}",
                evidence.text,
                plan.chunks,
            ),
        ),
    )


def make_dual_host_candidates(
    plan: ControlPointPlan,
    fixture: EvaluationFixture,
    host: str,
) -> ControlPointCandidates:
    candidates = make_candidates(plan, fixture)
    second = next(fact for fact in fixture.facts if fact.fact_id == "middle-conflict-alice")
    candidates.analogies[0].host = host
    candidates.analogies[1] = HostFraming(
        host=host,
        kind="analogy",
        framing=make_cited(second.text, second.text, plan.chunks),
    )
    return candidates


def with_candidate_policy(
    candidates: ControlPointCandidates,
    policy: AnalogyHostPolicy,
) -> ControlPointCandidates:
    payload = candidates.model_dump(mode="json")
    payload["analogy_host_policy"] = policy
    return ControlPointCandidates.model_validate(payload)


def make_draft(
    plan: ControlPointPlan,
    candidates: ControlPointCandidates,
) -> ControlPointDraft:
    def selector(cited: CitedText) -> EvidenceSelector:
        citation = cited.citations[0]
        return EvidenceSelector(chunk_id=citation.chunk_id, quote=citation.quote)

    return ControlPointDraft(
        facts={
            "begin": [selector(fact) for fact in candidates.facts.begin],
            "middle": [selector(fact) for fact in candidates.facts.middle],
            "end": [selector(fact) for fact in candidates.facts.end],
        },
        analogies=[
            HostEvidenceSelector(
                host=analogy.host,
                kind=analogy.kind,
                chunk_id=analogy.framing.citations[0].chunk_id,
                quote=analogy.framing.citations[0].quote,
            )
            for analogy in candidates.analogies
        ],
        unsupported_evidence=selector(candidates.unsupported_topic.reason),
    )


def write_hosts(path: Path, hosts: list[str]) -> Path:
    people = "".join(f'<podcast:person role="Host">{host}</podcast:person>' for host in hosts)
    path.write_text(
        '<rss version="2.0" xmlns:podcast="https://podcastindex.org/namespace/1.0">'
        f"<channel>{people}</channel></rss>"
    )
    return path


def cli_arguments(
    fixture: EvaluationFixture,
    database_path: Path,
    rss_path: Path,
    output_dir: Path,
) -> list[str]:
    return [
        "--db",
        str(database_path),
        "--feed-url",
        str(fixture.episode.feed_url),
        "--episode-guid",
        fixture.episode.guid,
        "--rss-file",
        str(rss_path),
        "--unsupported-topic",
        fixture.abstention_topics[0],
        "--output-dir",
        str(output_dir),
        "--model",
        "mistral-5-flash",
        "--max-output-tokens",
        "8000",
    ]


class FakeClient:
    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        return self.payload


def unexpected_client(_settings: object) -> None:
    raise AssertionError("Mistral client must not be constructed")


def test_plan_builds_full_context_prompt_with_host_mapping(tmp_path: Path) -> None:
    fixture, database_path = indexed_fixture(tmp_path)

    plan = make_plan(database_path, fixture)

    assert plan.selection.within_budget is True
    assert plan.host_labels == {"Alice": "Alice", "Bob": "Bob"}
    assert plan.analogy_host_policy == "all_rss_hosts"
    assert "Cover both RSS hosts" in plan.prompts.system
    assert (
        len(plan.prompts.system) + len(plan.prompts.user) == plan.selection.total_prompt_characters
    )
    assert "zero outside knowledge" in plan.prompts.system.lower()
    assert "8 distinct facts" in plan.prompts.system
    assert "2 host analogies" in plan.prompts.system
    assert fixture.abstention_topics[0] in plan.prompts.user
    assert "mistral_candidate_not_independent_ground_truth" in plan.prompts.user
    assert "ORDINAL: 0" in plan.prompts.user
    assert "REGION: begin" in plan.prompts.user
    assert "REGION: middle" in plan.prompts.user
    assert "REGION: end" in plan.prompts.user
    assert "facts.begin" in plan.prompts.user
    assert "facts.middle" in plan.prompts.user
    assert "facts.end" in plan.prompts.user
    assert "ControlPointDraft" in plan.prompts.user
    assert "Do not generate timestamps" in plan.prompts.system


def test_host_labels_use_unique_first_names_and_reject_ambiguity(tmp_path: Path) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_plan(database_path, fixture)

    assert resolve_host_labels(["Alice Example", "Bob Example"], plan.chunks) == {
        "Alice Example": "Alice",
        "Bob Example": "Bob",
    }
    with pytest.raises(GenerationError, match="ambiguous|missing"):
        resolve_host_labels(["Alice One", "Alice Two"], plan.chunks)


def test_valid_control_points_pass_grounding(tmp_path: Path) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_plan(database_path, fixture)
    candidates = make_candidates(plan, fixture)

    assert validate_control_point_grounding(candidates, plan) == candidates


def test_any_rss_hosts_policy_allows_dual_alice_with_distinct_evidence(
    tmp_path: Path,
) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_policy_plan(database_path, fixture, "any_rss_hosts")
    candidates = with_candidate_policy(
        make_dual_host_candidates(plan, fixture, "Alice"), "any_rss_hosts"
    )

    assert validate_control_point_grounding(candidates, plan) == candidates
    assert candidates.analogy_host_policy == "any_rss_hosts"
    assert "same RSS host" in plan.prompts.system
    assert "distinct chunk IDs" in plan.prompts.system


def test_any_rss_hosts_policy_allows_synthetic_dual_regina(tmp_path: Path) -> None:
    fixture = build_evaluation_fixture(12)
    speaker_map = {"Alice": "Regina", "Bob": "Kristin"}
    segments = [
        segment.model_copy(
            update={
                "speaker": speaker_map.get(segment.speaker or "", segment.speaker),
                "text": segment.text.replace("Alice", "Regina").replace("Bob", "Kristin"),
            }
        )
        for segment in fixture.document.segments
    ]
    raw = "\n".join(f"{segment.speaker}: {segment.text}" for segment in segments).encode()
    document = TranscriptDocument(
        episode_guid=fixture.episode.guid,
        source_url=fixture.document.source_url,
        sha256=hashlib.sha256(raw).hexdigest(),
        segments=segments,
    )
    regina_fixture = fixture.model_copy(deep=True)
    regina_fixture.document = document
    for fact in regina_fixture.facts:
        fact.text = fact.text.replace("Alice", "Regina").replace("Bob", "Kristin")

    database_path = tmp_path / "regina.sqlite3"
    with Ledger(database_path) as ledger:
        ledger.save_transcript(regina_fixture.episode, document)
        indexed = run_indexing(
            ledger,
            embedder=HashingEmbedder(dimensions=64),
            episode_guid=regina_fixture.episode.guid,
        )
        assert indexed.failed == 0
        plan = build_control_point_plan(
            ledger,
            feed_url=str(regina_fixture.episode.feed_url),
            episode_guid=regina_fixture.episode.guid,
            hosts=["Regina Nuzzo", "Kristin Sainani"],
            unsupported_topic=regina_fixture.abstention_topics[0],
            max_context_chars=120_000,
            analogy_host_policy="any_rss_hosts",
        )

    candidates = make_dual_host_candidates(plan, regina_fixture, "Regina Nuzzo")

    assert {analogy.host for analogy in candidates.analogies} == {"Regina Nuzzo"}
    assert validate_control_point_grounding(candidates, plan) == candidates


def test_default_all_rss_hosts_policy_rejects_dual_alice(tmp_path: Path) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_plan(database_path, fixture)
    candidates = make_dual_host_candidates(plan, fixture, "Alice")

    with pytest.raises(GroundingError, match="cover both RSS hosts"):
        validate_control_point_grounding(candidates, plan)


def test_any_rss_hosts_policy_rejects_duplicate_analogy_evidence(tmp_path: Path) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_policy_plan(database_path, fixture, "any_rss_hosts")
    candidates = make_candidates(plan, fixture)
    candidates.analogies[1] = candidates.analogies[0].model_copy(deep=True)
    candidates = with_candidate_policy(candidates, "any_rss_hosts")

    with pytest.raises(GroundingError, match="distinct chunk"):
        validate_control_point_grounding(candidates, plan)


def test_candidate_and_plan_host_policies_must_match(tmp_path: Path) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_policy_plan(database_path, fixture, "any_rss_hosts")
    candidates = with_candidate_policy(make_candidates(plan, fixture), "all_rss_hosts")

    with pytest.raises(GroundingError, match="policy"):
        validate_control_point_grounding(candidates, plan)


def test_materializer_injects_opt_in_host_policy(tmp_path: Path) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_policy_plan(database_path, fixture, "any_rss_hosts")
    draft = make_draft(plan, make_candidates(plan, fixture))

    candidates = materialize_control_points(draft, plan)

    assert candidates.schema_version == 3
    assert candidates.analogy_host_policy == "any_rss_hosts"
    assert validate_control_point_grounding(candidates, plan) == candidates


def test_materializer_injects_metadata_and_chunk_timestamps(tmp_path: Path) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_plan(database_path, fixture)
    draft = make_draft(plan, make_candidates(plan, fixture))

    candidates = materialize_control_points(draft, plan)

    assert candidates.episode_guid == plan.episode.guid
    assert candidates.transcript_sha256 == plan.transcript_sha256
    assert candidates.schema_version == 3
    assert candidates.analogy_host_policy == "all_rss_hosts"
    chunks = {chunk.chunk_id: chunk for chunk in plan.chunks}
    for fact in (*candidates.facts.begin, *candidates.facts.middle, *candidates.facts.end):
        citation = fact.citations[0]
        chunk = chunks[citation.chunk_id]
        assert citation.start_ms == chunk.start_ms
        assert citation.end_ms == chunk.end_ms
        assert fact.text == (
            f"{citation.quote} [{chunk.chunk_id} | {format_timestamp(chunk.start_ms)}]"
        )
    assert validate_control_point_grounding(candidates, plan) == candidates


def test_draft_schema_rejects_model_supplied_technical_fields(tmp_path: Path) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_plan(database_path, fixture)
    payload = make_draft(plan, make_candidates(plan, fixture)).model_dump(mode="json")

    with pytest.raises(ValidationError):
        ControlPointDraft.model_validate({**payload, "transcript_sha256": "0" * 64})
    with pytest.raises(ValidationError):
        ControlPointDraft.model_validate({**payload, "analogy_host_policy": "any_rss_hosts"})
    with pytest.raises(ValidationError):
        ControlPointDraft.model_validate(
            {
                **payload,
                "facts": {
                    **payload["facts"],
                    "begin": [
                        {**payload["facts"]["begin"][0], "start_ms": 0},
                        *payload["facts"]["begin"][1:],
                    ],
                },
            }
        )


def test_materializer_rejects_unknown_chunks_and_wrong_regions(tmp_path: Path) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_plan(database_path, fixture)

    unknown = make_draft(plan, make_candidates(plan, fixture))
    unknown.facts.begin[0].chunk_id = "missing"
    with pytest.raises(GroundingError, match="outside|unknown"):
        materialize_control_points(unknown, plan)

    wrong_region = make_draft(plan, make_candidates(plan, fixture))
    wrong_region.facts.begin[0].chunk_id = plan.chunks[-1].chunk_id
    with pytest.raises(GroundingError, match="region"):
        materialize_control_points(wrong_region, plan)


def test_control_point_grounding_rejects_stale_hash_and_bad_quotes(tmp_path: Path) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_plan(database_path, fixture)

    stale = make_candidates(plan, fixture).model_copy(update={"transcript_sha256": "0" * 64})
    with pytest.raises(GroundingError, match="hash"):
        validate_control_point_grounding(stale, plan)

    bad_quote = make_candidates(plan, fixture)
    bad_quote.facts.begin[0].citations[0].quote = "Quote not present in the chunk"
    with pytest.raises(GroundingError, match="quote"):
        validate_control_point_grounding(bad_quote, plan)


def test_control_point_grounding_requires_unique_facts_and_region_groups(
    tmp_path: Path,
) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_plan(database_path, fixture)

    duplicate = make_candidates(plan, fixture)
    duplicate.facts.begin[1] = duplicate.facts.begin[0].model_copy(deep=True)
    with pytest.raises(GroundingError, match="distinct"):
        validate_control_point_grounding(duplicate, plan)

    wrong_region = make_candidates(plan, fixture)
    end_fact = next(fact for fact in fixture.facts if fact.fact_id == "end-epsilon")
    wrong_region.facts.begin[0] = make_cited(end_fact.text, end_fact.text, plan.chunks)
    with pytest.raises(GroundingError, match="region"):
        validate_control_point_grounding(wrong_region, plan)


def test_control_point_grounding_requires_exact_evidence_and_host_mapping(
    tmp_path: Path,
) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_plan(database_path, fixture)

    paraphrase = make_candidates(plan, fixture)
    original = paraphrase.facts.begin[0].text
    paraphrase.facts.begin[0].text = f"Paraphrase {original[original.rfind('[') :]}"
    with pytest.raises(GroundingError, match="copied exactly"):
        validate_control_point_grounding(paraphrase, plan)

    addition = make_candidates(plan, fixture)
    original = addition.facts.begin[0].text
    tag_start = original.rfind("[")
    addition.facts.begin[0].text = f"{original[:tag_start]}Outside knowledge {original[tag_start:]}"
    with pytest.raises(GroundingError, match="copied exactly"):
        validate_control_point_grounding(addition, plan)

    wrong_host = make_candidates(plan, fixture)
    wrong_host.analogies[1].host = "Mallory"
    with pytest.raises(GroundingError, match="host"):
        validate_control_point_grounding(wrong_host, plan)


def test_control_point_grounding_requires_fixed_unsupported_topic(tmp_path: Path) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_plan(database_path, fixture)
    candidates = make_candidates(plan, fixture)
    candidates.unsupported_topic.topic = "Another topic"

    with pytest.raises(GroundingError, match="unsupported topic"):
        validate_control_point_grounding(candidates, plan)


def test_control_point_schema_enforces_counts(tmp_path: Path) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_plan(database_path, fixture)
    payload = make_candidates(plan, fixture).model_dump(mode="json")

    with pytest.raises(ValidationError):
        ControlPointCandidates.model_validate(
            {**payload, "facts": {**payload["facts"], "begin": payload["facts"]["begin"][:2]}}
        )
    with pytest.raises(ValidationError):
        ControlPointCandidates.model_validate(
            {**payload, "facts": {**payload["facts"], "end": payload["facts"]["end"][:1]}}
        )
    with pytest.raises(ValidationError):
        ControlPointCandidates.model_validate({**payload, "analogies": payload["analogies"][:1]})

    assert ControlPointCandidates.model_json_schema()["properties"]["schema_version"]["const"] == 3
    schema = ControlPointCandidates.model_json_schema()
    assert "analogy_host_policy" in schema["required"]
    missing_policy = dict(payload)
    missing_policy.pop("analogy_host_policy")
    with pytest.raises(ValidationError):
        ControlPointCandidates.model_validate(missing_policy)
    with pytest.raises(ValidationError):
        ControlPointCandidates.model_validate({**payload, "schema_version": 2})


def test_draft_schema_enforces_region_counts(tmp_path: Path) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_plan(database_path, fixture)
    payload = make_draft(plan, make_candidates(plan, fixture)).model_dump(mode="json")

    with pytest.raises(ValidationError):
        ControlPointDraft.model_validate(
            {**payload, "facts": {**payload["facts"], "end": payload["facts"]["end"][:1]}}
        )


def test_cli_offline_plan_needs_no_mistral_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    rss_path = write_hosts(tmp_path / "hosts.xml", ["Alice", "Bob"])
    output_dir = tmp_path / "plan"
    monkeypatch.setattr(control_points, "MistralApiClient", unexpected_client)

    result = control_points.main(
        [
            *cli_arguments(fixture, database_path, rss_path, output_dir),
            "--offline-plan",
        ]
    )

    assert result == 0
    payload = json.loads((output_dir / "control-point-plan.json").read_text())
    assert payload["paid_call"] is False
    assert payload["mistral_client_constructed"] is False
    assert payload["within_budget"] is True
    assert payload["schema_version"] == 3
    assert payload["analogy_host_policy"] == "all_rss_hosts"
    assert payload["host_labels"] == {"Alice": "Alice", "Bob": "Bob"}


def test_cli_offline_plan_accepts_explicit_host_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    rss_path = write_hosts(tmp_path / "hosts.xml", ["Alice", "Bob"])
    output_dir = tmp_path / "policy-plan"
    monkeypatch.setattr(control_points, "MistralApiClient", unexpected_client)

    result = control_points.main(
        [
            *cli_arguments(fixture, database_path, rss_path, output_dir),
            "--offline-plan",
            "--analogy-host-policy",
            "any_rss_hosts",
        ]
    )

    assert result == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == 3
    assert payload["analogy_host_policy"] == "any_rss_hosts"
    assert payload["mistral_client_constructed"] is False


def test_cli_paid_path_makes_one_call_and_exports_valid_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    plan = make_plan(database_path, fixture)
    payload = make_draft(plan, make_candidates(plan, fixture)).model_dump_json()
    client = FakeClient(payload)
    rss_path = write_hosts(tmp_path / "hosts.xml", ["Alice", "Bob"])
    output_dir = tmp_path / "candidates"
    monkeypatch.setattr(control_points, "MistralApiClient", lambda _settings: client)
    monkeypatch.setenv("PODCAST_RAG_API_KEY", "offline-test-key")

    result = control_points.main(
        [
            *cli_arguments(fixture, database_path, rss_path, output_dir),
            "--yes",
        ]
    )

    assert result == 0
    assert client.calls == 1
    assert (output_dir / "control-points.json").exists()
    assert json.loads(capsys.readouterr().out)["attempts"] == 1


def test_cli_overflow_stops_before_client_construction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    rss_path = write_hosts(tmp_path / "hosts.xml", ["Alice", "Bob"])
    output_dir = tmp_path / "candidates"
    monkeypatch.setattr(control_points, "MistralApiClient", unexpected_client)

    result = control_points.main(
        [
            *cli_arguments(fixture, database_path, rss_path, output_dir),
            "--max-context-chars",
            "1",
            "--yes",
        ]
    )

    assert result == 2
    assert "CONTEXT_BUDGET_EXCEEDED" in capsys.readouterr().err
    assert not (output_dir / "control-points.json").exists()


def test_cli_schema_failure_has_no_retry_or_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture, database_path = indexed_fixture(tmp_path)
    client = FakeClient("{}")
    rss_path = write_hosts(tmp_path / "hosts.xml", ["Alice", "Bob"])
    output_dir = tmp_path / "candidates"
    monkeypatch.setattr(control_points, "MistralApiClient", lambda _settings: client)
    monkeypatch.setenv("PODCAST_RAG_API_KEY", "offline-test-key")

    result = control_points.main(
        [
            *cli_arguments(fixture, database_path, rss_path, output_dir),
            "--yes",
        ]
    )

    assert result == 2
    assert client.calls == 1
    assert not (output_dir / "control-points.json").exists()
