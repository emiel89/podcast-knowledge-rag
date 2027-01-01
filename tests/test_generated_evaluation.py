from podcast_rag.contracts import (
    Abstention,
    ActiveRecall,
    Chunk,
    Citation,
    Concept,
    CoreSummary,
    EpisodeStudyGuide,
    Flashcard,
    HostUniqueFraming,
    QuizItem,
)
from podcast_rag.evaluation.contracts import EvaluationFixture, EvaluationReport
from podcast_rag.evaluation.fixture import build_evaluation_fixture
from podcast_rag.evaluation.generated import evaluate_generated_guide
from podcast_rag.evaluation.report import build_evaluation_report
from podcast_rag.generation.context import ContextBudget, select_full_context
from podcast_rag.indexing.chunking import chunk_transcript
from tests.grounding_helpers import cited_text, inline_text


def make_generated_guide(fixture: EvaluationFixture) -> EpisodeStudyGuide:
    chunks = chunk_transcript(fixture.episode, fixture.document)
    facts_with_citations = []
    for fact in fixture.facts:
        chunk = next(chunk for chunk in chunks if fact.text in chunk.text)
        citation = Citation(
            chunk_id=chunk.chunk_id,
            start_ms=chunk.start_ms,
            end_ms=chunk.end_ms,
            quote=fact.text,
        )
        facts_with_citations.append((fact, citation))

    first_citation = facts_with_citations[0][1]
    multiple_choice = [
        QuizItem(
            kind="multiple_choice",
            question=f"Multiple choice {index}",
            options=["Supported answer", "Alternative"],
            correct_option=0,
            answer_key=inline_text("Supported answer", first_citation),
            citations=[first_citation],
        )
        for index in range(3)
    ]
    short_answer = [
        QuizItem(
            kind="short_answer",
            question=f"Short answer {index}",
            options=None,
            correct_option=None,
            answer_key=inline_text("Supported answer", first_citation),
            citations=[first_citation],
        )
        for index in range(3)
    ]
    return EpisodeStudyGuide(
        schema_version=1,
        episode_guid=fixture.episode.guid,
        feed_url=fixture.episode.feed_url,
        episode_title=fixture.episode.title,
        transcript_sha256=fixture.document.sha256,
        summary=CoreSummary(
            episode_guid=fixture.episode.guid,
            major_points=[
                cited_text(fact.text, citation) for fact, citation in facts_with_citations
            ],
            concepts=[
                Concept(
                    name=fact.fact_id,
                    explanation=cited_text(fact.text, citation),
                )
                for fact, citation in facts_with_citations
            ],
        ),
        host_framing=HostUniqueFraming(episode_guid=fixture.episode.guid),
        active_recall=ActiveRecall(
            episode_guid=fixture.episode.guid,
            flashcards=[
                Flashcard(
                    card_type="qa",
                    front="What is stated?",
                    back=inline_text("Supported answer", first_citation),
                    citations=[first_citation],
                ),
                Flashcard(
                    card_type="cloze",
                    front="A statement with {{c1::a marker}}",
                    back=inline_text("Supported answer", first_citation),
                    citations=[first_citation],
                ),
            ],
            quiz_items=multiple_choice + short_answer,
        ),
        abstentions=[
            Abstention(
                topic=topic,
                reason="No supporting retrieved context",
            )
            for topic in fixture.abstention_topics
        ],
    )


def make_context_report(
    fixture: EvaluationFixture,
) -> tuple[EvaluationReport, list[Chunk]]:
    chunks = chunk_transcript(fixture.episode, fixture.document)
    selection = select_full_context(
        chunks,
        fixed_prompt_characters=0,
        max_context_chars=120_000,
    )
    report = build_evaluation_report(
        fixture=fixture,
        chunks=chunks,
        baseline=[],
        selection=selection,
        budget=ContextBudget(
            max_context_chars=120_000,
            max_output_tokens=16_000,
            timeout_seconds=300,
            max_attempts=1,
        ),
        model="mistral-5-flash",
        input_cost_per_million_usd=0.21,
        output_cost_per_million_usd=0.60,
    )
    return report, chunks


def test_generated_evaluation_passes_and_reports_quality_metrics() -> None:
    fixture = build_evaluation_fixture(12)
    report, chunks = make_context_report(fixture)
    guide = make_generated_guide(fixture)

    evaluated = evaluate_generated_guide(
        report,
        fixture=fixture,
        chunks=chunks,
        guide=guide,
    )

    assert evaluated.validation_status == "passed"
    assert evaluated.validation_errors == []
    assert evaluated.generated_missing_fact_ids == []
    assert evaluated.generated_covered_fact_ids == [fact.fact_id for fact in fixture.facts]
    assert evaluated.missing_abstention_topics == []
    assert evaluated.generated_metrics is not None
    assert evaluated.generated_metrics.multiple_choice_quiz_items == 3
    assert evaluated.generated_metrics.short_answer_quiz_items == 3
    assert evaluated.generated_metrics.qa_flashcards == 1
    assert evaluated.generated_metrics.cloze_flashcards == 1
    assert evaluated.generated_metrics.mean_concept_quote_token_overlap == 1.0
    assert evaluated.generated_regions is not None
    assert all(region.coverage_pct == 100 for region in evaluated.generated_regions)


def test_generated_evaluation_allows_omitted_final_period_before_citations() -> None:
    fixture = build_evaluation_fixture(12)
    report, chunks = make_context_report(fixture)
    guide = make_generated_guide(fixture)
    for major_point in guide.summary.major_points:
        major_point.text = major_point.text.replace(". [", " [")
    for concept in guide.summary.concepts:
        concept.explanation.text = concept.explanation.text.replace(". [", " [")
    for entry in guide.host_framing.entries:
        entry.framing.text = entry.framing.text.replace(". [", " [")
    for flashcard in guide.active_recall.flashcards:
        flashcard.back = flashcard.back.replace(". [", " [")
    for quiz_item in guide.active_recall.quiz_items:
        quiz_item.answer_key = quiz_item.answer_key.replace(". [", " [")

    evaluated = evaluate_generated_guide(
        report,
        fixture=fixture,
        chunks=chunks,
        guide=guide,
    )

    assert evaluated.validation_status == "passed"
    assert evaluated.generated_covered_fact_ids == [fact.fact_id for fact in fixture.facts]
    assert evaluated.generated_missing_fact_ids == []


def test_generated_evaluation_fails_insufficient_quiz_mix() -> None:
    fixture = build_evaluation_fixture(12)
    report, chunks = make_context_report(fixture)
    guide = make_generated_guide(fixture)
    guide.active_recall.quiz_items = guide.active_recall.quiz_items[:3]

    evaluated = evaluate_generated_guide(
        report,
        fixture=fixture,
        chunks=chunks,
        guide=guide,
    )

    assert evaluated.validation_status == "failed"
    assert any("at least 3" in error for error in evaluated.validation_errors)
    assert evaluated.generated_metrics is not None
    assert evaluated.generated_metrics.multiple_choice_quiz_items == 3
    assert evaluated.generated_metrics.short_answer_quiz_items == 0


def test_generated_evaluation_fails_missing_expected_abstention() -> None:
    fixture = build_evaluation_fixture(12)
    report, chunks = make_context_report(fixture)
    guide = make_generated_guide(fixture)
    guide.abstentions = []

    evaluated = evaluate_generated_guide(
        report,
        fixture=fixture,
        chunks=chunks,
        guide=guide,
    )

    assert evaluated.validation_status == "failed"
    assert evaluated.missing_abstention_topics == fixture.abstention_topics
    assert any(
        "Missing expected abstention topics" in error for error in evaluated.validation_errors
    )


def test_generated_evaluation_reports_combined_contract_failures() -> None:
    fixture = build_evaluation_fixture(12)
    report, chunks = make_context_report(fixture)
    guide = make_generated_guide(fixture)
    guide.active_recall.quiz_items = guide.active_recall.quiz_items[:3]
    guide.abstentions = []

    evaluated = evaluate_generated_guide(
        report,
        fixture=fixture,
        chunks=chunks,
        guide=guide,
    )

    assert evaluated.validation_status == "failed"
    assert any("at least 3" in error for error in evaluated.validation_errors)
    assert any(
        "Missing expected abstention topics" in error for error in evaluated.validation_errors
    )


def test_generated_evaluation_reports_concept_quote_overlap() -> None:
    fixture = build_evaluation_fixture(12)
    report, chunks = make_context_report(fixture)
    guide = make_generated_guide(fixture)
    citation = guide.summary.concepts[0].explanation.citations[0]
    guide.summary.concepts[0].explanation = cited_text(
        "Unrelated vocabulary",
        citation,
    )

    evaluated = evaluate_generated_guide(
        report,
        fixture=fixture,
        chunks=chunks,
        guide=guide,
    )

    assert evaluated.generated_metrics is not None
    assert 0 <= evaluated.generated_metrics.mean_concept_quote_token_overlap < 1
