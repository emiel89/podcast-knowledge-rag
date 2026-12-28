from typing import Any

import pytest
from pydantic import ValidationError

from podcast_rag.contracts import (
    Citation,
    CitedText,
    EpisodeStudyGuide,
    Flashcard,
    QuizItem,
    TranscriptSegment,
)


def make_citation() -> Citation:
    return Citation(
        chunk_id="chunk-1",
        start_ms=65_000,
        end_ms=70_000,
        quote="Supported transcript text",
    )


def test_transcript_segment_rejects_invalid_timestamps() -> None:
    with pytest.raises(ValidationError):
        TranscriptSegment(start_ms=-1, end_ms=10, speaker=None, text="Hello")

    with pytest.raises(ValidationError):
        TranscriptSegment(start_ms=20, end_ms=10, speaker=None, text="Hello")


def test_cited_text_requires_at_least_one_citation() -> None:
    with pytest.raises(ValidationError):
        CitedText(text="A claim", citations=[])


def test_cited_text_requires_matching_inline_citation() -> None:
    with pytest.raises(ValidationError, match="inline citation"):
        CitedText(text="A claim", citations=[make_citation()])

    with pytest.raises(ValidationError, match="does not match"):
        CitedText(
            text="A claim [chunk-2 | 00:01:05]",
            citations=[make_citation()],
        )

    parsed = CitedText(
        text="A claim [chunk-1 | 00:01:05]",
        citations=[make_citation()],
    )
    assert parsed.citations[0].chunk_id == "chunk-1"


def test_cited_text_rejects_prose_after_inline_citation() -> None:
    with pytest.raises(ValidationError, match="end with inline citation tags"):
        CitedText(
            text="A claim [chunk-1 | 00:01:05]. Extra prose",
            citations=[make_citation()],
        )


def test_flashcard_answer_requires_inline_citation() -> None:
    with pytest.raises(ValidationError, match="inline citation"):
        Flashcard(
            card_type="qa",
            front="What is stated?",
            back="An answer",
            citations=[make_citation()],
        )

    parsed = Flashcard(
        card_type="qa",
        front="What is stated?",
        back="An answer [chunk-1 | 00:01:05]",
        citations=[make_citation()],
    )
    assert parsed.front == "What is stated?"


def test_flashcard_rejects_prose_after_inline_citation() -> None:
    with pytest.raises(ValidationError, match="end with inline citation tags"):
        Flashcard(
            card_type="qa",
            front="What is stated?",
            back="An answer [chunk-1 | 00:01:05]. Extra prose",
            citations=[make_citation()],
        )


def test_cloze_flashcard_requires_cloze_marker() -> None:
    with pytest.raises(ValidationError, match="cloze"):
        Flashcard(
            card_type="cloze",
            front="A statement without a marker",
            back="An answer [chunk-1 | 00:01:05]",
            citations=[make_citation()],
        )

    with pytest.raises(ValidationError, match="cloze"):
        Flashcard(
            card_type="cloze",
            front="A statement with {{c1::hidden text",
            back="An answer [chunk-1 | 00:01:05]",
            citations=[make_citation()],
        )

    parsed = Flashcard(
        card_type="cloze",
        front="A sentence with {{c1::hidden text}}.",
        back="An answer [chunk-1 | 00:01:05]",
        citations=[make_citation()],
    )
    assert parsed.front == "A sentence with {{c1::hidden text}}."


def quiz_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "kind": "multiple_choice",
        "question": "What is stated?",
        "options": ["First", "Second"],
        "correct_option": 0,
        "answer_key": "First [chunk-1 | 00:01:05]",
        "citations": [make_citation()],
    }
    data.update(overrides)
    return data


def test_multiple_choice_quiz_validates_answer_selection() -> None:
    with pytest.raises(ValidationError, match="correct_option"):
        QuizItem.model_validate(quiz_data(correct_option=2))

    with pytest.raises(ValidationError, match="options"):
        QuizItem.model_validate(quiz_data(options=["Only one"]))

    parsed = QuizItem.model_validate(quiz_data())
    assert parsed.correct_option == 0


def test_short_answer_quiz_rejects_multiple_choice_fields() -> None:
    with pytest.raises(ValidationError, match="options"):
        QuizItem.model_validate(
            quiz_data(
                kind="short_answer",
                correct_option=None,
            )
        )

    parsed = QuizItem.model_validate(
        quiz_data(
            kind="short_answer",
            options=None,
            correct_option=None,
            answer_key="First [chunk-1 | 00:01:05]",
        )
    )
    assert parsed.kind == "short_answer"


def test_quiz_rejects_prose_after_inline_citation() -> None:
    with pytest.raises(ValidationError, match="end with inline citation tags"):
        QuizItem.model_validate(
            quiz_data(
                kind="short_answer",
                options=None,
                correct_option=None,
                answer_key="First [chunk-1 | 00:01:05]. Extra prose",
            )
        )


def test_citation_schema_describes_final_tags() -> None:
    definitions = EpisodeStudyGuide.model_json_schema()["$defs"]
    fields = (
        ("CitedText", "text"),
        ("Flashcard", "back"),
        ("QuizItem", "answer_key"),
    )

    for model_name, field_name in fields:
        description = definitions[model_name]["properties"][field_name].get("description", "")
        assert "final characters" in description
        assert "no trailing punctuation or prose" in description
        assert "number and order" in description


def test_cloze_schema_describes_marker_requirement() -> None:
    properties = EpisodeStudyGuide.model_json_schema()["$defs"]["Flashcard"]["properties"]

    for field_name in ("card_type", "front"):
        description = properties[field_name].get("description", "")
        assert "cloze" in description
        assert "{{c1::" in description
        assert "front" in description
        assert "back" in description


def test_models_reject_extra_fields() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        Citation.model_validate(
            {
                "chunk_id": "chunk-1",
                "start_ms": 0,
                "end_ms": 1_000,
                "quote": "Text",
                "unexpected": True,
            }
        )
