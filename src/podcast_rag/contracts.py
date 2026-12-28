import re
from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

INLINE_CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9_-]+) \| (\d{2,}:\d{2}:\d{2})\]")
CITATION_TERMINATION_DESCRIPTION = (
    "Supported text with inline citation tags as the final characters; "
    "no trailing punctuation or prose. Tags must match the citations array "
    "in number and order."
)
CLOZE_MARKER_DESCRIPTION = (
    'For card_type="cloze", front must wrap hidden text as {{c1::hidden text}}, '
    "with opening {{c1:: and closing }}. Put the marker in front, not in back."
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class TranscriptSegment(StrictModel):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    speaker: str | None
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_time_range(self) -> Self:
        if self.end_ms < self.start_ms:
            raise ValueError("end_ms must be greater than or equal to start_ms")
        return self


class Citation(StrictModel):
    chunk_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    quote: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_time_range(self) -> Self:
        if self.end_ms < self.start_ms:
            raise ValueError("end_ms must be greater than or equal to start_ms")
        return self


def format_timestamp(start_ms: int) -> str:
    total_seconds = start_ms // 1000
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def validate_inline_citations(text: str, citations: list[Citation]) -> None:
    matches = list(INLINE_CITATION_PATTERN.finditer(text))
    if not matches:
        raise ValueError("missing inline citation")

    trailing_text = text[matches[0].start() :]
    if INLINE_CITATION_PATTERN.sub("", trailing_text).strip():
        raise ValueError("text must end with inline citation tags")

    actual = [(match.group(1), match.group(2)) for match in matches]
    expected = [(citation.chunk_id, format_timestamp(citation.start_ms)) for citation in citations]
    if actual != expected:
        raise ValueError("inline citation does not match citation metadata")


class CitedText(StrictModel):
    text: str = Field(min_length=1, description=CITATION_TERMINATION_DESCRIPTION)
    citations: list[Citation] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_citations(self) -> Self:
        validate_inline_citations(self.text, self.citations)
        return self


class Flashcard(StrictModel):
    card_type: Literal["qa", "cloze"] = Field(description=CLOZE_MARKER_DESCRIPTION)
    front: str = Field(min_length=1, description=CLOZE_MARKER_DESCRIPTION)
    back: str = Field(min_length=1, description=CITATION_TERMINATION_DESCRIPTION)
    citations: list[Citation] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_card(self) -> Self:
        validate_inline_citations(self.back, self.citations)
        if self.card_type == "cloze" and not ("{{c1::" in self.front and "}}" in self.front):
            raise ValueError("cloze flashcards require a {{c1::...}} marker")
        return self


class QuizItem(StrictModel):
    kind: Literal["multiple_choice", "short_answer"]
    question: str = Field(min_length=1)
    options: list[str] | None = None
    correct_option: int | None = None
    answer_key: str = Field(min_length=1, description=CITATION_TERMINATION_DESCRIPTION)
    citations: list[Citation] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_quiz_item(self) -> Self:
        validate_inline_citations(self.answer_key, self.citations)
        if self.kind == "multiple_choice":
            if self.options is None or len(self.options) < 2:
                raise ValueError("options must contain at least two choices")
            if self.correct_option is None or not 0 <= self.correct_option < len(self.options):
                raise ValueError("correct_option must identify an available option")
        else:
            if self.options is not None:
                raise ValueError("options must be None for short_answer items")
            if self.correct_option is not None:
                raise ValueError("correct_option must be None for short_answer items")
        return self


class FeedRef(StrictModel):
    feed_url: HttpUrl
    title: str | None = None


class TranscriptRef(StrictModel):
    url: HttpUrl
    format: Literal["srt", "vtt", "json", "txt"]
    source: Literal["podcast_ns", "show_notes"]


class EpisodeRef(StrictModel):
    guid: str = Field(min_length=1)
    feed_url: HttpUrl
    title: str = Field(min_length=1)
    published_at: datetime | None = None
    transcript: TranscriptRef | None = None


class TranscriptDocument(StrictModel):
    episode_guid: str = Field(min_length=1)
    source_url: HttpUrl
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    segments: list[TranscriptSegment] = Field(min_length=1)


class Chunk(StrictModel):
    chunk_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    episode_guid: str = Field(min_length=1)
    feed_url: HttpUrl
    transcript_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ordinal: int = Field(ge=0)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    speakers: list[str] = Field(default_factory=list)
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_time_range(self) -> Self:
        if self.end_ms < self.start_ms:
            raise ValueError("end_ms must be greater than or equal to start_ms")
        return self


class RetrievedChunk(StrictModel):
    chunk: Chunk
    vector_score: float
    bm25_score: float
    hybrid_score: float


class RetrievalQuery(StrictModel):
    episode_guid: str = Field(min_length=1)
    query: str = Field(min_length=1)
    top_k: int = Field(default=8, ge=1, le=50)


class Concept(StrictModel):
    name: str = Field(min_length=1)
    explanation: CitedText


class CoreSummary(StrictModel):
    episode_guid: str = Field(min_length=1)
    major_points: list[CitedText] = Field(default_factory=list)
    concepts: list[Concept] = Field(default_factory=list)


class HostFraming(StrictModel):
    host: str = Field(min_length=1)
    kind: Literal["analogy", "mental_model", "method", "domain_explanation"]
    framing: CitedText


class HostUniqueFraming(StrictModel):
    episode_guid: str = Field(min_length=1)
    entries: list[HostFraming] = Field(default_factory=list)


class ActiveRecall(StrictModel):
    episode_guid: str = Field(min_length=1)
    flashcards: list[Flashcard] = Field(default_factory=list)
    quiz_items: list[QuizItem] = Field(default_factory=list)


class Abstention(StrictModel):
    topic: str = Field(min_length=1)
    marker: Literal["[NOT IN TRANSCRIPT]"] = "[NOT IN TRANSCRIPT]"
    reason: str = Field(min_length=1)


class EpisodeStudyGuide(StrictModel):
    schema_version: Literal[1] = 1
    episode_guid: str = Field(min_length=1)
    feed_url: HttpUrl
    episode_title: str = Field(min_length=1)
    transcript_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    summary: CoreSummary
    host_framing: HostUniqueFraming
    active_recall: ActiveRecall
    abstentions: list[Abstention] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_episode_consistency(self) -> Self:
        nested_episode_ids = (
            self.summary.episode_guid,
            self.host_framing.episode_guid,
            self.active_recall.episode_guid,
        )
        if any(episode_guid != self.episode_guid for episode_guid in nested_episode_ids):
            raise ValueError("nested episode_guid values must match the study guide")
        return self
