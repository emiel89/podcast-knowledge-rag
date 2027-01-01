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
    link: HttpUrl | None = None
    guid_source: Literal["guid", "link"] = "guid"
    published_at: datetime | None = None
    transcript: TranscriptRef | None = None


DiscoveryStatus = Literal["found", "blocked", "unreachable", "incomplete"]
DiscoverySourceKind = Literal["rss", "show_notes", "html", "uploaded_text"]
DiscoveryIdentityStatus = Literal["complete", "incomplete"]


class DiscoveryReport(StrictModel):
    schema_version: Literal[1] = 1
    feed_url: HttpUrl
    episode_guid: str | None = None
    title: str | None = None
    source_url: HttpUrl | None = None
    source_kind: DiscoverySourceKind | None = None
    transcript_ref: TranscriptRef | None = None
    status: DiscoveryStatus
    identity_status: DiscoveryIdentityStatus
    metadata_status: Literal["complete", "incomplete"]
    completeness_status: Literal["verified", "unverified"]
    timing_status: Literal["exact", "derived", "partial", "unavailable"]
    speaker_status: Literal["labelled", "unlabelled"]
    content_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    indexing_eligible: bool = False
    generation_eligible: bool = False
    errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_eligibility(self) -> Self:
        complete_identity = self.identity_status == "complete" and self.episode_guid is not None
        complete_metadata = complete_identity and self.metadata_status == "complete"
        has_content = self.content_sha256 is not None
        if self.indexing_eligible and (
            self.status != "found"
            or not complete_metadata
            or not has_content
            or self.errors
            or self.source_kind not in {"rss", "show_notes"}
            or self.timing_status not in {"exact", "derived"}
        ):
            raise ValueError("indexing_eligible requires complete RSS-backed discovery evidence")
        if self.generation_eligible and (
            not self.indexing_eligible
            or self.completeness_status != "verified"
            or self.timing_status != "exact"
            or self.speaker_status != "labelled"
        ):
            raise ValueError("generation_eligible requires complete strict discovery evidence")
        return self


class DiscoveryReportBatch(StrictModel):
    schema_version: Literal[1] = 1
    mode: Literal["offline"] = "offline"
    feeds: int = Field(ge=0)
    reports: list[DiscoveryReport] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


TxtTiming = Literal["source", "derived", "unavailable"]
TxtLayout = Literal[
    "plain_single_line",
    "plain_multiline",
    "timestamped_lines",
    "transistor_timed",
]
TxtTimingStatus = Literal["exact", "derived", "partial", "unavailable"]
TxtSpeakerStatus = Literal["labelled", "unlabelled"]
TxtMetadataStatus = Literal["complete", "incomplete"]
TxtCompletenessStatus = Literal["verified", "unverified"]


class TxtSegment(StrictModel):
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    speaker: str | None
    text: str = Field(min_length=1)
    timing: TxtTiming

    @model_validator(mode="after")
    def validate_timing(self) -> Self:
        if self.timing == "unavailable":
            if self.start_ms is not None or self.end_ms is not None:
                raise ValueError("unavailable TXT timing must not have timestamps")
        elif self.timing == "source":
            if self.start_ms is None or self.end_ms is None:
                raise ValueError("source TXT timing requires start and end")
        elif self.start_ms is None:
            raise ValueError("derived TXT timing requires a start")
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError("TXT end_ms must be greater than or equal to start_ms")
        return self


class TxtParseReport(StrictModel):
    schema_version: Literal[1] = 1
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    byte_count: int = Field(ge=1)
    layout: TxtLayout
    segment_count: int = Field(ge=1)
    timed_segment_count: int = Field(ge=0)
    speaker_labelled_segment_count: int = Field(ge=0)
    timing_status: TxtTimingStatus
    speaker_status: TxtSpeakerStatus
    monotonic: bool
    content_preserved: bool
    metadata_status: TxtMetadataStatus
    completeness_status: TxtCompletenessStatus
    generation_eligible: bool
    errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_report(self) -> Self:
        if self.timed_segment_count > self.segment_count:
            raise ValueError("timed segment count exceeds segment count")
        if self.speaker_labelled_segment_count > self.segment_count:
            raise ValueError("speaker-labelled segment count exceeds segment count")
        if self.generation_eligible and (
            self.errors
            or not self.monotonic
            or not self.content_preserved
            or self.metadata_status != "complete"
            or self.completeness_status != "verified"
            or self.timing_status != "exact"
            or self.speaker_status != "labelled"
            or self.timed_segment_count != self.segment_count
            or self.speaker_labelled_segment_count != self.segment_count
        ):
            raise ValueError("generation_eligible requires complete strict TXT evidence")
        return self


class TxtParseResult(StrictModel):
    report: TxtParseReport
    segments: list[TxtSegment] = Field(min_length=1)
    metadata_lines: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        if self.report.segment_count != len(self.segments):
            raise ValueError("TXT report segment count does not match segments")
        timed_count = sum(segment.start_ms is not None for segment in self.segments)
        if self.report.timed_segment_count != timed_count:
            raise ValueError("TXT report timed count does not match segments")
        speaker_count = sum(bool(segment.speaker) for segment in self.segments)
        if self.report.speaker_labelled_segment_count != speaker_count:
            raise ValueError("TXT report speaker count does not match segments")
        return self


SourceLimitedIdentityStatus = Literal["rss_verified", "user_supplied", "unverified"]
SourceLimitedMetadataStatus = Literal["complete", "incomplete"]
SourceLimitedTimingStatus = Literal["exact", "derived", "partial", "unavailable"]
SourceLimitedSpeakerStatus = Literal["labelled", "partial", "unlabelled"]
SourceLimitedCompletenessStatus = Literal["verified", "unverified"]
SourceLimitedCoverageStatus = Literal["selective", "comprehensive"]
SOURCE_LIMITED_LOCAL_KEY_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"


class SourceLimitedSegment(StrictModel):
    ordinal: int = Field(ge=0)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    speaker: str | None = Field(default=None, min_length=1)
    text: str = Field(min_length=1)
    timing: TxtTiming

    @model_validator(mode="after")
    def validate_timing(self) -> Self:
        if self.start_ms is None and self.end_ms is not None:
            raise ValueError("null segment start requires a null end")
        if self.timing == "unavailable":
            if self.start_ms is not None or self.end_ms is not None:
                raise ValueError("unavailable segment timing must have null timestamps")
        elif self.timing == "source":
            if self.start_ms is None or self.end_ms is None:
                raise ValueError("source segment timing requires start and end")
        elif self.start_ms is None:
            raise ValueError("derived segment timing requires a start")
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError("segment end_ms must be greater than or equal to start_ms")
        return self


class SourceLimitedDocument(StrictModel):
    schema_version: Literal[1] = 1
    profile: Literal["source_limited"] = "source_limited"
    local_episode_key: str = Field(pattern=SOURCE_LIMITED_LOCAL_KEY_PATTERN)
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    identity_status: SourceLimitedIdentityStatus
    metadata_status: SourceLimitedMetadataStatus
    timing_status: SourceLimitedTimingStatus
    speaker_status: SourceLimitedSpeakerStatus
    completeness_status: SourceLimitedCompletenessStatus
    coverage_status: SourceLimitedCoverageStatus = "selective"
    layout: TxtLayout
    source_url: HttpUrl | None = None
    episode_title: str | None = None
    metadata_lines: list[str] = Field(default_factory=list)
    segments: list[SourceLimitedSegment] = Field(min_length=1)
    content_preserved: Literal[True] = True

    @model_validator(mode="after")
    def validate_evidence_statuses(self) -> Self:
        if self.coverage_status == "comprehensive" and self.completeness_status != "verified":
            raise ValueError("comprehensive coverage requires verified completeness")
        if [segment.ordinal for segment in self.segments] != list(range(len(self.segments))):
            raise ValueError("source-limited segment ordinals must be contiguous")
        labelled = sum(segment.speaker is not None for segment in self.segments)
        expected_speakers: SourceLimitedSpeakerStatus = (
            "unlabelled"
            if labelled == 0
            else "labelled"
            if labelled == len(self.segments)
            else "partial"
        )
        if self.speaker_status != expected_speakers:
            raise ValueError("speaker_status does not match the segment labels")
        if all(
            segment.timing == "source"
            and segment.start_ms is not None
            and segment.end_ms is not None
            for segment in self.segments
        ):
            expected_timing: SourceLimitedTimingStatus = "exact"
        elif all(
            segment.start_ms is not None and segment.end_ms is not None for segment in self.segments
        ):
            expected_timing = "derived"
        elif all(segment.start_ms is None and segment.end_ms is None for segment in self.segments):
            expected_timing = "unavailable"
        else:
            expected_timing = "partial"
        if self.timing_status != expected_timing:
            raise ValueError("timing_status does not match the segment timestamps")
        return self


class SourceLimitedChunk(StrictModel):
    chunk_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    local_episode_key: str = Field(pattern=SOURCE_LIMITED_LOCAL_KEY_PATTERN)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ordinal: int = Field(ge=0)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    speakers: list[str] = Field(default_factory=list)
    text: str = Field(min_length=1)
    timing_status: SourceLimitedTimingStatus
    speaker_status: SourceLimitedSpeakerStatus

    @model_validator(mode="after")
    def validate_optional_evidence(self) -> Self:
        if self.start_ms is None and self.end_ms is not None:
            raise ValueError("null chunk start requires a null end")
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError("chunk end_ms must be greater than or equal to start_ms")
        if self.timing_status == "unavailable" and (
            self.start_ms is not None or self.end_ms is not None
        ):
            raise ValueError("unavailable chunk timing must have null timestamps")
        if self.timing_status in {"exact", "derived"} and (
            self.start_ms is None or self.end_ms is None
        ):
            raise ValueError(f"{self.timing_status} chunk timing requires start and end")
        if any(not speaker.strip() for speaker in self.speakers):
            raise ValueError("chunk speaker labels must be nonempty")
        if self.speaker_status == "unlabelled" and self.speakers:
            raise ValueError("unlabelled chunks cannot have speaker labels")
        if self.speaker_status != "unlabelled" and not self.speakers:
            raise ValueError("labelled or partial chunks require speaker labels")
        return self


class SourceLimitedRetrievalQuery(StrictModel):
    local_episode_key: str = Field(pattern=SOURCE_LIMITED_LOCAL_KEY_PATTERN)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    query: str = Field(min_length=1)
    top_k: int = Field(default=8, ge=1, le=50)


class SourceLimitedRetrievedChunk(StrictModel):
    chunk: SourceLimitedChunk
    vector_score: float = Field(ge=0, le=1)
    bm25_score: float = Field(ge=0, le=1)
    hybrid_score: float = Field(ge=0, le=1)


class HtmlTranscriptSegment(StrictModel):
    chunk_index: int = Field(ge=0)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    speaker: str | None = None
    text: str = Field(min_length=1)
    source_timestamp: str | None = None
    timing: TxtTiming

    @model_validator(mode="after")
    def validate_timing(self) -> Self:
        if self.timing == "unavailable":
            if self.start_ms is not None or self.end_ms is not None:
                raise ValueError("unavailable HTML timing must not have timestamps")
        elif self.timing == "source":
            if self.start_ms is None or self.end_ms is None or self.source_timestamp is None:
                raise ValueError("source HTML timing requires timestamps")
        elif self.start_ms is None:
            raise ValueError("derived HTML timing requires a start")
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError("HTML end_ms must be greater than or equal to start_ms")
        return self


class HtmlParseReport(StrictModel):
    schema_version: Literal[1] = 1
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    byte_count: int = Field(ge=1)
    segment_count: int = Field(ge=1)
    timed_segment_count: int = Field(ge=0)
    speaker_labelled_segment_count: int = Field(ge=0)
    timing_status: TxtTimingStatus
    speaker_status: TxtSpeakerStatus
    monotonic: bool
    content_preserved: bool
    errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_report(self) -> Self:
        if self.timed_segment_count > self.segment_count:
            raise ValueError("timed segment count exceeds segment count")
        if self.speaker_labelled_segment_count > self.segment_count:
            raise ValueError("speaker-labelled segment count exceeds segment count")
        return self


class HtmlTranscriptResult(StrictModel):
    report: HtmlParseReport
    segments: list[HtmlTranscriptSegment] = Field(min_length=1)
    title: str | None = None
    canonical_url: HttpUrl | None = None
    episode_guid: str | None = None
    duration_ms: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        if self.report.segment_count != len(self.segments):
            raise ValueError("HTML report segment count does not match segments")
        timed_count = sum(segment.start_ms is not None for segment in self.segments)
        if self.report.timed_segment_count != timed_count:
            raise ValueError("HTML report timed count does not match segments")
        speaker_count = sum(bool(segment.speaker) for segment in self.segments)
        if self.report.speaker_labelled_segment_count != speaker_count:
            raise ValueError("HTML report speaker count does not match segments")
        return self


class TranscriptDocument(StrictModel):
    episode_guid: str = Field(min_length=1)
    source_url: HttpUrl
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    segments: list[TranscriptSegment] = Field(min_length=1)
    txt_report: TxtParseReport | None = None

    @model_validator(mode="after")
    def validate_txt_report(self) -> Self:
        if self.txt_report is not None:
            if self.txt_report.sha256 != self.sha256:
                raise ValueError("TXT report hash does not match transcript hash")
            if self.txt_report.segment_count != len(self.segments):
                raise ValueError("TXT report segment count does not match document")
        return self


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
