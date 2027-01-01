from podcast_rag.contracts import (
    ActiveRecall,
    Chunk,
    Citation,
    CitedText,
    Concept,
    CoreSummary,
    EpisodeRef,
    EpisodeStudyGuide,
    Flashcard,
    HostFraming,
    HostUniqueFraming,
    QuizItem,
    RetrievedChunk,
    TranscriptRef,
    format_timestamp,
)


def make_episode() -> EpisodeRef:
    return EpisodeRef(
        guid="episode-1",
        feed_url="https://example.com/feed.xml",
        title="Episode One",
        transcript=TranscriptRef(
            url="https://example.com/transcript.srt",
            format="srt",
            source="podcast_ns",
        ),
    )


def make_chunk() -> Chunk:
    return Chunk(
        chunk_id="chunk-1",
        episode_guid="episode-1",
        feed_url="https://example.com/feed.xml",
        transcript_sha256="a" * 64,
        ordinal=0,
        start_ms=0,
        end_ms=10_000,
        speakers=["Alice", "Bob"],
        text=(
            "Alice: Retrieval is a filter that grounds every answer in evidence.\n"
            "Bob: A contrasting view is also stated."
        ),
    )


def make_citation(
    chunk: Chunk,
    *,
    quote: str = "Retrieval is a filter",
    start_ms: int = 0,
    end_ms: int = 5_000,
) -> Citation:
    return Citation(
        chunk_id=chunk.chunk_id,
        start_ms=start_ms,
        end_ms=end_ms,
        quote=quote,
    )


def inline_text(text: str, citation: Citation) -> str:
    return f"{text} [{citation.chunk_id} | {format_timestamp(citation.start_ms)}]"


def cited_text(text: str, citation: Citation) -> CitedText:
    return CitedText(text=inline_text(text, citation), citations=[citation])


def make_retrieved(chunk: Chunk) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=chunk,
        vector_score=0.8,
        bm25_score=0.6,
        hybrid_score=0.7,
    )


def make_guide(chunk: Chunk, episode: EpisodeRef) -> EpisodeStudyGuide:
    citation = make_citation(chunk)
    return EpisodeStudyGuide(
        schema_version=1,
        episode_guid=episode.guid,
        feed_url=episode.feed_url,
        episode_title=episode.title,
        transcript_sha256=chunk.transcript_sha256,
        summary=CoreSummary(
            episode_guid=episode.guid,
            major_points=[cited_text("Retrieval grounds answers", citation)],
            concepts=[
                Concept(
                    name="Retrieval",
                    explanation=cited_text("Retrieval filters evidence", citation),
                )
            ],
        ),
        host_framing=HostUniqueFraming(
            episode_guid=episode.guid,
            entries=[
                HostFraming(
                    host="Alice",
                    kind="analogy",
                    framing=cited_text("Alice uses a filter analogy", citation),
                )
            ],
        ),
        active_recall=ActiveRecall(
            episode_guid=episode.guid,
            flashcards=[
                Flashcard(
                    card_type="qa",
                    front="What does retrieval do?",
                    back=inline_text("It grounds answers", citation),
                    citations=[citation],
                )
            ],
            quiz_items=[
                QuizItem(
                    kind="multiple_choice",
                    question="What supports answers?",
                    options=["Evidence", "Guessing"],
                    correct_option=0,
                    answer_key=inline_text("Evidence", citation),
                    citations=[citation],
                )
            ],
        ),
        abstentions=[],
    )


def make_final_guide(chunk: Chunk, episode: EpisodeRef) -> EpisodeStudyGuide:
    guide = make_guide(chunk, episode)
    multiple_choice = guide.active_recall.quiz_items[0]
    short_answer = multiple_choice.model_copy(
        update={
            "kind": "short_answer",
            "options": None,
            "correct_option": None,
        }
    )
    guide.active_recall.quiz_items = [
        multiple_choice.model_copy(update={"question": f"Multiple choice {index}"})
        for index in range(3)
    ] + [
        short_answer.model_copy(update={"question": f"Short answer {index}"}) for index in range(3)
    ]
    return guide
