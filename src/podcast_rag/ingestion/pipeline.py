from dataclasses import dataclass, field
from pathlib import Path

from podcast_rag.errors import InputFormatError, PodcastRagError
from podcast_rag.ingestion.http import HttpClient
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.ingestion.opml import parse_opml
from podcast_rag.ingestion.rss import parse_rss, podcast_host_names
from podcast_rag.ingestion.transcripts import parse_transcript


@dataclass(slots=True)
class IngestionSummary:
    feeds: int = 0
    discovered: int = 0
    ingested: int = 0
    unchanged: int = 0
    skipped: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)


def run_ingestion(
    opml_path: Path,
    *,
    ledger: Ledger,
    client: HttpClient,
) -> IngestionSummary:
    with opml_path.open("rb") as handle:
        opml_data = handle.read(5_000_001)
    feeds = parse_opml(opml_data)
    summary = IngestionSummary(feeds=len(feeds))

    for feed in feeds:
        feed_url = str(feed.feed_url)
        try:
            feed_data = client.get(feed_url)
            episodes = parse_rss(feed_data, feed_url=feed_url)
            host_names = podcast_host_names(feed_data)
        except (PodcastRagError, ValueError) as exc:
            summary.failed += 1
            summary.errors.append(f"{feed_url}: {exc}")
            continue

        for episode in episodes:
            summary.discovered += 1
            ledger.upsert_episode(episode)
            transcript = episode.transcript
            if transcript is None:
                ledger.record_skipped(episode, "No supported transcript found")
                summary.skipped += 1
                continue
            try:
                document = parse_transcript(
                    client.get(str(transcript.url)),
                    episode_guid=episode.guid,
                    ref=transcript,
                    episode_metadata=episode,
                    strict_txt=True,
                    speaker_names=host_names,
                )
                if document.txt_report is not None and not document.txt_report.content_preserved:
                    raise InputFormatError("TXT content preservation check failed")
                changed = ledger.save_transcript(episode, document)
            except (PodcastRagError, ValueError) as exc:
                ledger.record_failure(episode, str(exc))
                summary.failed += 1
                summary.errors.append(f"{episode.guid}: {exc}")
                continue
            if changed:
                summary.ingested += 1
            else:
                summary.unchanged += 1
    return summary
