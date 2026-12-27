from dataclasses import dataclass, field
from pathlib import Path

from podcast_rag.errors import PodcastRagError
from podcast_rag.ingestion.http import HttpClient
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.ingestion.opml import parse_opml
from podcast_rag.ingestion.rss import parse_rss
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
            episodes = parse_rss(client.get(feed_url), feed_url=feed_url)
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
                )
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
