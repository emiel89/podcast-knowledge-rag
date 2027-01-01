from pathlib import Path

from podcast_rag.errors import NetworkError
from podcast_rag.ingestion.http import HttpClient
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.ingestion.pipeline import run_ingestion

FIXTURES = Path(__file__).parent / "fixtures"


class FixtureTransport:
    def __init__(self, responses: dict[str, bytes]) -> None:
        self.responses = responses

    def get(self, url: str, *, timeout: float, max_bytes: int) -> bytes:
        try:
            return self.responses[url]
        except KeyError:
            raise NetworkError(f"No fixture for {url}", retryable=False) from None


def make_client(responses: dict[str, bytes]) -> HttpClient:
    return HttpClient(
        transport=FixtureTransport(responses),
        max_attempts=1,
        sleep=lambda _: None,
    )


def primary_responses() -> dict[str, bytes]:
    return {
        "https://example.com/feed.xml": (FIXTURES / "feed.xml").read_bytes(),
        "https://example.com/transcripts/episode-1.srt": (FIXTURES / "episode-1.srt").read_bytes(),
        "https://example.com/transcripts/episode-2.txt": (FIXTURES / "episode-4.txt").read_bytes(),
    }


def test_ingestion_pipeline_continues_after_feed_failure_and_is_idempotent(
    tmp_path: Path,
) -> None:
    responses = primary_responses()
    database_path = tmp_path / "ledger.sqlite3"
    with Ledger(database_path) as ledger:
        first = run_ingestion(
            FIXTURES / "feeds.opml",
            ledger=ledger,
            client=make_client(responses),
        )

        assert first.feeds == 2
        assert first.discovered == 3
        assert first.ingested == 2
        assert first.unchanged == 0
        assert first.skipped == 1
        assert first.failed == 1
        assert len(first.errors) == 1

        second = run_ingestion(
            FIXTURES / "feeds.opml",
            ledger=ledger,
            client=make_client(responses),
        )
        assert second.ingested == 0
        assert second.unchanged == 2
        assert second.skipped == 1
        assert ledger.connection.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 3
        assert ledger.connection.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0] == 2


def test_ingestion_pipeline_records_episode_failure_and_continues(tmp_path: Path) -> None:
    feed = b"""<rss><channel><title>Feed</title>
      <item><guid>bad</guid><title>Bad</title>
        <podcast:transcript xmlns:podcast="https://podcastindex.org/namespace/1.0"
          url="https://example.com/missing.srt" type="text/srt" />
      </item>
      <item><guid>good</guid><title>Good</title>
        <podcast:transcript xmlns:podcast="https://podcastindex.org/namespace/1.0"
          url="https://example.com/good.srt" type="text/srt" />
      </item>
    </channel></rss>"""
    opml_path = tmp_path / "feeds.opml"
    opml_path.write_bytes(
        b'<opml><body><outline xmlUrl="https://example.com/feed.xml" /></body></opml>'
    )
    responses = {
        "https://example.com/feed.xml": feed,
        "https://example.com/good.srt": (FIXTURES / "episode-1.srt").read_bytes(),
    }

    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        summary = run_ingestion(
            opml_path,
            ledger=ledger,
            client=make_client(responses),
        )

        assert summary.ingested == 1
        assert summary.failed == 1
        bad = ledger.get_entry("https://example.com/feed.xml", "bad")
        good = ledger.get_entry("https://example.com/feed.xml", "good")
        assert bad is not None and bad.status == "failed"
        assert good is not None and good.status == "transcript_found"
