import hashlib
import json
from pathlib import Path

import pytest

from podcast_rag.contracts import EpisodeRef, TranscriptDocument, TranscriptRef, TranscriptSegment
from podcast_rag.generation import main as generation_main
from podcast_rag.indexing import main as indexing_main
from podcast_rag.indexing.chunking import chunk_transcript
from podcast_rag.ingestion import main as ingestion_main
from podcast_rag.verification import main as verification_main
from tests.grounding_helpers import make_final_guide
from tests.test_http_security import QuietHandler, serve

SRT_CONTENT = b"""1
00:00:00,000 --> 00:00:05,000
Alice: Retrieval is a filter that grounds every answer in evidence.

2
00:00:05,000 --> 00:00:10,000
Bob: A contrasting view is also stated.
"""


def test_complete_local_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base_url_holder: dict[str, str] = {}

    class Handler(QuietHandler):
        def do_GET(self) -> None:
            base_url = base_url_holder["base_url"]
            if self.path == "/feed.xml":
                content = f"""<rss xmlns:podcast="https://podcastindex.org/namespace/1.0"><channel>
                  <title>Episode Feed</title><item><guid>episode-1</guid>
                  <title>Episode One</title><link>{base_url}/episode</link>
                  <podcast:transcript url="{base_url}/transcript.srt" type="text/srt" />
                  </item></channel></rss>""".encode()
            elif self.path == "/transcript.srt":
                content = SRT_CONTENT
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    with serve(Handler) as base_url:
        base_url_holder["base_url"] = base_url
        feed_url = f"{base_url}/feed.xml"
        opml_path = tmp_path / "feeds.opml"
        opml_path.write_text(f'<opml><body><outline xmlUrl="{feed_url}" /></body></opml>')
        database_path = tmp_path / "ledger.sqlite3"

        assert ingestion_main(["--opml", str(opml_path), "--db", str(database_path)]) == 0
        ingestion_payload = json.loads(capsys.readouterr().out)
        assert ingestion_payload["ingested"] == 1

        assert indexing_main(["--db", str(database_path), "--embedding-dims", "16"]) == 0
        indexing_payload = json.loads(capsys.readouterr().out)
        assert indexing_payload["indexed"] == 1

        episode = EpisodeRef(
            guid="episode-1",
            feed_url=feed_url,
            title="Episode One",
            transcript=TranscriptRef(
                url=f"{base_url}/transcript.srt",
                format="srt",
                source="podcast_ns",
            ),
        )
        document = TranscriptDocument(
            episode_guid=episode.guid,
            source_url=episode.transcript.url,
            sha256=hashlib.sha256(SRT_CONTENT).hexdigest(),
            segments=[
                TranscriptSegment(
                    start_ms=0,
                    end_ms=5_000,
                    speaker="Alice",
                    text="Retrieval is a filter that grounds every answer in evidence.",
                ),
                TranscriptSegment(
                    start_ms=5_000,
                    end_ms=10_000,
                    speaker="Bob",
                    text="A contrasting view is also stated.",
                ),
            ],
        )
        chunk = chunk_transcript(episode, document)[0]
        guide = make_final_guide(chunk, episode)

        class StaticClient:
            def generate(self, system_prompt: str, user_prompt: str) -> str:
                return guide.model_dump_json()

        monkeypatch.setattr(
            "podcast_rag.generation.MistralApiClient",
            lambda settings: StaticClient(),
        )
        output_dir = tmp_path / "out"
        assert (
            generation_main(
                [
                    "--db",
                    str(database_path),
                    "--feed-url",
                    feed_url,
                    "--episode-guid",
                    episode.guid,
                    "--output-dir",
                    str(output_dir),
                    "--embedding-dims",
                    "16",
                ]
            )
            == 0
        )
        generation_payload = json.loads(capsys.readouterr().out)
        guide_path = Path(generation_payload["paths"]["json"])

        assert verification_main(["--db", str(database_path), "--guide", str(guide_path)]) == 0
        verification_payload = json.loads(capsys.readouterr().out)
        assert verification_payload["valid"] is True

        assert ingestion_main(["--opml", str(opml_path), "--db", str(database_path)]) == 0
        repeat_ingestion = json.loads(capsys.readouterr().out)
        assert repeat_ingestion["unchanged"] == 1
        assert indexing_main(["--db", str(database_path), "--embedding-dims", "16"]) == 0
        repeat_indexing = json.loads(capsys.readouterr().out)
        assert repeat_indexing["indexed"] == 0
