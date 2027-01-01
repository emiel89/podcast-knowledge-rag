from pathlib import Path

from podcast_rag.ingestion.rss import parse_rss, podcast_host_names

FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_rss_extracts_episode_metadata_and_transcript_sources() -> None:
    episodes = parse_rss(
        (FIXTURES / "feed.xml").read_bytes(),
        feed_url="https://example.com/feed.xml",
    )

    assert [episode.guid for episode in episodes] == ["episode-1", "episode-2", "episode-3"]
    first = episodes[0]
    assert first.title == "Episode One"
    assert str(first.link) == "https://example.com/episodes/1"
    assert first.guid_source == "guid"
    assert first.published_at is not None
    assert first.published_at.tzinfo is not None
    assert first.transcript is not None
    assert first.transcript.format == "srt"
    assert first.transcript.source == "podcast_ns"
    assert str(first.transcript.url) == "https://example.com/transcripts/episode-1.srt"

    second = episodes[1]
    assert second.transcript is not None
    assert second.transcript.format == "txt"
    assert second.transcript.source == "show_notes"
    assert str(second.transcript.url) == "https://example.com/transcripts/episode-2.txt"
    assert episodes[2].transcript is None


def test_podcast_host_names_uses_only_explicit_host_roles() -> None:
    hosts = podcast_host_names((FIXTURES / "feed.xml").read_bytes())

    assert hosts == ["Alice", "Bob"]
