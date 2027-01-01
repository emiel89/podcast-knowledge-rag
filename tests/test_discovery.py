import hashlib
import json
from pathlib import Path
from typing import NoReturn

import pytest

from podcast_rag.contracts import DiscoveryReport
from podcast_rag.errors import InputFormatError
from podcast_rag.generation import client as generation_client
from podcast_rag.ingestion import http as http_module
from podcast_rag.ingestion.discovery import main, run_offline_discovery

FEED_URL = "https://example.com/feed.xml"
TRANSCRIPT_URL = "https://example.com/transcript.txt"
EPISODE_URL = "https://example.com/episodes/1"


def write_opml(path: Path, *feed_urls: str) -> None:
    outlines = "".join(
        f'<outline type="rss" text="Feed {index}" xmlUrl="{feed_url}" />'
        for index, feed_url in enumerate(feed_urls, start=1)
    )
    path.write_text(f"<opml><body>{outlines}</body></opml>", encoding="utf-8")


def rss_with_transcript(*, show_notes: bool = False, guid: bool = True) -> bytes:
    guid_xml = "<guid>episode-1</guid>" if guid else ""
    if show_notes:
        transcript_xml = (
            "<description><![CDATA[<p>Notes</p>"
            f'<a href="{TRANSCRIPT_URL}">Read the transcript</a>]]></description>'
        )
    else:
        transcript_xml = (
            '<podcast:transcript xmlns:podcast="https://podcastindex.org/namespace/1.0" '
            f'url="{TRANSCRIPT_URL}" type="text/plain" />'
        )
    namespace = 'xmlns:podcast="https://podcastindex.org/namespace/1.0"'
    hosts = (
        f'<podcast:person {namespace} role="Host">Alice</podcast:person>'
        f'<podcast:person {namespace} role="Host">Bob</podcast:person>'
    )
    return (
        '<rss version="2.0"><channel><title>Example Feed</title>'
        f"{hosts}<item>{guid_xml}<title>Episode One</title>"
        f"<link>{EPISODE_URL}</link>{transcript_xml}</item></channel></rss>"
    ).encode()


def timed_txt() -> bytes:
    return b"[Alice] (0:00 - 0:05)\nHello from Alice.\n\n[Bob] (0:05 - 0:10)\nHello from Bob.\n"


def html_row(index: int, timestamp: str, speaker: str, text: str) -> str:
    return (
        f'<div id="transcription-{index}" data-speaker="{speaker}">'
        f'<span class="timestamp-x">{timestamp}</span>'
        f'<span data-chunk-index="{index}">{text}</span></div>'
    )


def html_evidence(*, guid: bool = False) -> bytes:
    guid_meta = '<meta name="podcast:episode:guid" content="episode-1">' if guid else ""
    rows = html_row(0, "0:00", "Alice", "Hello.") + html_row(1, "0:05", "Bob", "World.")
    return (
        f"<html><head><title>Episode One</title>"
        f'<link rel="canonical" href="{EPISODE_URL}">{guid_meta}'
        f'<meta name="duration" content="00:10"></head><body>{rows}</body></html>'
    ).encode()


def forbid_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("offline discovery constructed a network or generation client")

    monkeypatch.setattr(http_module, "HttpClient", forbidden)
    monkeypatch.setattr(generation_client, "MistralApiClient", forbidden)


def test_every_opml_feed_gets_a_report_without_constructing_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    forbid_clients(monkeypatch)
    opml = tmp_path / "feeds.opml"
    write_opml(opml, FEED_URL, "https://example.com/second.xml")

    result = run_offline_discovery(opml)

    assert result.mode == "offline"
    assert result.feeds == 2
    assert len(result.reports) == 2
    assert [str(report.feed_url) for report in result.reports] == [
        FEED_URL,
        "https://example.com/second.xml",
    ]
    assert all(report.status == "unreachable" for report in result.reports)
    assert all(report.identity_status == "incomplete" for report in result.reports)
    assert all(report.generation_eligible is False for report in result.reports)
    assert all(report.errors for report in result.reports)


def test_rss_transcript_and_local_txt_keep_provenance_and_strict_gates(tmp_path: Path) -> None:
    opml = tmp_path / "feeds.opml"
    feed = tmp_path / "feed.xml"
    transcript = tmp_path / "transcript.txt"
    write_opml(opml, FEED_URL)
    feed.write_bytes(rss_with_transcript())
    transcript.write_bytes(timed_txt())

    result = run_offline_discovery(
        opml,
        {FEED_URL: feed, TRANSCRIPT_URL: transcript},
    )

    assert len(result.reports) == 1
    report = result.reports[0]
    assert report.status == "found"
    assert report.episode_guid == "episode-1"
    assert report.identity_status == "complete"
    assert report.metadata_status == "complete"
    assert report.source_kind == "rss"
    assert report.transcript_ref is not None
    assert report.transcript_ref.source == "podcast_ns"
    assert str(report.source_url) == TRANSCRIPT_URL
    assert report.content_sha256 == hashlib.sha256(timed_txt()).hexdigest()
    assert report.timing_status == "exact"
    assert report.speaker_status == "labelled"
    assert report.completeness_status == "unverified"
    assert report.indexing_eligible is True
    assert report.generation_eligible is False


def test_show_note_transcript_provenance_is_not_relabelled_as_rss(tmp_path: Path) -> None:
    opml = tmp_path / "feeds.opml"
    feed = tmp_path / "feed.xml"
    write_opml(opml, FEED_URL)
    feed.write_bytes(rss_with_transcript(show_notes=True))

    result = run_offline_discovery(opml, {FEED_URL: feed})

    report = result.reports[0]
    assert report.status == "incomplete"
    assert report.source_kind == "show_notes"
    assert report.transcript_ref is not None
    assert report.transcript_ref.source == "show_notes"
    assert report.content_sha256 is None
    assert report.generation_eligible is False


def test_html_is_report_only_and_does_not_turn_canonical_url_into_guid(tmp_path: Path) -> None:
    opml = tmp_path / "feeds.opml"
    html = tmp_path / "episode.html"
    write_opml(opml, FEED_URL)
    html.write_bytes(html_evidence())

    result = run_offline_discovery(opml, {FEED_URL: html})

    report = result.reports[0]
    assert report.status == "incomplete"
    assert report.source_kind == "html"
    assert report.transcript_ref is None
    assert report.episode_guid is None
    assert str(report.source_url) == EPISODE_URL
    assert report.identity_status == "incomplete"
    assert report.metadata_status == "incomplete"
    assert report.completeness_status == "unverified"
    assert report.timing_status == "derived"
    assert report.speaker_status == "labelled"
    assert report.indexing_eligible is False
    assert report.generation_eligible is False
    assert report.content_sha256 == hashlib.sha256(html_evidence()).hexdigest()


def test_html_matched_to_rss_still_needs_explicit_html_identity(tmp_path: Path) -> None:
    opml = tmp_path / "feeds.opml"
    feed = tmp_path / "feed.xml"
    html = tmp_path / "episode.html"
    write_opml(opml, FEED_URL)
    feed.write_bytes(rss_with_transcript())
    html.write_bytes(html_evidence())

    result = run_offline_discovery(opml, {FEED_URL: feed, EPISODE_URL: html})

    report = result.reports[0]
    assert report.episode_guid == "episode-1"
    assert report.source_kind == "html"
    assert report.identity_status == "incomplete"
    assert report.generation_eligible is False


def test_explicit_matching_html_guid_completes_identity_but_not_generation(tmp_path: Path) -> None:
    opml = tmp_path / "feeds.opml"
    feed = tmp_path / "feed.xml"
    html = tmp_path / "episode.html"
    write_opml(opml, FEED_URL)
    feed.write_bytes(rss_with_transcript())
    html.write_bytes(html_evidence(guid=True))

    result = run_offline_discovery(opml, {FEED_URL: feed, EPISODE_URL: html})

    report = result.reports[0]
    assert report.episode_guid == "episode-1"
    assert report.identity_status == "complete"
    assert report.metadata_status == "complete"
    assert report.source_kind == "html"
    assert report.indexing_eligible is False
    assert report.generation_eligible is False


def test_missing_local_transcript_is_incomplete_and_malformed_feed_is_blocked(
    tmp_path: Path,
) -> None:
    opml = tmp_path / "feeds.opml"
    feed = tmp_path / "feed.xml"
    bad_feed = tmp_path / "bad.xml"
    write_opml(opml, FEED_URL, "https://example.com/bad.xml")
    feed.write_bytes(rss_with_transcript())
    bad_feed.write_bytes(b"<rss><channel>")

    result = run_offline_discovery(
        opml,
        {FEED_URL: feed, "https://example.com/bad.xml": bad_feed},
    )

    assert [report.status for report in result.reports] == ["incomplete", "blocked"]
    assert result.reports[0].transcript_ref is not None
    assert result.reports[0].content_sha256 is None
    assert result.reports[1].errors


def test_truncated_html_is_blocked_instead_of_silently_accepted(tmp_path: Path) -> None:
    opml = tmp_path / "feeds.opml"
    html = tmp_path / "episode.html"
    write_opml(opml, FEED_URL)
    html.write_bytes(html_evidence() + b"[Content truncated]")

    result = run_offline_discovery(opml, {FEED_URL: html})

    assert result.reports[0].status == "blocked"
    assert result.reports[0].generation_eligible is False
    assert "truncat" in " ".join(result.reports[0].errors).casefold()


def test_link_only_rss_item_does_not_gain_a_verified_guid(tmp_path: Path) -> None:
    opml = tmp_path / "feeds.opml"
    feed = tmp_path / "feed.xml"
    write_opml(opml, FEED_URL)
    feed.write_bytes(rss_with_transcript(guid=False))

    result = run_offline_discovery(opml, {FEED_URL: feed})

    report = result.reports[0]
    assert report.episode_guid == EPISODE_URL
    assert report.identity_status == "incomplete"
    assert report.generation_eligible is False


def test_cli_outputs_strict_json_and_nonzero_for_incomplete_feeds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    opml = tmp_path / "feeds.opml"
    output = tmp_path / "report.json"
    write_opml(opml, FEED_URL)

    exit_code = main(["--opml", str(opml), "--output", str(output)])

    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == 1
    assert payload["mode"] == "offline"
    assert payload["feeds"] == 1
    assert payload["reports"][0]["status"] == "unreachable"
    assert json.loads(output.read_text(encoding="utf-8")) == payload


def test_cli_rejects_bad_evidence_mapping(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    opml = tmp_path / "feeds.opml"
    write_opml(opml, FEED_URL)

    exit_code = main(["--opml", str(opml), "--evidence", "not-a-mapping"])

    assert exit_code == 2
    assert "discovery failed" in capsys.readouterr().err


def test_wrong_episode_evidence_type_is_blocked(tmp_path: Path) -> None:
    opml = tmp_path / "feeds.opml"
    feed = tmp_path / "feed.xml"
    wrong = tmp_path / "episode.txt"
    write_opml(opml, FEED_URL)
    feed.write_bytes(rss_with_transcript())
    wrong.write_text("not an HTML transcript", encoding="utf-8")

    result = run_offline_discovery(opml, {FEED_URL: feed, EPISODE_URL: wrong})

    report = result.reports[0]
    assert report.status == "blocked"
    assert report.source_kind == "html"
    assert report.generation_eligible is False
    assert "content type" in " ".join(report.errors)


def test_cli_returns_zero_when_all_discovered_evidence_is_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    opml = tmp_path / "feeds.opml"
    feed = tmp_path / "feed.xml"
    transcript = tmp_path / "transcript.txt"
    write_opml(opml, FEED_URL)
    feed.write_bytes(rss_with_transcript())
    transcript.write_bytes(timed_txt())

    exit_code = main(
        [
            "--opml",
            str(opml),
            "--evidence",
            f"{FEED_URL}={feed}",
            "--evidence",
            f"{TRANSCRIPT_URL}={transcript}",
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["reports"][0]["status"] == "found"
    assert payload["reports"][0]["generation_eligible"] is False


def test_too_many_evidence_mappings_fail_before_reading(tmp_path: Path) -> None:
    opml = tmp_path / "feeds.opml"
    write_opml(opml, FEED_URL)
    evidence = {
        f"https://example.com/evidence-{index}": tmp_path / "not-read" for index in range(129)
    }

    with pytest.raises(InputFormatError, match="128"):
        run_offline_discovery(opml, evidence)


def test_uploaded_text_cannot_be_marked_indexing_eligible() -> None:
    with pytest.raises(ValueError, match="RSS-backed"):
        DiscoveryReport(
            feed_url=FEED_URL,
            episode_guid="episode-1",
            source_kind="uploaded_text",
            status="found",
            identity_status="complete",
            metadata_status="complete",
            completeness_status="verified",
            timing_status="exact",
            speaker_status="labelled",
            content_sha256="0" * 64,
            indexing_eligible=True,
        )
