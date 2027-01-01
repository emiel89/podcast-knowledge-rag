import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import HttpUrl, ValidationError

from podcast_rag.contracts import (
    DiscoveryReport,
    DiscoveryReportBatch,
    DiscoverySourceKind,
    EpisodeRef,
    FeedRef,
    TranscriptRef,
    TxtSpeakerStatus,
    TxtTimingStatus,
)
from podcast_rag.errors import InputFormatError, PodcastRagError
from podcast_rag.ingestion.html_transcripts import parse_html_transcript
from podcast_rag.ingestion.opml import parse_opml
from podcast_rag.ingestion.rss import parse_rss, podcast_host_names
from podcast_rag.ingestion.transcripts import parse_transcript
from podcast_rag.ingestion.txt_layouts import parse_txt_result, txt_indexing_eligible

EvidenceKind = Literal["rss", "html", "text"]
MAX_EVIDENCE_FILES = 128
MAX_TOTAL_EVIDENCE_BYTES = 50_000_000


@dataclass(frozen=True, slots=True)
class _LocalEvidence:
    url: str
    path: Path
    data: bytes
    kind: EvidenceKind
    error: str | None = None


def _normalize_url(raw_value: str) -> str:
    value = raw_value.strip()
    try:
        parsed = urlsplit(value)
        if parsed.scheme.casefold() not in {"http", "https"} or not parsed.netloc:
            raise ValueError("URL must use HTTP or HTTPS")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("URL must not contain credentials")
        return str(HttpUrl(value))
    except (ValueError, ValidationError) as exc:
        raise InputFormatError("Invalid or unsafe evidence URL") from exc


def _read_limited(path: Path, max_bytes: int) -> bytes:
    with path.open("rb") as handle:
        content = handle.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise InputFormatError(f"Local evidence exceeds the {max_bytes}-byte limit")
    return content


def _evidence_kind(path: Path, content: bytes) -> EvidenceKind:
    prefix = content.lstrip()[:1000].lower()
    if prefix.startswith((b"<?xml", b"<rss", b"<opml")) or b"<rss" in prefix:
        return "rss"
    if prefix.startswith((b"<!doctype html", b"<html")) or b"transcription-" in prefix:
        return "html"
    suffix = path.suffix.casefold()
    if suffix in {".xml", ".rss", ".opml"}:
        return "rss"
    if suffix in {".html", ".htm"}:
        return "html"
    return "text"


def _load_evidence(
    evidence: Mapping[str, Path] | None,
    *,
    max_bytes: int,
) -> dict[str, _LocalEvidence]:
    loaded: dict[str, _LocalEvidence] = {}
    mappings = evidence or {}
    if len(mappings) > MAX_EVIDENCE_FILES:
        raise InputFormatError(f"At most {MAX_EVIDENCE_FILES} local evidence files are allowed")
    total_bytes = 0
    for raw_url, path in mappings.items():
        url = _normalize_url(raw_url)
        if url in loaded:
            raise InputFormatError("Duplicate local evidence URL mappings are not allowed")
        try:
            data = _read_limited(path, max_bytes)
        except (OSError, InputFormatError) as exc:
            loaded[url] = _LocalEvidence(
                url=url,
                path=path,
                data=b"",
                kind=_evidence_kind(path, b""),
                error=str(exc),
            )
            continue
        total_bytes += len(data)
        if total_bytes > MAX_TOTAL_EVIDENCE_BYTES:
            raise InputFormatError(
                f"Local evidence exceeds the {MAX_TOTAL_EVIDENCE_BYTES}-byte total limit"
            )
        loaded[url] = _LocalEvidence(
            url=url,
            path=path,
            data=data,
            kind=_evidence_kind(path, data),
        )
    return loaded


def _base_report(
    feed: FeedRef,
    *,
    status: Literal["found", "blocked", "unreachable", "incomplete"],
    errors: list[str],
    episode: EpisodeRef | None = None,
    source_url: str | None = None,
    source_kind: DiscoverySourceKind | None = None,
    transcript_ref: TranscriptRef | None = None,
    identity_status: Literal["complete", "incomplete"] = "incomplete",
    metadata_status: Literal["complete", "incomplete"] = "incomplete",
    timing_status: TxtTimingStatus = "unavailable",
    speaker_status: TxtSpeakerStatus = "unlabelled",
    content_sha256: str | None = None,
    indexing_eligible: bool = False,
    generation_eligible: bool = False,
) -> DiscoveryReport:
    return DiscoveryReport(
        feed_url=feed.feed_url,
        episode_guid=episode.guid if episode is not None else None,
        title=episode.title if episode is not None else feed.title,
        source_url=HttpUrl(source_url) if source_url is not None else None,
        source_kind=source_kind,
        transcript_ref=transcript_ref,
        status=status,
        identity_status=identity_status,
        metadata_status=metadata_status,
        completeness_status="unverified",
        timing_status=timing_status,
        speaker_status=speaker_status,
        content_sha256=content_sha256,
        indexing_eligible=indexing_eligible,
        generation_eligible=generation_eligible,
        errors=errors,
    )


def _identity_status(episode: EpisodeRef, feed_url: str) -> Literal["complete", "incomplete"]:
    if episode.guid_source == "guid" and episode.guid.strip() and str(episode.feed_url) == feed_url:
        return "complete"
    return "incomplete"


def _metadata_status(
    identity_status: Literal["complete", "incomplete"],
    *,
    title: str | None,
    source_url: str | None,
) -> Literal["complete", "incomplete"]:
    if identity_status == "complete" and title and source_url:
        return "complete"
    return "incomplete"


def _error_text(exc: Exception) -> str:
    text = str(exc).strip()
    return text if text else exc.__class__.__name__


def _blocked_report(
    feed: FeedRef,
    evidence: _LocalEvidence,
    exc: Exception,
    *,
    episode: EpisodeRef | None = None,
    source_kind: DiscoverySourceKind,
    transcript_ref: TranscriptRef | None = None,
) -> DiscoveryReport:
    identity = (
        _identity_status(episode, str(feed.feed_url)) if episode is not None else "incomplete"
    )
    return _base_report(
        feed,
        status="blocked",
        errors=[_error_text(exc)],
        episode=episode,
        source_url=evidence.url,
        source_kind=source_kind,
        transcript_ref=transcript_ref,
        identity_status=identity,
        metadata_status="incomplete",
        content_sha256=hashlib.sha256(evidence.data).hexdigest() if evidence.data else None,
    )


def _check_truncation(evidence: _LocalEvidence) -> None:
    if b"[content truncated]" in evidence.data.lower():
        raise InputFormatError("Local evidence contains a truncation marker")


def _process_txt_reference(
    feed: FeedRef,
    episode: EpisodeRef,
    evidence: _LocalEvidence,
    *,
    host_names: list[str],
) -> DiscoveryReport:
    ref = episode.transcript
    if ref is None:
        raise ValueError("TXT reference processing requires a transcript ref")
    identity = _identity_status(episode, str(feed.feed_url))
    source_kind: DiscoverySourceKind = "rss" if ref.source == "podcast_ns" else "show_notes"
    try:
        if evidence.error:
            raise InputFormatError(evidence.error)
        if evidence.kind != "text":
            raise InputFormatError("Transcript evidence does not match the RSS transcript format")
        _check_truncation(evidence)
        result = parse_txt_result(
            evidence.data,
            episode_metadata=episode,
            source_url=str(ref.url),
            speaker_names=host_names,
        )
    except (PodcastRagError, ValueError) as exc:
        return _blocked_report(
            feed,
            evidence,
            exc,
            episode=episode,
            source_kind=source_kind,
            transcript_ref=ref,
        )
    report = result.report
    fatal_errors = list(report.errors)
    metadata = _metadata_status(
        identity,
        title=episode.title,
        source_url=str(ref.url),
    )
    if report.metadata_status != "complete":
        metadata = "incomplete"
    status: Literal["found", "blocked", "incomplete"] = (
        "blocked"
        if fatal_errors
        else "found"
        if identity == "complete" and metadata == "complete"
        else "incomplete"
    )
    errors = fatal_errors.copy()
    if identity != "complete":
        errors.append("RSS episode identity is not an explicit GUID")
    if metadata != "complete":
        errors.append("Transcript episode metadata is incomplete")
    indexing = (
        status == "found"
        and not errors
        and txt_indexing_eligible(report)
        and identity == "complete"
        and metadata == "complete"
    )
    generation = (
        indexing
        and report.generation_eligible
        and report.completeness_status == "verified"
        and report.timing_status == "exact"
        and report.speaker_status == "labelled"
    )
    return _base_report(
        feed,
        status=status,
        errors=errors,
        episode=episode,
        source_url=str(ref.url),
        source_kind=source_kind,
        transcript_ref=ref,
        identity_status=identity,
        metadata_status=metadata,
        timing_status=report.timing_status,
        speaker_status=report.speaker_status,
        content_sha256=report.sha256,
        indexing_eligible=indexing,
        generation_eligible=generation,
    )


def _process_timed_reference(
    feed: FeedRef,
    episode: EpisodeRef,
    evidence: _LocalEvidence,
) -> DiscoveryReport:
    ref = episode.transcript
    if ref is None:
        raise ValueError("Timed reference processing requires a transcript ref")
    identity = _identity_status(episode, str(feed.feed_url))
    source_kind: DiscoverySourceKind = "rss" if ref.source == "podcast_ns" else "show_notes"
    try:
        if evidence.error:
            raise InputFormatError(evidence.error)
        if evidence.kind != "text":
            raise InputFormatError("Transcript evidence does not match the RSS transcript format")
        _check_truncation(evidence)
        document = parse_transcript(
            evidence.data,
            episode_guid=episode.guid,
            ref=ref,
        )
    except (PodcastRagError, ValueError) as exc:
        return _blocked_report(
            feed,
            evidence,
            exc,
            episode=episode,
            source_kind=source_kind,
            transcript_ref=ref,
        )
    monotonic = True
    previous_start: int | None = None
    for segment in document.segments:
        if previous_start is not None and segment.start_ms < previous_start:
            monotonic = False
        previous_start = segment.start_ms
    speaker_status: TxtSpeakerStatus = (
        "labelled" if all(segment.speaker for segment in document.segments) else "unlabelled"
    )
    metadata = _metadata_status(identity, title=episode.title, source_url=str(ref.url))
    errors: list[str] = []
    if not monotonic:
        errors.append("Transcript timestamps are not monotonic")
    if identity != "complete":
        errors.append("RSS episode identity is not an explicit GUID")
    status: Literal["found", "blocked", "incomplete"] = (
        "blocked"
        if not monotonic
        else "found"
        if identity == "complete" and metadata == "complete"
        else "incomplete"
    )
    indexing = status == "found" and not errors and monotonic
    return _base_report(
        feed,
        status=status,
        errors=errors,
        episode=episode,
        source_url=str(ref.url),
        source_kind=source_kind,
        transcript_ref=ref,
        identity_status=identity,
        metadata_status=metadata,
        timing_status="exact",
        speaker_status=speaker_status,
        content_sha256=document.sha256,
        indexing_eligible=indexing,
        generation_eligible=False,
    )


def _process_reference(
    feed: FeedRef,
    episode: EpisodeRef,
    evidence: _LocalEvidence,
    *,
    host_names: list[str],
) -> DiscoveryReport:
    ref = episode.transcript
    if ref is None:
        raise ValueError("Reference processing requires a transcript ref")
    if ref.format == "txt":
        return _process_txt_reference(feed, episode, evidence, host_names=host_names)
    return _process_timed_reference(feed, episode, evidence)


def _missing_reference_report(feed: FeedRef, episode: EpisodeRef) -> DiscoveryReport:
    ref = episode.transcript
    identity = _identity_status(episode, str(feed.feed_url))
    source_kind: DiscoverySourceKind | None = None
    if ref is not None:
        source_kind = "rss" if ref.source == "podcast_ns" else "show_notes"
    metadata = _metadata_status(
        identity,
        title=episode.title,
        source_url=str(ref.url) if ref is not None else None,
    )
    errors = ["Local evidence for the discovered transcript was not supplied"]
    if identity != "complete":
        errors.append("RSS episode identity is not an explicit GUID")
    return _base_report(
        feed,
        status="incomplete",
        errors=errors,
        episode=episode,
        source_url=str(ref.url) if ref is not None else None,
        source_kind=source_kind,
        transcript_ref=ref,
        identity_status=identity,
        metadata_status=metadata,
    )


def _html_source_url(result_canonical: HttpUrl | None, evidence: _LocalEvidence) -> str:
    return str(result_canonical) if result_canonical is not None else evidence.url


def _process_html(
    feed: FeedRef,
    evidence: _LocalEvidence,
    *,
    episode: EpisodeRef | None = None,
) -> DiscoveryReport:
    try:
        if evidence.error:
            raise InputFormatError(evidence.error)
        if evidence.kind != "html":
            raise InputFormatError("HTML evidence has an unrecognized content type")
        result = parse_html_transcript(evidence.data, source_url=evidence.url)
    except (PodcastRagError, ValueError) as exc:
        return _blocked_report(
            feed,
            evidence,
            exc,
            episode=episode,
            source_kind="html",
        )
    source_url = _html_source_url(result.canonical_url, evidence)
    if episode is not None:
        if (
            episode.link is not None
            and result.canonical_url is not None
            and str(episode.link) != str(result.canonical_url)
        ):
            return _blocked_report(
                feed,
                evidence,
                InputFormatError("HTML canonical URL does not match the RSS episode link"),
                episode=episode,
                source_kind="html",
            )
        identity: Literal["complete", "incomplete"] = "incomplete"
        if result.episode_guid is not None and result.episode_guid != episode.guid:
            return _blocked_report(
                feed,
                evidence,
                InputFormatError("HTML episode GUID does not match the RSS episode GUID"),
                episode=episode,
                source_kind="html",
            )
        if (
            _identity_status(episode, str(feed.feed_url)) == "complete"
            and result.episode_guid == episode.guid
        ):
            identity = "complete"
        report_episode = episode
    else:
        identity = "incomplete"
        report_episode = None
    title = result.title or (episode.title if episode is not None else feed.title)
    metadata = _metadata_status(identity, title=title, source_url=source_url)
    errors: list[str] = []
    if identity != "complete":
        errors.append("HTML episode identity is not verified by matching explicit GUID metadata")
    if metadata != "complete":
        errors.append("HTML episode metadata is incomplete")
    if not result.report.monotonic:
        errors.append("HTML transcript timing is not fully monotonic")
    errors.extend(result.report.errors)
    status: Literal["found", "incomplete"] = (
        "found"
        if identity == "complete" and metadata == "complete" and not errors
        else "incomplete"
    )
    report = _base_report(
        feed,
        status=status,
        errors=errors,
        episode=report_episode,
        source_url=source_url,
        source_kind="html",
        identity_status=identity,
        metadata_status=metadata,
        timing_status=result.report.timing_status,
        speaker_status=result.report.speaker_status,
        content_sha256=result.report.sha256,
        indexing_eligible=False,
        generation_eligible=False,
    )
    if episode is None:
        return report.model_copy(update={"episode_guid": result.episode_guid, "title": title})
    return report.model_copy(update={"title": title})


def _process_uploaded_text(feed: FeedRef, evidence: _LocalEvidence) -> DiscoveryReport:
    try:
        if evidence.error:
            raise InputFormatError(evidence.error)
        if evidence.kind != "text":
            raise InputFormatError("Uploaded text evidence has an unrecognized content type")
        _check_truncation(evidence)
        result = parse_txt_result(evidence.data)
    except (PodcastRagError, ValueError) as exc:
        return _blocked_report(feed, evidence, exc, source_kind="uploaded_text")
    return _base_report(
        feed,
        status="incomplete",
        errors=["Uploaded text lacks validated RSS episode identity and metadata"],
        source_url=evidence.url,
        source_kind="uploaded_text",
        timing_status=result.report.timing_status,
        speaker_status=result.report.speaker_status,
        content_sha256=result.report.sha256,
    )


def _html_for_episode(
    episode: EpisodeRef,
    evidence: Mapping[str, _LocalEvidence],
    used_urls: set[str],
) -> _LocalEvidence | None:
    if episode.link is None:
        return None
    url = str(episode.link)
    candidate = evidence.get(url)
    if candidate is None:
        return None
    used_urls.add(url)
    return candidate


def _process_episode(
    feed: FeedRef,
    episode: EpisodeRef,
    *,
    host_names: list[str],
    evidence: Mapping[str, _LocalEvidence],
    used_urls: set[str],
) -> DiscoveryReport:
    ref = episode.transcript
    if ref is not None:
        ref_url = str(ref.url)
        local = evidence.get(ref_url)
        if local is not None:
            used_urls.add(ref_url)
            return _process_reference(feed, episode, local, host_names=host_names)
    html = _html_for_episode(episode, evidence, used_urls)
    if html is not None:
        return _process_html(feed, html, episode=episode)
    if ref is not None:
        return _missing_reference_report(feed, episode)
    identity = _identity_status(episode, str(feed.feed_url))
    errors = ["No supported transcript or embedded HTML transcript was discovered"]
    if identity != "complete":
        errors.append("RSS episode identity is not an explicit GUID")
    return _base_report(
        feed,
        status="incomplete",
        errors=errors,
        episode=episode,
        identity_status=identity,
    )


def _process_feed(
    feed: FeedRef,
    *,
    evidence: Mapping[str, _LocalEvidence],
    used_urls: set[str],
) -> list[DiscoveryReport]:
    feed_url = str(feed.feed_url)
    local = evidence.get(feed_url)
    if local is None:
        return [
            _base_report(
                feed,
                status="unreachable",
                errors=[
                    "No local feed evidence supplied; offline discovery made no network request"
                ],
            )
        ]
    used_urls.add(feed_url)
    if local.error:
        source_kind: DiscoverySourceKind
        if local.kind == "html":
            source_kind = "html"
        elif local.kind == "text":
            source_kind = "uploaded_text"
        else:
            source_kind = "rss"
        return [
            _blocked_report(feed, local, InputFormatError(local.error), source_kind=source_kind)
        ]
    if local.kind == "html":
        return [_process_html(feed, local)]
    if local.kind == "text":
        return [_process_uploaded_text(feed, local)]
    try:
        episodes = parse_rss(local.data, feed_url=feed_url)
        host_names = podcast_host_names(local.data)
    except (PodcastRagError, ValueError) as exc:
        return [_blocked_report(feed, local, exc, source_kind="rss")]
    if not episodes:
        return [
            _base_report(
                feed,
                status="incomplete",
                errors=["RSS feed contains no episode items"],
                source_url=feed_url,
                source_kind="rss",
            )
        ]
    return [
        _process_episode(
            feed,
            episode,
            host_names=host_names,
            evidence=evidence,
            used_urls=used_urls,
        )
        for episode in episodes
    ]


def run_offline_discovery(
    opml_path: Path,
    evidence: Mapping[str, Path] | None = None,
    *,
    max_bytes: int = 5_000_000,
) -> DiscoveryReportBatch:
    if isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    opml_data = _read_limited(opml_path, max_bytes)
    feeds = parse_opml(opml_data)
    loaded = _load_evidence(evidence, max_bytes=max_bytes)
    used_urls: set[str] = set()
    reports: list[DiscoveryReport] = []
    for feed in feeds:
        reports.extend(_process_feed(feed, evidence=loaded, used_urls=used_urls))
    unmatched = sorted(set(loaded) - used_urls)
    errors = [
        f"Local evidence was not associated with an OPML feed or episode: {url}"
        for url in unmatched
    ]
    return DiscoveryReportBatch(feeds=len(feeds), reports=reports, errors=errors)


def _cli_evidence(values: Sequence[str]) -> dict[str, Path]:
    evidence: dict[str, Path] = {}
    for value in values:
        raw_url, separator, raw_path = value.rpartition("=")
        if not separator or not raw_url.strip() or not raw_path.strip():
            raise InputFormatError("Evidence mappings must use URL=FILE")
        url = _normalize_url(raw_url)
        if url in evidence:
            raise InputFormatError("Duplicate local evidence URL mappings are not allowed")
        evidence[url] = Path(raw_path).expanduser()
    return evidence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="podcast-rag discovery",
        description=(
            "Report offline RSS, HTML, and uploaded-text transcript evidence for OPML feeds."
        ),
    )
    parser.add_argument("--opml", required=True, type=Path, help="Path to an OPML file")
    parser.add_argument(
        "--evidence",
        action="append",
        default=[],
        metavar="URL=FILE",
        help="Map a public feed, episode, or transcript URL to a local evidence file; repeatable",
    )
    parser.add_argument(
        "--output", type=Path, help="Also write the strict JSON report to this path"
    )
    parser.add_argument("--max-bytes", type=int, default=5_000_000, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_offline_discovery(
            args.opml,
            _cli_evidence(args.evidence),
            max_bytes=args.max_bytes,
        )
        payload = json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True)
        if args.output is not None:
            args.output.write_text(payload + "\n", encoding="utf-8")
    except (OSError, PodcastRagError, ValueError) as exc:
        print(f"discovery failed: {exc}", file=sys.stderr)
        return 2
    print(payload)
    return 1 if result.errors or any(report.status != "found" for report in result.reports) else 0


if __name__ == "__main__":
    raise SystemExit(main())
