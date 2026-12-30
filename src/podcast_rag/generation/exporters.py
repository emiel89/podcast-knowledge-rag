import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from podcast_rag.contracts import EpisodeStudyGuide


@dataclass(frozen=True, slots=True)
class ExportPaths:
    json_path: Path
    markdown_path: Path
    obsidian_path: Path
    anki_path: Path


def export_stem(episode_guid: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", episode_guid)
    normalized = normalized.strip(" .-_")[:64].strip(" .-_") or "episode"
    digest = hashlib.sha256(episode_guid.encode()).hexdigest()[:10]
    return f"{normalized}-{digest}"


def markdown_export(guide: EpisodeStudyGuide) -> str:
    lines = [
        f"# {guide.episode_title}",
        "",
        f"- Episode GUID: `{guide.episode_guid}`",
        f"- Feed: {guide.feed_url}",
        f"- Transcript SHA-256: `{guide.transcript_sha256}`",
        "",
        "## Core Summary & Concept Guide",
        "",
        "### Major Points",
        "",
    ]
    lines.extend(f"- {item.text}" for item in guide.summary.major_points)
    lines.extend(("", "### Concepts", ""))
    lines.extend(
        f"- **{concept.name}**: {concept.explanation.text}" for concept in guide.summary.concepts
    )
    lines.extend(("", "## Host-Unique Framing", ""))
    lines.extend(
        f"- **{entry.host} — {entry.kind}**: {entry.framing.text}"
        for entry in guide.host_framing.entries
    )
    lines.extend(("", "## Active Recall", "", "### Flashcards", ""))
    for card in guide.active_recall.flashcards:
        lines.extend((f"- **Front:** {card.front}", f"  **Answer:** {card.back}"))
    lines.extend(("", "### Quiz", ""))
    for index, item in enumerate(guide.active_recall.quiz_items, start=1):
        lines.append(f"{index}. {item.question}")
        for option_index, option in enumerate(item.options or [], start=1):
            lines.append(f"   {option_index}. {option}")
        lines.append(f"   **Answer:** {item.answer_key}")
    lines.extend(("", "## Abstentions", ""))
    for abstention in guide.abstentions:
        reason = abstention.reason.strip()
        if reason.startswith(abstention.marker):
            reason = reason[len(abstention.marker) :].lstrip()
        suffix = f" — {reason}" if reason else ""
        lines.append(f"- **{abstention.topic}**: {abstention.marker}{suffix}")
    return "\n".join(lines).rstrip() + "\n"


def obsidian_export(guide: EpisodeStudyGuide) -> str:
    lines = ["#flashcards #podcast", ""]
    for card in guide.active_recall.flashcards:
        front = re.sub(r"\{\{c\d+::(.*?)\}\}", r"==\1==", card.front)
        lines.append(f"{front}:: {card.back}")
    return "\n".join(lines).rstrip() + "\n"


def tsv_field(text: str) -> str:
    return " ".join(text.replace("\t", " ").splitlines())


def anki_export(guide: EpisodeStudyGuide) -> str:
    return "".join(
        f"{tsv_field(card.front)}\t{tsv_field(card.back)}\n"
        for card in guide.active_recall.flashcards
    )


def write_text(path: Path, content: str) -> None:
    temporary_path = path.with_name(f"{path.name}.tmp")
    temporary_path.write_text(content, encoding="utf-8", newline="\n")
    temporary_path.replace(path)


def export_study_guide(guide: EpisodeStudyGuide, output_dir: Path) -> ExportPaths:
    validated = EpisodeStudyGuide.model_validate(guide.model_dump(mode="json"))
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = export_stem(validated.episode_guid)
    paths = ExportPaths(
        json_path=output_dir / f"{stem}.json",
        markdown_path=output_dir / f"{stem}.md",
        obsidian_path=output_dir / f"{stem}-obsidian.md",
        anki_path=output_dir / f"{stem}-anki.tsv",
    )
    write_text(paths.json_path, validated.model_dump_json(indent=2) + "\n")
    write_text(paths.markdown_path, markdown_export(validated))
    write_text(paths.obsidian_path, obsidian_export(validated))
    write_text(paths.anki_path, anki_export(validated))
    return paths
