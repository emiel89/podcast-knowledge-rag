import json
from pathlib import Path

from podcast_rag.contracts import Abstention, EpisodeStudyGuide
from podcast_rag.generation.exporters import export_stem, export_study_guide
from tests.grounding_helpers import make_chunk, make_episode, make_guide


def test_export_creates_all_study_formats(tmp_path: Path) -> None:
    episode = make_episode()
    chunk = make_chunk()
    guide = make_guide(chunk, episode)

    paths = export_study_guide(guide, tmp_path)

    assert all(
        path.exists()
        for path in (
            paths.json_path,
            paths.markdown_path,
            paths.obsidian_path,
            paths.anki_path,
        )
    )
    exported = EpisodeStudyGuide.model_validate_json(paths.json_path.read_text())
    assert exported == guide

    markdown = paths.markdown_path.read_text()
    assert "## Core Summary & Concept Guide" in markdown
    assert "## Host-Unique Framing" in markdown
    assert "## Active Recall" in markdown
    assert "[chunk-1 | 00:00:00]" in markdown

    obsidian = paths.obsidian_path.read_text()
    assert "What does retrieval do?:: It grounds answers [chunk-1 | 00:00:00]" in obsidian
    anki_rows = paths.anki_path.read_text().splitlines()
    assert len(anki_rows) == 1
    assert len(anki_rows[0].split("\t")) == 2


def test_markdown_export_prints_abstention_marker_once(tmp_path: Path) -> None:
    guide = make_guide(make_chunk(), make_episode())
    guide.abstentions = [
        Abstention(
            topic="Repeated marker",
            reason="[NOT IN TRANSCRIPT] No supporting retrieved context",
        ),
        Abstention(topic="Separate marker", reason="No supporting retrieved context"),
        Abstention(topic="Marker only", reason="[NOT IN TRANSCRIPT]"),
    ]

    paths = export_study_guide(guide, tmp_path)
    markdown = paths.markdown_path.read_text()
    lines = {
        item.topic: next(line for line in markdown.splitlines() if f"**{item.topic}**" in line)
        for item in guide.abstentions
    }

    assert lines["Repeated marker"] == (
        "- **Repeated marker**: [NOT IN TRANSCRIPT] — No supporting retrieved context"
    )
    assert lines["Separate marker"] == (
        "- **Separate marker**: [NOT IN TRANSCRIPT] — No supporting retrieved context"
    )
    assert lines["Marker only"] == "- **Marker only**: [NOT IN TRANSCRIPT]"
    assert all(line.count("[NOT IN TRANSCRIPT]") == 1 for line in lines.values())
    exported = EpisodeStudyGuide.model_validate_json(paths.json_path.read_text())
    assert exported.abstentions == guide.abstentions


def test_export_stem_blocks_path_traversal() -> None:
    stem = export_stem("../../evil")

    assert "/" not in stem
    assert "\\" not in stem
    assert not stem.startswith(".")
    assert stem.startswith("evil-")


def test_export_is_deterministic_and_stays_in_output_directory(tmp_path: Path) -> None:
    episode = make_episode()
    chunk = make_chunk()
    guide = make_guide(chunk, episode)
    guide.episode_guid = "../../evil"
    guide.summary.episode_guid = guide.episode_guid
    guide.host_framing.episode_guid = guide.episode_guid
    guide.active_recall.episode_guid = guide.episode_guid

    first = export_study_guide(guide, tmp_path)
    first_contents = {
        path: path.read_bytes()
        for path in (
            first.json_path,
            first.markdown_path,
            first.obsidian_path,
            first.anki_path,
        )
    }
    second = export_study_guide(guide, tmp_path)

    assert first == second
    assert all(path.parent == tmp_path for path in first_contents)
    assert all(path.read_bytes() == content for path, content in first_contents.items())
    assert json.loads(first.json_path.read_text())["episode_guid"] == "../../evil"
    assert not (tmp_path.parent / "evil.json").exists()
