import pytest

from podcast_rag.contracts import (
    Abstention,
    ActiveRecall,
    CoreSummary,
    EpisodeStudyGuide,
    HostUniqueFraming,
)
from podcast_rag.errors import GroundingError
from podcast_rag.generation.grounding import validate_final_generation_contract
from tests.grounding_helpers import make_chunk, make_episode, make_guide


def mixed_quiz_guide() -> EpisodeStudyGuide:
    episode = make_episode()
    guide = make_guide(make_chunk(), episode)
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


def abstention_only_guide() -> EpisodeStudyGuide:
    episode = make_episode()
    guide = make_guide(make_chunk(), episode)
    guide.summary = CoreSummary(episode_guid=episode.guid)
    guide.host_framing = HostUniqueFraming(episode_guid=episode.guid)
    guide.active_recall = ActiveRecall(episode_guid=episode.guid)
    guide.abstentions = [
        Abstention(topic="Unmentioned topic", reason="No supporting retrieved context")
    ]
    return guide


def test_final_contract_requires_three_quiz_items_per_type() -> None:
    guide = mixed_quiz_guide()
    guide.active_recall.quiz_items = guide.active_recall.quiz_items[:5]

    with pytest.raises(GroundingError, match="at least 3"):
        validate_final_generation_contract(guide)


def test_final_contract_accepts_three_quiz_items_per_type() -> None:
    guide = mixed_quiz_guide()

    assert validate_final_generation_contract(guide) == guide


def test_final_contract_preserves_abstention_only_output() -> None:
    guide = abstention_only_guide()

    assert validate_final_generation_contract(guide) == guide


def test_final_contract_requires_exact_expected_abstention_topics() -> None:
    guide = abstention_only_guide()

    with pytest.raises(GroundingError, match="Missing expected abstention topics"):
        validate_final_generation_contract(
            guide,
            expected_abstention_topics=["Unmentioned topic", "Launch code"],
        )

    guide.abstentions.append(
        Abstention(topic="Launch code", reason="No supporting retrieved context")
    )
    assert (
        validate_final_generation_contract(
            guide,
            expected_abstention_topics=["Unmentioned topic", "Launch code"],
        )
        == guide
    )
