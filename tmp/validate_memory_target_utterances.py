import json
import os
import shutil
from types import SimpleNamespace

from chatarena.message import Message
from chatarena.policy import BeliefState
from chatarena.policy.decision_policy import DecisionPolicy
from chatarena.policy.probe import PolicyMemoryStore


TMP_DIR = os.path.normpath("./tmp/policy_memory_target_utterances_test")


def build_args():
    return SimpleNamespace(
        save_memory=True,
        policy_memory_dir=TMP_DIR,
        current_game_number=424242,
        use_api_server=0,
    )


def build_belief_state(args):
    players = ["Player 1", "Player 2", "Player 3", "Player 4", "Player 5", "Player 6"]
    role_desc = "You are Player 3, a villager."
    bs = BeliefState(args, "Player 3", role_desc, players=players)
    bs.reset(players, [])
    bs.set_role_belief(
        "Player 2",
        {
            "werewolf": "medium",
            "seer": "low",
            "witch": "low",
            "guard": "low",
            "villager": "medium",
        },
        top_role="werewolf",
        uncertainty_note="Player 2 looks coordinated with Player 5.",
    )
    bs.set_behavior_belief(
        "Player 2",
        current_goal="protect Player 5",
        behavior_pattern="soft defense",
        predicted_next_action="avoid direct commitment",
        confidence=0.7,
    )
    return bs


def main():
    if os.path.exists(TMP_DIR):
        shutil.rmtree(TMP_DIR)

    args = build_args()
    store = PolicyMemoryStore(args)
    args.probe_memory_store = store
    bs = build_belief_state(args)

    bs.set_probe_intent(
        {
            "memory_id": "policy_test_memory_001",
            "gap_id": "edge_gap_Player 2_Player 5",
            "gap_information": "The relation between Player 2 and Player 5 is highly ambiguous.",
            "target_players": ["Player 2", "Player 5"],
            "probe_strategy": "Ask both players to explain their alignment and vote logic.",
            "probe_goal": "Test whether Player 2 and Player 5 are coordinating.",
            "memory_hints": [],
        }
    )

    initial_observation = [
        Message(agent_name="Moderator", content="Day 2 discussion begins.", turn=2),
        Message(agent_name="Player 4", content="I still think Player 2 is suspicious.", turn=2),
    ]

    DecisionPolicy._persist_policy_memory_pending(
        arg=args,
        belief_state=bs,
        role="villager",
        turns=2,
        day_night="daytime",
        alives=["Player 1", "Player 2", "Player 3", "Player 4", "Player 5", "Player 6"],
        response="Player 2 and Player 5, explain why your reads line up so neatly without sharing concrete evidence.",
        include_graph=False,
        observation_count=len(initial_observation),
    )

    next_observation = initial_observation + [
        Message(agent_name="Player 2", content="I am not protecting Player 5, I just think the case is weak.", turn=2),
        Message(agent_name="Player 5", content="My stance matches because the accusations were rushed, not because we are aligned.", turn=2),
        Message(agent_name="Player 1", content="That still sounds defensive.", turn=2),
    ]

    bs.set_behavior_belief(
        "Player 5",
        current_goal="deny coordination with Player 2",
        behavior_pattern="defensive mirroring",
        predicted_next_action="continue soft denial",
        confidence=0.74,
    )

    DecisionPolicy._finalize_pending_memory_snapshot(
        arg=args,
        belief_state=bs,
        observation=next_observation,
        include_graph=False,
    )

    items = store.items
    assert len(items) == 1, f"Expected 1 memory item, got {len(items)}"
    item = items[0]
    assert item.result is not None, "Expected result to be populated"
    assert item.result.context_after is not None, "Expected context_after in result"
    target_utts = item.result.target_player_utterances
    assert len(target_utts) == 2, f"Expected 2 target utterances, got {len(target_utts)}"
    assert {entry['player'] for entry in target_utts} == {"Player 2", "Player 5"}
    assert all("utterance" in entry and entry["utterance"] for entry in target_utts)

    print("memory validation passed")
    print(json.dumps(
        {
            "memory_id": item.memory_id,
            "probe_intent": {
                "gap_id": item.probe_intent.gap_id if item.probe_intent else "",
                "target_players": item.probe_intent.target_players if item.probe_intent else [],
                "probe_strategy": item.probe_intent.probe_strategy if item.probe_intent else "",
                "probe_goal": item.probe_intent.probe_goal if item.probe_intent else "",
            },
            "result": {
                "context_after_belief_summary": item.result.context_after.belief_summary,
                "target_player_utterances": item.result.target_player_utterances,
            },
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
