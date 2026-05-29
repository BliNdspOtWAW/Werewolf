import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chatarena.policy.decision_policy import DecisionPolicy
from chatarena.policy.probe import PolicyMemoryStore
from run_werewolf import _finalize_pending_memory_end_of_run


class FakeBeliefState:
    def __init__(self, agent_name: str, probe_intent: dict, history_messages=None):
        self.agent_name = agent_name
        self.current_probe_intent = probe_intent
        self.history_messages = history_messages or []

    def to_memory_snapshot(self, include_graph: bool = False):
        return {
            "belief_state": {
                "private_facts": {"self_role": "villager"},
                "event_summary": {"turn": 1, "phase": "daytime"},
            },
            "belief_summary": f"synthetic snapshot for {self.agent_name}",
            "graph_summary": {"enabled": bool(include_graph)},
            "graph_gaps": [],
        }


def make_msg(agent_name: str, content: str, turn: int = 1):
    return SimpleNamespace(
        agent_name=agent_name,
        content=content,
        turn=turn,
        visible_to="all",
    )


def build_probe_intent(memory_id: str, target_players: list[str], public_utterance: str):
    return {
        "memory_id": memory_id,
        "gap_id": "node_gap_Player 4",
        "gap_information": "Synthetic gap",
        "target_players": target_players,
        "strategy_type": "synthetic_probe",
        "strategy_id": f"strategy_{memory_id}",
        "probe_goal": "Synthetic probe goal",
        "public_utterance": public_utterance,
        "private_rationale": "Synthetic rationale",
        "memory_hints": [],
    }


def main():
    root = Path("tmp/memory_issue_fixed_store")
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    args = SimpleNamespace(
        save_memory=True,
        policy_memory_dir=str(root),
        current_game_number=1000,
        roles_assignment={
            "Player 1": "werewolf",
            "Player 2": "werewolf",
            "Player 3": "seer",
            "Player 4": "witch",
            "Player 5": "villager",
            "Player 6": "villager",
        },
    )
    args.probe_memory_store = PolicyMemoryStore(args)

    # Public speech turn should persist.
    belief_state = FakeBeliefState(
        "Player 5",
        build_probe_intent(
            "policy_fixed_a",
            ["Player 3", "Player 4"],
            "Player 4, explain your read on Player 3.",
        ),
        history_messages=[
            make_msg("Player 3", "I think Player 4 is fine.", turn=1),
            make_msg("Player 4", "I liked the structure push.", turn=1),
        ],
    )
    DecisionPolicy._persist_policy_memory_pending(
        arg=args,
        belief_state=belief_state,
        role="villager",
        turns=1,
        day_night="daytime",
        alives=["Player 1", "Player 2", "Player 3", "Player 4", "Player 5", "Player 6"],
        response="Player 4, explain your read on Player 3.",
        include_graph=True,
        observation_count=42,
        task_content="The next Player 5, you, continue talking with other players based on your observation and reflection with few sentences.",
        choice_task=False,
    )

    count_after_speech = len(args.probe_memory_store.items)

    # Voting/choice turn should NOT persist a second memory.
    DecisionPolicy._persist_policy_memory_pending(
        arg=args,
        belief_state=belief_state,
        role="villager",
        turns=1,
        day_night="daytime",
        alives=["Player 1", "Player 2", "Player 3", "Player 4", "Player 5", "Player 6"],
        response="Player 4.",
        include_graph=True,
        observation_count=47,
        task_content="The next Player 5, you, continue voting the players should be killed based on the discussion? Only choose one.",
        choice_task=True,
    )
    count_after_choice = len(args.probe_memory_store.items)

    runtime_agent = SimpleNamespace(
        belief_module=SimpleNamespace(belief_state=belief_state),
        capabilities={"use_graph": True},
    )
    fake_player = SimpleNamespace(agent=runtime_agent)
    fake_arena = SimpleNamespace(players=[fake_player], args=args)

    _finalize_pending_memory_end_of_run(fake_arena, args, args.probe_memory_store)

    rows = []
    for item in args.probe_memory_store.items:
        result = getattr(item, "result", None)
        rows.append(
            {
                "memory_id": item.memory_id,
                "agent_name": item.metadata.get("agent_name"),
                "observation_count_before": item.metadata.get("observation_count_before"),
                "has_context_after": bool(result and result.context_after is not None),
                "target_player_true_roles_len": len(result.target_player_true_roles) if result else 0,
                "all_player_true_roles_len": len(result.all_player_true_roles) if result else 0,
            }
        )

    summary = {
        "count_after_speech": count_after_speech,
        "count_after_choice": count_after_choice,
        "choice_task_not_persisted": count_after_choice == count_after_speech == 1,
        "end_of_run_finalize_completed": all(
            row["has_context_after"] and row["all_player_true_roles_len"] == 6 for row in rows
        ),
        "rows": rows,
    }

    out_path = Path("tmp/memory_issue_fixed_validation.json")
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved to: {out_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
