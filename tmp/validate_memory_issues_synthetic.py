import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

from chatarena.policy.decision_policy import DecisionPolicy
from chatarena.policy.probe import PolicyMemoryStore


class FakeBeliefState:
    def __init__(self, agent_name: str, probe_intent: dict):
        self.agent_name = agent_name
        self.current_probe_intent = probe_intent

    def to_memory_snapshot(self, include_graph: bool = False):
        snapshot = {
            "belief_state": {
                "private_facts": {"self_role": "villager"},
                "event_summary": {"turn": 1, "phase": "daytime"},
            },
            "belief_summary": f"synthetic snapshot for {self.agent_name}",
            "graph_summary": {"enabled": bool(include_graph)},
            "graph_gaps": [],
        }
        return snapshot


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
    root = Path("tmp/memory_issue_synthetic_store")
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    args = SimpleNamespace(
        save_memory=True,
        policy_memory_dir=str(root),
        current_game_number=999,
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

    # Villager first daytime speech -> pending item A
    belief_a = FakeBeliefState(
        "Player 5",
        build_probe_intent(
            "policy_synth_a",
            ["Player 3", "Player 4"],
            "Player 4, explain your read on Player 3.",
        ),
    )
    DecisionPolicy._persist_policy_memory_pending(
        arg=args,
        belief_state=belief_a,
        role="villager",
        turns=1,
        day_night="daytime",
        alives=["Player 1", "Player 2", "Player 3", "Player 4", "Player 5", "Player 6"],
        response="Player 4, explain your read on Player 3.",
        include_graph=True,
        observation_count=42,
    )

    # Same villager acts again later in daytime -> finalize A, then persist B
    observation_for_finalize = [
        make_msg("Player 3", "I think Player 4 is fine.", turn=1),
        make_msg("Player 4", "I liked the structure push.", turn=1),
    ]
    DecisionPolicy._finalize_pending_memory_snapshot(
        arg=args,
        belief_state=belief_a,
        observation=observation_for_finalize,
        include_graph=True,
    )

    belief_b = FakeBeliefState(
        "Player 5",
        build_probe_intent(
            "policy_synth_b",
            ["Player 4"],
            "Player 4, what caused the peaceful night?",
        ),
    )
    DecisionPolicy._persist_policy_memory_pending(
        arg=args,
        belief_state=belief_b,
        role="villager",
        turns=1,
        day_night="daytime",
        alives=["Player 1", "Player 2", "Player 3", "Player 4", "Player 5", "Player 6"],
        response="Player 4, what caused the peaceful night?",
        include_graph=True,
        observation_count=47,
    )

    # Simulate end-of-run save without another Player 5 action.
    if hasattr(args.probe_memory_store, "save"):
        args.probe_memory_store.save()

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
        "count": len(rows),
        "duplicate_issue_reproduced": len(rows) == 2,
        "unfinished_finalize_issue_reproduced": any(
            row["has_context_after"] is False or row["all_player_true_roles_len"] == 0 for row in rows
        ),
        "rows": rows,
        "diagnosis": {
            "extra_items_mean": "same villager can persist multiple daytime samples if they act multiple times with a probe_intent",
            "unfinished_finalize_mean": "latest pending item remains incomplete if the same agent never acts again before run-end save",
        },
    }

    out_path = Path("tmp/memory_issue_synthetic_validation.json")
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved to: {out_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
