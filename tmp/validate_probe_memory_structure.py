import json
import os
import shutil
import importlib.util
from dataclasses import asdict
from types import SimpleNamespace

from chatarena.policy import PolicyMemoryStore, ProbePolicy
from chatarena.policy.decision_policy import DecisionPolicy


def _load_test_helpers():
    script_path = os.path.join(os.path.dirname(__file__), "test_probe_and_realization_gpt52.py")
    spec = importlib.util.spec_from_file_location("test_probe_and_realization_gpt52", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def main():
    helpers = _load_test_helpers()
    args = helpers.build_runtime_args()
    args.save_memory = True
    args.policy_memory_dir = "./tmp/policy_memory_structure_validation"
    args.current_game_number = 424242

    if os.path.exists(args.policy_memory_dir):
        shutil.rmtree(args.policy_memory_dir)
    os.makedirs(args.policy_memory_dir, exist_ok=True)

    store = PolicyMemoryStore(args)
    args.probe_memory_store = store

    case = helpers.setup_case_villager_relation_probe(args)
    belief_state = case["belief_state"]

    probe_policy = ProbePolicy(belief_state, memory_store=store)
    focus = probe_policy._default_probe_focus(
        belief_summary=belief_state.prompt_summary(),
        gaps=probe_policy.extract_topk_gaps(topk=3),
    )
    candidates = probe_policy._fallback_strategy_candidates(focus)
    medium = next(item for item in candidates if item.get("risk_level") == "medium")

    probe_intent = {
        "gap_id": focus.get("gap_id", ""),
        "gap_information": focus.get("gap_information", ""),
        "target_players": list(medium.get("target_players", [])),
        "strategy_type": str(medium.get("strategy_type", "")),
        "strategy_id": str(medium.get("strategy_id", "")),
        "probe_goal": str(medium.get("probe_goal", "")),
        "public_utterance": str(medium.get("public_utterance", "")),
        "private_rationale": str(medium.get("private_rationale", "")),
        "strategy_candidates": candidates,
        "memory_id": "policy_validation_case_001",
        "memory_hints": [],
    }
    belief_state.set_probe_intent(probe_intent)

    response = probe_intent["public_utterance"]
    DecisionPolicy._persist_policy_memory_pending(
        arg=args,
        belief_state=belief_state,
        role=case["role"],
        turns=case["turn"],
        day_night=case["phase"],
        alives=["Player 1", "Player 2", "Player 3", "Player 4", "Player 5", "Player 6"],
        response=response,
        include_graph=True,
        observation_count=0,
    )

    observation = [
        SimpleNamespace(agent_name="Player 2", content="I can explain my vote on Player 5, but I want Player 4 to answer too.", turn=2, visible_to="all"),
        SimpleNamespace(agent_name="Player 5", content="Right now I distrust Player 2 more than Player 4.", turn=2, visible_to="all"),
        SimpleNamespace(agent_name="Player 4", content="Between 2 and 5, I trust 5 slightly more.", turn=2, visible_to="all"),
    ]

    DecisionPolicy._finalize_pending_memory_snapshot(
        arg=args,
        belief_state=belief_state,
        observation=observation,
        include_graph=True,
    )

    item = store.items[-1]
    payload = asdict(item)

    checks = {
        "has_probe_intent": bool(payload.get("probe_intent")),
        "has_strategy_type": "strategy_type" in payload.get("probe_intent", {}),
        "has_public_utterance": "public_utterance" in payload.get("probe_intent", {}),
        "has_private_rationale": "private_rationale" in payload.get("probe_intent", {}),
        "has_probe_strategy": "probe_strategy" in payload.get("probe_intent", {}),
        "has_risk_level": "risk_level" in payload.get("probe_intent", {}),
        "has_all_player_true_roles": bool(payload.get("result", {}).get("all_player_true_roles")),
    }

    output = {
        "checks": checks,
        "memory_item": payload,
    }

    out_path = "./tmp/probe_memory_structure_validation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(json.dumps(output["checks"], ensure_ascii=False, indent=2))
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    main()
