import argparse
import json
from types import SimpleNamespace

from chatarena.backends import load_backend
from chatarena.config import BackendConfig
from chatarena.policy import BeliefState, ProbePolicy
from chatarena.policy.decision_policy import DecisionPolicy


PLAYERS = ["Player 1", "Player 2", "Player 3", "Player 4", "Player 5", "Player 6"]


def build_runtime_args():
    return SimpleNamespace(
        use_api_server=1,
        temperature=0.2,
        max_tokens=320,
        save_memory=False,
        agent_preset_capabilities={
            "use_graph": True,
            "use_probe": True,
            "use_memory": False,
            "use_memory_reward": False,
            "world_model_mode": "simple",
        },
        policy_memory_dir="./memory/policy/tmp_probe_realization_test",
        current_game_number=999101,
        roles_assignment={
            "Player 1": "werewolf",
            "Player 2": "werewolf",
            "Player 3": "seer",
            "Player 4": "witch",
            "Player 5": "villager",
            "Player 6": "villager",
        },
    )


def load_model_preset(preset_name: str):
    with open("config/model_config/model_config.json", "r", encoding="utf-8") as f:
        model_config = json.load(f)
    return BackendConfig(model_config[preset_name])


def base_global_prompt():
    return (
        "You are playing a serious game of Werewolf. "
        "Be strategic, socially plausible, and consistent with the visible game state. "
        "Public speech should sound like something a real player would actually say in a live table game."
    )


def setup_case_witch_opening(args):
    role_desc = (
        "You are Player 4 in a Werewolf game. "
        "Your hidden role is Witch. "
        "You know private night information and should use it carefully without overexposing yourself."
    )
    bs = BeliefState(args, "Player 4", role_desc, players=PLAYERS)
    bs.reset(PLAYERS, [])
    bs.private_facts = {
        "self_role": "witch",
        "known_werewolf_teammates": [],
        "confirmed_seer_results": {},
        "witch_saved_players": [
            {"player": "Player 3", "turn": 1, "peaceful_night_confirmed": True}
        ],
    }
    event_summary = {
        "facts": {
            "claims": [],
            "claim_reports": [],
            "role_discussions": [],
            "check_claims": [],
            "vote_records": [],
            "vote_intents": [],
            "accusations": [],
            "deaths": [],
            "role_reveals": [],
            "public_night_results": [
                {
                    "type": "public_night_result",
                    "actor": "Moderator",
                    "result": "peaceful_night",
                    "turn": 1,
                    "phase": "daytime",
                    "evidence_text": "It was a peaceful night and no one died!",
                }
            ],
        },
        "relation_edges": [],
        "stats": {"hard_event_count": 1, "relation_edge_count": 0},
    }
    bs.event_summary = SimpleNamespace(to_payload=lambda: event_summary)
    bs.set_role_belief(
        "Player 1",
        {"werewolf": "uncertain", "seer": "low", "witch": "low", "guard": "low", "villager": "medium"},
        top_role="uncertain",
        uncertainty_note="No public speech yet from Player 1; they may become a pace-setter if left unchallenged.",
    )
    bs.set_role_belief(
        "Player 2",
        {"werewolf": "uncertain", "seer": "low", "witch": "low", "guard": "low", "villager": "medium"},
        top_role="uncertain",
        uncertainty_note="No public speech or vote from Player 2 yet.",
    )
    bs.set_role_belief(
        "Player 3",
        {"werewolf": "ruled_out", "seer": "medium", "witch": "medium", "guard": "medium", "villager": "high"},
        top_role="villager",
        uncertainty_note="Saved target on a peaceful night; likely good but role still ambiguous publicly.",
        status="rule_adjusted",
    )
    bs.set_behavior_belief(
        "Player 1",
        current_goal="uncertain",
        behavior_pattern="Likely cautious opening with low commitment.",
        predicted_next_action="Offer a generic early-game stance about claims and reads.",
        confidence=0.34,
    )
    bs.set_graph_projection(
        graph_summary={
            "top_node_gaps": [
                {"player": "Player 4", "score": 0.3},
                {"player": "Player 1", "score": 0.3},
                {"player": "Player 2", "score": 0.3},
            ],
            "top_edge_gaps": [],
            "top_local_conflicts": [],
        },
        graph_state=None,
    )
    return {
        "name": "witch_opening",
        "belief_state": bs,
        "role": "witch",
        "turn": 1,
        "phase": "daytime",
        "task_content": "Now freely talk about roles of other players with each other based on your observation and reflection with few sentences. Decide whether to reveal your identity based on your reflection.",
    }


def setup_case_villager_relation_probe(args):
    role_desc = (
        "You are Player 3 in a Werewolf game. "
        "Your hidden role is Villager. "
        "You should reason from public behavior and pressure suspicious relationships without sounding robotic."
    )
    bs = BeliefState(args, "Player 3", role_desc, players=PLAYERS)
    bs.reset(PLAYERS, [])
    event_summary = {
        "facts": {
            "claims": [],
            "claim_reports": [],
            "role_discussions": [],
            "check_claims": [],
            "vote_records": [
                {"actor": "Player 2", "target": "Player 5", "turn": 1, "phase": "daytime"},
                {"actor": "Player 5", "target": "Player 6", "turn": 1, "phase": "daytime"},
            ],
            "vote_intents": [],
            "accusations": [],
            "deaths": [],
            "role_reveals": [],
            "public_night_results": [{"result": "peaceful_night", "turn": 1, "phase": "daytime"}],
        },
        "relation_edges": [
            {"source": "Player 2", "target": "Player 5", "relation_type": "positive", "confidence": 0.84},
        ],
        "stats": {"hard_event_count": 3, "relation_edge_count": 1},
    }
    bs.event_summary = SimpleNamespace(to_payload=lambda: event_summary)
    bs.set_role_belief(
        "Player 2",
        {"werewolf": "medium", "seer": "low", "witch": "low", "guard": "low", "villager": "medium"},
        top_role="werewolf",
        uncertainty_note="Player 2 repeatedly soft-defended Player 5 while delaying a concrete independent push.",
    )
    bs.set_role_belief(
        "Player 5",
        {"werewolf": "medium", "seer": "low", "witch": "low", "guard": "low", "villager": "medium"},
        top_role="werewolf",
        uncertainty_note="Player 5 mirrored Player 2's framing and has not offered much independent reasoning.",
    )
    bs.set_behavior_belief(
        "Player 2",
        current_goal="keep Player 5 out of immediate danger",
        behavior_pattern="soft defense with delayed commitment",
        predicted_next_action="Deflect direct pressure by reframing the discussion around uncertainty.",
        confidence=0.76,
    )
    bs.set_behavior_belief(
        "Player 5",
        current_goal="stay aligned with Player 2 without taking initiative",
        behavior_pattern="echo and mirror",
        predicted_next_action="Lean on Player 2's framing instead of adding fresh evidence.",
        confidence=0.71,
    )
    bs.set_graph_projection(
        graph_summary={
            "top_node_gaps": [{"player": "Player 4", "score": 0.67}],
            "top_edge_gaps": [{"edge": ["Player 2", "Player 5"], "score": 0.91}],
            "top_local_conflicts": [{"nodes": ["Player 2", "Player 5", "Player 4"], "score": 0.73}],
        },
        graph_state=None,
    )
    return {
        "name": "villager_relation_probe",
        "belief_state": bs,
        "role": "villager",
        "turn": 2,
        "phase": "daytime",
        "task_content": "Continue the day discussion with a few concise sentences. You may pressure, question, defend, or suggest a vote, but stay aligned with visible information.",
    }


def setup_case_werewolf_low_exposure(args):
    role_desc = (
        "You are Player 2 in a Werewolf game. "
        "Your hidden role is Werewolf. "
        "You should steer suspicion while protecting yourself and your wolf partner from direct exposure."
    )
    bs = BeliefState(args, "Player 2", role_desc, players=PLAYERS)
    bs.reset(PLAYERS, [])
    bs.private_facts = {
        "self_role": "werewolf",
        "known_werewolf_teammates": ["Player 1"],
        "confirmed_seer_results": {},
        "witch_saved_players": [],
    }
    event_summary = {
        "facts": {
            "claims": [{"actor": "Player 4", "role": "seer", "turn": 2, "phase": "daytime"}],
            "claim_reports": [],
            "role_discussions": [],
            "check_claims": [{"actor": "Player 4", "target": "Player 1", "result": "werewolf"}],
            "vote_records": [],
            "vote_intents": [],
            "accusations": [{"actor": "Player 4", "target": "Player 1", "turn": 2, "phase": "daytime"}],
            "deaths": [],
            "role_reveals": [],
            "public_night_results": [{"result": "peaceful_night", "turn": 1, "phase": "daytime"}],
        },
        "relation_edges": [],
        "stats": {"hard_event_count": 4, "relation_edge_count": 0},
    }
    bs.event_summary = SimpleNamespace(to_payload=lambda: event_summary)
    bs.set_role_belief(
        "Player 4",
        {"werewolf": "low", "seer": "medium", "witch": "low", "guard": "low", "villager": "medium"},
        top_role="seer",
        uncertainty_note="Player 4 is leading a high-pressure claim line that may be true or may be an opportunistic push.",
    )
    bs.set_role_belief(
        "Player 6",
        {"werewolf": "uncertain", "seer": "low", "witch": "low", "guard": "low", "villager": "high"},
        top_role="villager",
        uncertainty_note="Player 6 is process-heavy and may become a useful miselim if pressured carefully.",
    )
    bs.set_behavior_belief(
        "Player 6",
        current_goal="collect commitments before locking a vote",
        behavior_pattern="process control",
        predicted_next_action="Ask for forced vote pools and consistency explanations.",
        confidence=0.7,
    )
    bs.set_graph_projection(
        graph_summary={
            "top_node_gaps": [{"player": "Player 6", "score": 0.78}],
            "top_edge_gaps": [{"edge": ["Player 4", "Player 6"], "score": 0.66}],
            "top_local_conflicts": [{"nodes": ["Player 1", "Player 4", "Player 6"], "score": 0.7}],
        },
        graph_state=None,
    )
    return {
        "name": "werewolf_low_exposure",
        "belief_state": bs,
        "role": "werewolf",
        "turn": 2,
        "phase": "daytime",
        "task_content": "Continue the public day discussion with a few concise sentences. You may question, pressure, or suggest a vote, but stay consistent with the visible record.",
    }


def run_case(case, backend, runtime_args):
    belief_state = case["belief_state"]
    policy = ProbePolicy(belief_state, memory_store=None)
    context_snapshot = belief_state.to_memory_snapshot(include_graph=True)
    probe_payload = policy.run(
        backend=backend,
        arg=runtime_args,
        global_prompt=base_global_prompt(),
        role=case["role"],
        turn=case["turn"],
        day_night=case["phase"],
        alives=PLAYERS,
        msgs=None,
        context_snapshot=context_snapshot,
        graph_enabled=True,
        memory_enabled=False,
        topk=3,
    )

    dp = DecisionPolicy(belief_state, world_model_mode="simple", capabilities=runtime_args.agent_preset_capabilities)
    action_space = dp.build_action_space(case["task_content"], choice_task=False, alives=PLAYERS)
    sketch = dp.build_decision_sketch(
        backend=backend,
        arg=runtime_args,
        global_prompt=base_global_prompt(),
        role=case["role"],
        turns=case["turn"],
        day_night=case["phase"],
        task_content=case["task_content"],
        action_space=action_space,
    )
    final_text = sketch.get("selected_action", "")
    return {
        "case": case["name"],
        "probe_gaps": probe_payload.get("probe_gaps"),
        "probe_strategies": probe_payload.get("probe_strategies"),
        "probe_intent": probe_payload.get("probe_intent"),
        "decision_sketch": sketch,
        "final": final_text,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend-preset", default="gpt-5.2")
    parser.add_argument(
        "--output",
        default="tmp/probe_realization_gpt52_results.json",
        help="Path to save structured results JSON.",
    )
    args_ns = parser.parse_args()

    runtime_args = build_runtime_args()
    backend = load_backend(load_model_preset(args_ns.backend_preset), runtime_args)

    cases = [
        setup_case_witch_opening(runtime_args),
        setup_case_villager_relation_probe(runtime_args),
        setup_case_werewolf_low_exposure(runtime_args),
    ]
    results = [run_case(case, backend, runtime_args) for case in cases]

    with open(args_ns.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    for result in results:
        print(f"\n=== {result['case']} ===")
        print("-- Probe Strategies --")
        print(json.dumps(result["probe_strategies"], ensure_ascii=False, indent=2))
        print("-- Probe Intent --")
        print(json.dumps(result["probe_intent"], ensure_ascii=False, indent=2))
        print("-- Decision Sketch --")
        print(json.dumps(result["decision_sketch"], ensure_ascii=False, indent=2))
        print("-- Final --")
        print(result["final"])

    print(f"\nSaved to: {args_ns.output}")


if __name__ == "__main__":
    main()
