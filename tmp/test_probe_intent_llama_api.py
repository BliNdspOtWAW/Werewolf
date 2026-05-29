import argparse
import json
from types import SimpleNamespace

from chatarena.backends import load_backend
from chatarena.config import BackendConfig
from chatarena.policy import BeliefState, ProbePolicy


def build_args():
    return SimpleNamespace(
        use_api_server=1,
        temperature=0.2,
        max_tokens=260,
        save_memory=False,
        agent_preset_capabilities={
            "use_graph": True,
            "use_probe": True,
            "use_memory": False,
            "use_memory_reward": False,
            "world_model_mode": "simple",
        },
        policy_memory_dir="./memory/policy/tmp_probe_intent_test",
        current_game_number=999001,
    )


def load_model_preset(preset_name: str):
    with open("config/model_config/model_config.json", "r", encoding="utf-8") as f:
        model_config = json.load(f)
    preset = model_config[preset_name]
    return BackendConfig(preset)


def build_belief_state(args):
    players = ["Player 1", "Player 2", "Player 3", "Player 4", "Player 5", "Player 6"]
    role_desc = (
        "You are Player 3 in a Werewolf game. "
        "Your hidden role is Villager. "
        "You should reason carefully from public behavior, avoid exposing fake certainty, "
        "and try to identify suspicious coordination."
    )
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
        uncertainty_note="Player 2 defended Player 5 softly but avoided committing to a clear vote explanation.",
        evidence=[
            {"type": "speech", "summary": "Player 2 repeatedly softened suspicion on Player 5."},
            {"type": "vote", "summary": "Player 2 delayed stating a concrete vote target."},
        ],
    )
    bs.set_role_belief(
        "Player 5",
        {
            "werewolf": "medium",
            "seer": "low",
            "witch": "low",
            "guard": "low",
            "villager": "medium",
        },
        top_role="werewolf",
        uncertainty_note="Player 5 echoed Player 2's stance but did not provide independent reasoning.",
        evidence=[
            {"type": "speech", "summary": "Player 5 mirrored Player 2's suspicion language."},
        ],
    )
    bs.set_role_belief(
        "Player 4",
        {
            "werewolf": "low",
            "seer": "medium",
            "witch": "low",
            "guard": "low",
            "villager": "medium",
        },
        top_role="seer",
        uncertainty_note="Player 4 has a strong role claim but their timeline still has gaps.",
        evidence=[
            {"type": "claim", "summary": "Player 4 claimed seer late in the day."},
        ],
    )

    bs.set_behavior_belief(
        "Player 2",
        current_goal="keep Player 5 out of immediate danger",
        behavior_pattern="soft defense with delayed commitment",
        predicted_next_action="deflect direct pressure by reframing the discussion around uncertainty",
        confidence=0.76,
    )
    bs.set_behavior_belief(
        "Player 5",
        current_goal="stay aligned with Player 2 without taking initiative",
        behavior_pattern="echo and mirror",
        predicted_next_action="lean on Player 2's framing instead of adding fresh evidence",
        confidence=0.71,
    )

    graph_summary = {
        "top_node_gaps": [
            {"player": "Player 4", "score": 0.67},
        ],
        "top_edge_gaps": [
            {"edge": ["Player 2", "Player 5"], "score": 0.91},
        ],
        "top_local_conflicts": [
            {"nodes": ["Player 2", "Player 5", "Player 4"], "score": 0.73},
        ],
    }
    bs.set_graph_projection(graph_summary=graph_summary, graph_state=None)
    return bs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend-preset", default="llama-3.2-3b")
    args_ns = parser.parse_args()

    runtime_args = build_args()
    backend_config = load_model_preset(args_ns.backend_preset)
    backend = load_backend(backend_config, runtime_args)
    belief_state = build_belief_state(runtime_args)

    policy = ProbePolicy(belief_state, memory_store=None)
    context_snapshot = belief_state.to_memory_snapshot(include_graph=True)
    result = policy.run(
        backend=backend,
        arg=runtime_args,
        global_prompt="You are playing a serious game of Werewolf. Stay strategic and natural.",
        role="villager",
        turn=2,
        day_night="daytime",
        alives=["Player 1", "Player 2", "Player 3", "Player 4", "Player 5", "Player 6"],
        msgs=None,
        context_snapshot=context_snapshot,
        graph_enabled=True,
        memory_enabled=False,
        topk=3,
    )

    print("=== Probe Gaps ===")
    print(json.dumps(result["probe_gaps"], ensure_ascii=False, indent=2))
    print("\n=== Probe Intent ===")
    print(json.dumps(result["probe_intent"], ensure_ascii=False, indent=2))
    print("\n=== Naturalness Check ===")
    intent = result["probe_intent"]
    targets = ", ".join(intent.get("target_players", []) or []) or "(none)"
    print(f"Targets: {targets}")
    print(f"Strategy: {intent.get('probe_strategy', intent.get('probe_method', ''))}")
    print(f"Goal: {intent.get('probe_goal', '')}")


if __name__ == "__main__":
    main()
