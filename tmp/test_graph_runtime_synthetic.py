import json

from chatarena.policy.graph import GraphSummaryAdapter, SignedBeliefGraphRuntime, SocialEvent


PLAYERS = ["Player 1", "Player 2", "Player 3", "Player 4", "Player 5", "Player 6"]


def build_case_events():
    return [
        SocialEvent(type="support", source="Player 1", target="Player 4", confidence=1.0),
        SocialEvent(type="working_trust", source="Player 1", target="Player 4", confidence=1.0),
        SocialEvent(type="attack", source="Player 1", target="Player 2", confidence=1.0),
        SocialEvent(type="vote", source="Player 1", target="Player 2", confidence=1.0),
        SocialEvent(type="support", source="Player 2", target="Player 3", confidence=1.0),
        SocialEvent(type="support", source="Player 3", target="Player 2", confidence=1.0),
        SocialEvent(type="attack", source="Player 2", target="Player 4", confidence=1.0),
        SocialEvent(type="attack", source="Player 3", target="Player 4", confidence=1.0),
        SocialEvent(type="claim_role", source="Player 1", meta={"role": "seer"}, confidence=1.0),
        SocialEvent(type="check_bad", source="Player 1", target="Player 2", confidence=1.0),
        SocialEvent(type="check_good", source="Player 1", target="Player 4", confidence=1.0),
    ]


def run_case(name: str, anchor_scores):
    runtime = SignedBeliefGraphRuntime()
    summary_adapter = GraphSummaryAdapter()
    state = runtime.run(players=PLAYERS, events=build_case_events(), anchor_scores=anchor_scores)
    summary = summary_adapter.build(
        state,
        event_stats={"case": name, "event_count": len(build_case_events())},
        unsupported_event_types=[],
    )
    return state, summary


def compact_result(name: str, state, summary):
    interesting_scores = {player: round(state.belief_scores.get(player, 0.0), 4) for player in PLAYERS}
    interesting_gaps = {player: round(state.node_gap.get(player, 0.0), 4) for player in PLAYERS}
    return {
        "case": name,
        "anchor_scores": summary.anchor_scores,
        "belief_scores": interesting_scores,
        "node_gap": interesting_gaps,
        "top_node_gaps": summary.top_node_gaps,
        "top_edge_gaps": summary.top_edge_gaps[:3],
        "top_local_conflicts": summary.top_local_conflicts[:3],
    }


def main():
    cases = [
        ("no_anchor", {}),
        ("self_good_anchor", {"Player 1": 1.0}),
        ("seer_private_results", {"Player 1": 1.0, "Player 2": -1.0, "Player 4": 1.0}),
        ("werewolf_private_team", {"Player 2": -1.0, "Player 3": -1.0}),
    ]

    outputs = []
    for name, anchors in cases:
        state, summary = run_case(name, anchors)
        outputs.append(compact_result(name, state, summary))

    print(json.dumps(outputs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
