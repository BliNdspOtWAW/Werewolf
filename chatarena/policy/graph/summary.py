from __future__ import annotations

from typing import Dict, List

from .runtime import rank_dict_desc
from .social_event import BeliefGraphState, GraphSummary


class GraphSummaryAdapter:
    VERSION = "graph_summary_v1"

    def build(
        self,
        state: BeliefGraphState,
        event_stats: Dict[str, object],
        unsupported_event_types: List[str],
        topk: int = 5,
    ) -> GraphSummary:
        return GraphSummary(
            version=self.VERSION,
            event_stats=event_stats,
            anchor_scores=dict(state.anchor_scores),
            belief_scores=dict(state.belief_scores),
            top_node_gaps=[
                {"player": player, "score": score}
                for player, score in rank_dict_desc(state.node_gap, topk=topk)
            ],
            top_edge_gaps=[
                {"edge": [i, j], "score": score}
                for (i, j), score in rank_dict_desc(state.edge_gap, topk=topk)
            ],
            top_local_conflicts=[
                {"nodes": list(nodes), "score": score}
                for nodes, score in state.local_conflicts[:topk]
            ],
            claims_by_role={role: list(players) for role, players in state.claims_by_role.items()},
            check_messages=[
                {"source": source, "target": target, "sign": sign, "weight": weight}
                for source, target, sign, weight in state.check_messages
            ],
            unsupported_event_types=list(unsupported_event_types or []),
        )
