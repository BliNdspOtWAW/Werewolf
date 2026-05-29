from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class SocialEvent:
    type: str
    source: Optional[str] = None
    target: Optional[str] = None
    confidence: float = 1.0
    meta: Dict[str, object] = field(default_factory=dict)


@dataclass
class BeliefGraphState:
    players: List[str]
    W_pos_social: Dict[Tuple[str, str], float] = field(default_factory=dict)
    W_working_trust: Dict[Tuple[str, str], float] = field(default_factory=dict)
    W_neg_social: Dict[Tuple[str, str], float] = field(default_factory=dict)
    anchor_scores: Dict[str, float] = field(default_factory=dict)
    claims_by_role: Dict[str, List[str]] = field(default_factory=dict)
    check_messages: List[Tuple[str, str, int, float]] = field(default_factory=list)
    belief_scores: Dict[str, float] = field(default_factory=dict)
    node_gap: Dict[str, float] = field(default_factory=dict)
    edge_gap: Dict[Tuple[str, str], float] = field(default_factory=dict)
    local_conflicts: List[Tuple[Tuple[str, ...], float]] = field(default_factory=list)


@dataclass
class GraphSummary:
    version: str
    event_stats: Dict[str, object]
    anchor_scores: Dict[str, float]
    belief_scores: Dict[str, float]
    top_node_gaps: List[Dict[str, object]]
    top_edge_gaps: List[Dict[str, object]]
    top_local_conflicts: List[Dict[str, object]]
    claims_by_role: Dict[str, List[str]]
    check_messages: List[Dict[str, object]]
    unsupported_event_types: List[str] = field(default_factory=list)
