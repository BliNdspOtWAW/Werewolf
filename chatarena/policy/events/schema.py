from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional


@dataclass
class StructuredEvent:
    type: str
    actor: Optional[str] = None
    target: Optional[str] = None
    turn: int = 0
    visibility: str = "public"
    confidence: float = 1.0
    payload: Dict[str, object] = field(default_factory=dict)


@dataclass
class StructuredEventBatch:
    version: str
    boundary: str
    observer: str
    players: List[str]
    events: List[StructuredEvent] = field(default_factory=list)
    stats: Dict[str, object] = field(default_factory=dict)


@dataclass
class PublicEvent:
    type: str
    actor: Optional[str] = None
    target: Optional[str] = None
    role: Optional[str] = None
    result: Optional[str] = None
    turn: int = 0
    phase: str = ""
    visibility: str = "public"
    confidence: float = 1.0
    evidence_text: str = ""
    source_message_index: Optional[int] = None
    source_actor: Optional[str] = None
    extraction_method: str = "rule"
    payload: Dict[str, object] = field(default_factory=dict)


@dataclass
class PublicRelationEdge:
    relation_type: str
    source: str
    target: str
    subtype: Optional[str] = None
    turn: int = 0
    phase: str = ""
    confidence: float = 0.8
    visibility: str = "public"
    evidence_text: str = ""
    extraction_method: str = "rule"
    meta: Dict[str, object] = field(default_factory=dict)


@dataclass
class EventSummary:
    version: str
    boundary: str
    observer: str
    players: List[str]
    turn: int = 0
    phase: str = ""
    alive_players: List[str] = field(default_factory=list)
    hard_events: List[PublicEvent] = field(default_factory=list)
    relation_edges: List[PublicRelationEdge] = field(default_factory=list)
    stats: Dict[str, object] = field(default_factory=dict)

    def facts(self) -> Dict[str, List[Dict[str, object]]]:
        grouped = {
            "claims": [],
            "claim_reports": [],
            "role_discussions": [],
            "check_claims": [],
            "vote_records": [],
            "vote_intents": [],
            "accusations": [],
            "deaths": [],
            "role_reveals": [],
            "public_night_results": [],
        }
        key_by_type = {
            "role_claim": "claims",
            "role_claim_report": "claim_reports",
            "role_discussion": "role_discussions",
            "check_claim": "check_claims",
            "vote_record": "vote_records",
            "vote_intent": "vote_intents",
            "accusation": "accusations",
            "death": "deaths",
            "role_reveal": "role_reveals",
            "public_night_result": "public_night_results",
        }
        for event in self.hard_events or []:
            key = key_by_type.get(str(event.type or "").strip().lower())
            if not key:
                continue
            grouped[key].append(
                {
                    "type": event.type,
                    "actor": event.actor,
                    "target": event.target,
                    "role": event.role,
                    "result": event.result,
                    "turn": event.turn,
                    "phase": event.phase,
                    "confidence": event.confidence,
                    "evidence_text": event.evidence_text,
                }
            )
        return grouped

    def to_payload(self) -> Dict[str, object]:
        return {
            "version": self.version,
            "boundary": self.boundary,
            "observer": self.observer,
            "players": list(self.players or []),
            "turn": self.turn,
            "phase": self.phase,
            "alive_players": list(self.alive_players or []),
            "hard_events": [asdict(event) for event in self.hard_events or []],
            "facts": self.facts(),
            "relation_edges": [asdict(edge) for edge in self.relation_edges or []],
            "stats": dict(self.stats or {}),
        }
