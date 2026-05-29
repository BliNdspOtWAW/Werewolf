from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class RelationEdge:
    relation_type: str
    source: str
    target: str
    subtype: Optional[str] = None
    turn: int = 0
    confidence: float = 0.8
    visibility: str = "public"
    evidence_text: str = ""
    meta: Dict[str, object] = field(default_factory=dict)


@dataclass
class RelationalReport:
    version: str
    source_boundary: str
    observer: str
    players: List[str]
    edges: List[RelationEdge] = field(default_factory=list)
    coordination_signals: List[Dict[str, object]] = field(default_factory=list)
    notes: str = ""
    stats: Dict[str, object] = field(default_factory=dict)

    def to_legacy_relation_summary(self) -> Dict[str, object]:
        grouped = {
            "positives": [],
            "negatives": [],
            "supports": [],
            "opposes": [],
            "suspects": [],
            "defends": [],
            "follows": [],
            "coordination_signals": list(self.coordination_signals or []),
            "notes": self.notes or "",
        }

        for edge in self.edges or []:
            entry = {
                "source": edge.source,
                "target": edge.target,
                "content": edge.evidence_text or edge.meta.get("content", ""),
                "turn": int(edge.turn or 0),
                "confidence": float(edge.confidence or 0.0),
                "subtype": edge.subtype,
            }
            rt = str(edge.relation_type or "").strip().lower()
            subtype = str(edge.subtype or "").strip().lower()
            if rt == "positive":
                grouped["positives"].append(entry)
                if subtype == "defend":
                    grouped["defends"].append(entry)
                else:
                    grouped["supports"].append(entry)
            elif rt == "negative":
                grouped["negatives"].append(entry)
                if subtype == "oppose":
                    grouped["opposes"].append(entry)
                else:
                    grouped["suspects"].append(entry)
            elif rt == "support":
                grouped["supports"].append(entry)
            elif rt == "oppose":
                grouped["opposes"].append(entry)
            elif rt == "suspect":
                grouped["suspects"].append(entry)
            elif rt == "defend":
                grouped["defends"].append(entry)
            elif rt == "follow":
                grouped["follows"].append(entry)

        return grouped

    def find_edges(self, relation_type: Optional[str] = None) -> List[RelationEdge]:
        if relation_type is None:
            return list(self.edges or [])
        needle = str(relation_type).strip().lower()
        return [edge for edge in (self.edges or []) if str(edge.relation_type).strip().lower() == needle]
