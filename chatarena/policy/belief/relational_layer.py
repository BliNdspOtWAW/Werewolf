from __future__ import annotations

import json
import re
from collections import Counter
from typing import Dict, List, Optional

from ...prompts import build_relation_summary_system_prompt, build_relation_summary_user_prompt
from .relational_schema import RelationEdge, RelationalReport


class RelationalAnalysisLayer:
    """
    Belief-internal shared relational layer.

    Produces a structured RelationalReport for soft public stance relations
    (positive/negative/follow).
    This is not a conclusion layer and must not output identity verdicts or action recommendations.
    """

    def __init__(self, belief_state):
        self.belief_state = belief_state

    @staticmethod
    def _extract_json_block(text: str) -> dict:
        if not text:
            return {}
        text = text.strip()
        try:
            return json.loads(text)
        except Exception:
            pass
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except Exception:
            return {}

    @staticmethod
    def _normalize_player(value) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def analyze(self, backend, global_prompt: str, turn, day_night: str, role: str) -> RelationalReport:
        bs = self.belief_state
        chat_history = bs.build_chat_history()

        if chat_history == "(No messages yet.)":
            return RelationalReport(
                version="belief_relational_layer_v1",
                source_boundary="belief_relational_layer_v1",
                observer=str(getattr(bs, "agent_name", "") or ""),
                players=[str(p) for p in (getattr(bs, "players", []) or [])],
                edges=[],
                coordination_signals=[],
                notes="no public history",
                stats={"edge_count": 0, "edge_type_counts": {}},
            )

        conn_method = getattr(bs.arg, "use_api_server", 0) if bs.arg else 0
        system_msg = build_relation_summary_system_prompt(global_prompt, bs.role_desc)
        user_msg = build_relation_summary_user_prompt(chat_history, turn, day_night, role)
        response = backend._get_response([system_msg, user_msg], conn_method, max_tokens=450, T=0.1)
        parsed = self._extract_json_block(response)
        if not isinstance(parsed, dict):
            parsed = {}

        edges: List[RelationEdge] = []
        edges.extend(self._edges_from_entries("positive", parsed.get("supports", []), turn_hint=turn, subtype="support"))
        edges.extend(self._edges_from_entries("negative", parsed.get("opposes", []), turn_hint=turn, subtype="oppose"))
        edges.extend(self._edges_from_entries("negative", parsed.get("suspects", []), turn_hint=turn, subtype="suspect"))
        edges.extend(self._edges_from_entries("positive", parsed.get("defends", []), turn_hint=turn, subtype="defend"))
        edges.extend(self._edges_from_entries("follow", parsed.get("follows", []), turn_hint=turn, subtype="follow"))

        deduped = self._dedupe_edges(edges)
        # Enforce a hard invariant for downstream graph projection:
        # for the same (source,target,turn), do not emit both positive and negative relations.
        # This keeps the relational layer output stable and prevents contradictory soft edges.
        deduped = self._resolve_mutual_exclusion(deduped)
        stats = {
            "edge_count": len(deduped),
            "edge_type_counts": dict(Counter(edge.relation_type for edge in deduped)),
        }

        return RelationalReport(
            version="belief_relational_layer_v1",
            source_boundary="belief_relational_layer_v1",
            observer=str(getattr(bs, "agent_name", "") or ""),
            players=[str(p) for p in (getattr(bs, "players", []) or [])],
            edges=deduped,
            coordination_signals=list(parsed.get("coordination_signals", []) or []),
            notes=str(parsed.get("notes", "") or ""),
            stats=stats,
        )

    def _edges_from_entries(self, relation_type: str, entries, turn_hint=0, subtype: Optional[str] = None) -> List[RelationEdge]:
        out: List[RelationEdge] = []
        if not entries:
            return out
        if not isinstance(entries, list):
            return out
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            source = self._normalize_player(entry.get("source"))
            target = self._normalize_player(entry.get("target"))
            if not source or not target or source == target:
                continue
            out.append(
                RelationEdge(
                    relation_type=str(relation_type),
                    source=source,
                    target=target,
                    subtype=subtype,
                    turn=int(entry.get("turn", turn_hint) or 0),
                    confidence=float(entry.get("confidence", 0.8) or 0.8),
                    visibility=str(entry.get("visibility", "public") or "public"),
                    evidence_text=str(entry.get("content", "") or "")[:240],
                    meta={"source": "belief_relation_llm", "raw_entry": entry},
                )
            )
        return out

    @staticmethod
    def _dedupe_edges(edges: List[RelationEdge]) -> List[RelationEdge]:
        deduped: List[RelationEdge] = []
        seen = set()
        for edge in edges or []:
            key = (edge.relation_type, edge.source, edge.target, int(edge.turn or 0))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(edge)
        return deduped

    @staticmethod
    def _resolve_mutual_exclusion(edges: List[RelationEdge]) -> List[RelationEdge]:
        """
        Resolve mutually-exclusive relations per (source, target, turn).

        Policy:
        - If any negative edge exists, keep only the strongest negative edge
          and drop positive/trust edges for that key.
        - Otherwise, keep the strongest positive edge and (independently)
          keep the strongest trust edge (follow). This allows support + follow together.
        """
        if not edges:
            return []

        NEG = {"negative", "oppose", "suspect"}
        POS = {"positive", "support", "defend"}
        TRUST = {"follow"}

        by_key: Dict[tuple, List[RelationEdge]] = {}
        for edge in edges:
            key = (edge.source, edge.target, int(edge.turn or 0))
            by_key.setdefault(key, []).append(edge)

        resolved: List[RelationEdge] = []

        def pick_best(candidates: List[RelationEdge]) -> Optional[RelationEdge]:
            if not candidates:
                return None
            # Deterministic: higher confidence first, then prefer negative, then stable by relation_type.
            def score(e: RelationEdge):
                rt = str(e.relation_type or "").strip().lower()
                prefer_neg = 1 if rt in NEG else 0
                return (float(e.confidence or 0.0), prefer_neg, rt)

            return sorted(candidates, key=score, reverse=True)[0]

        for _key, items in by_key.items():
            negs = [e for e in items if str(e.relation_type).strip().lower() in NEG]
            poss = [e for e in items if str(e.relation_type).strip().lower() in POS]
            trusts = [e for e in items if str(e.relation_type).strip().lower() in TRUST]
            others = [
                e
                for e in items
                if str(e.relation_type).strip().lower() not in (NEG | POS | TRUST)
            ]

            if negs:
                best = pick_best(negs)
                if best:
                    resolved.append(best)
                # Drop poss/trusts for this key to avoid contradictions.
                # Keep "others" in case future relation types are added.
                resolved.extend(others)
                continue

            best_pos = pick_best(poss)
            if best_pos:
                resolved.append(best_pos)
            best_trust = pick_best(trusts)
            if best_trust:
                resolved.append(best_trust)
            resolved.extend(others)

        # Keep stable ordering for debugging/logging.
        resolved.sort(key=lambda e: (int(e.turn or 0), str(e.source), str(e.target), str(e.relation_type)))
        return resolved
