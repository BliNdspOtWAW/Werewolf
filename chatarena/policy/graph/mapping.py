from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..events import EventSummary, StructuredEventBatch
from .social_event import SocialEvent


SUPPORTED_EVENT_TYPES = {
    "support",
    "working_trust",
    "attack",
    "vote",
    "claim_role",
    "check_good",
    "check_bad",
}
UNSUPPORTED_EVENT_TYPES = ["flip_good", "flip_bad"]


@dataclass
class GraphEventMappingResult:
    events: List[SocialEvent]
    event_stats: Dict[str, object]
    unsupported_event_types: List[str]


class GraphEventSource(ABC):
    @abstractmethod
    def get_players(self) -> List[str]:
        raise NotImplementedError

    @abstractmethod
    def get_event_payload(self) -> Dict[str, object]:
        raise NotImplementedError


class StructuredEventBatchSource(GraphEventSource):
    def __init__(self, event_batch: StructuredEventBatch):
        self.event_batch = event_batch

    def get_players(self) -> List[str]:
        return list(self.event_batch.players or [])

    def get_event_payload(self) -> Dict[str, object]:
        return {
            "event_batch": self.event_batch,
            "source_boundary": self.event_batch.boundary,
        }


class EventSummarySource(GraphEventSource):
    def __init__(self, event_summary: EventSummary):
        self.event_summary = event_summary

    def get_players(self) -> List[str]:
        return list(getattr(self.event_summary, "players", []) or [])

    def get_event_payload(self) -> Dict[str, object]:
        return {
            "event_summary": self.event_summary,
            "source_boundary": getattr(self.event_summary, "boundary", "public_event_summary_v1"),
        }


class BeliefStateBridgeEventSource(GraphEventSource):
    """
    Legacy bridge boundary.

    Hard events now come from EventSummarySource. This adapter deliberately no
    longer exposes extracted_events/public_facts/private_facts, so stale belief
    summaries and private facts cannot leak into graph projection.
    """

    def __init__(self, belief_state):
        self.belief_state = belief_state

    @staticmethod
    def _normalize_player(value) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def get_players(self) -> List[str]:
        players = list(getattr(self.belief_state, "players", []) or [])
        agent_name = self._normalize_player(getattr(self.belief_state, "agent_name", ""))
        if agent_name and agent_name not in players:
            players.append(agent_name)
        return players

    def get_event_payload(self) -> Dict[str, object]:
        return {
            "agent_name": getattr(self.belief_state, "agent_name", ""),
            "source_boundary": "belief_state_bridge_deprecated_v1",
        }


class BeliefRelationalReportSource(GraphEventSource):
    """
    Belief-internal relational layer source.

    This is the preferred soft-relations input for graph projection.
    It intentionally does not bundle extracted_events/public_facts/private_facts;
    hard events must come from the standard StructuredEventBatch layer.
    """

    def __init__(self, belief_state):
        self.belief_state = belief_state

    @staticmethod
    def _normalize_player(value) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def get_players(self) -> List[str]:
        players = list(getattr(self.belief_state, "players", []) or [])
        agent_name = self._normalize_player(getattr(self.belief_state, "agent_name", ""))
        if agent_name and agent_name not in players:
            players.append(agent_name)
        return players

    def get_event_payload(self) -> Dict[str, object]:
        report = getattr(self.belief_state, "relational_report", None)
        boundary = getattr(report, "source_boundary", None) if report is not None else None
        return {
            "relational_report": report,
            "source_boundary": boundary or "belief_relational_layer_v1",
        }


class GraphEventMapper:
    def map(self, event_source: GraphEventSource) -> GraphEventMappingResult:
        payload = event_source.get_event_payload()
        roster = self._build_player_roster(event_source.get_players())
        events: List[SocialEvent] = []
        event_counts = Counter()

        def add_event(event: Optional[SocialEvent]):
            if event is None or event.type not in SUPPORTED_EVENT_TYPES:
                return
            events.append(event)
            event_counts[event.type] += 1

        event_batch = payload.get("event_batch")
        if event_batch is not None:
            for event in self._map_structured_event_batch(event_batch, roster):
                add_event(event)

        event_summary = payload.get("event_summary")
        if event_summary is not None:
            for event in self._map_event_summary(event_summary, roster):
                add_event(event)

        for event in self._map_relational_report(payload.get("relational_report"), roster):
            add_event(event)
        for event in self._map_relation_summary(payload.get("relation_summary", {}), roster):
            add_event(event)
        for event in self._map_extracted_events(payload.get("extracted_events", {}), roster):
            add_event(event)
        for event in self._map_public_facts(payload.get("public_facts", {}), roster):
            add_event(event)
        for event in self._map_private_facts(
            payload.get("private_facts", {}),
            roster,
            agent_name=payload.get("agent_name"),
        ):
            add_event(event)

        deduped = self._dedupe_events(events)
        event_stats = {
            "source_boundary": payload.get("source_boundary", "unknown"),
            "input_players": list(event_source.get_players()),
            "event_count": len(deduped),
            "event_type_counts": dict(Counter(event.type for event in deduped)),
            "unsupported_event_types": list(UNSUPPORTED_EVENT_TYPES),
        }
        return GraphEventMappingResult(
            events=deduped,
            event_stats=event_stats,
            unsupported_event_types=list(UNSUPPORTED_EVENT_TYPES),
        )

    def _map_event_summary(self, event_summary: EventSummary, roster: Dict[str, str]) -> List[SocialEvent]:
        events: List[SocialEvent] = []

        for event in getattr(event_summary, "hard_events", []) or []:
            event_type = str(getattr(event, "type", "") or "").strip().lower()
            actor = getattr(event, "actor", None)
            target = getattr(event, "target", None)
            confidence = float(getattr(event, "confidence", 1.0) or 1.0)
            turn = getattr(event, "turn", 0)
            visibility = getattr(event, "visibility", "public")

            if event_type == "role_claim":
                source = self._canonical_player(actor, roster)
                role_name = str(getattr(event, "role", "") or "").strip().lower()
                if source and role_name:
                    events.append(
                        SocialEvent(
                            type="claim_role",
                            source=source,
                            target=None,
                            confidence=confidence,
                            meta={
                                "role": role_name,
                                "turn": turn,
                                "visibility": visibility,
                                "source": "event_summary",
                                "source_event": event_type,
                            },
                        )
                    )
            elif event_type == "check_claim":
                result = str(getattr(event, "result", "") or "").strip().lower()
                mapped_type = "check_bad" if result == "werewolf" else "check_good" if result == "not_werewolf" else ""
                if mapped_type:
                    mapped = self._social_event(
                        mapped_type,
                        actor,
                        target,
                        roster,
                        confidence,
                        source_event=event_type,
                        turn=turn,
                        visibility=visibility,
                    )
                    if mapped:
                        events.append(mapped)
            elif event_type in {"vote_record", "vote_intent"}:
                mapped = self._social_event(
                    "vote",
                    actor,
                    target,
                    roster,
                    confidence,
                    source_event=event_type,
                    turn=turn,
                    visibility=visibility,
                )
                if mapped:
                    events.append(mapped)
            elif event_type == "accusation":
                mapped = self._social_event(
                    "attack",
                    actor,
                    target,
                    roster,
                    confidence,
                    source_event=event_type,
                    turn=turn,
                    visibility=visibility,
                )
                if mapped:
                    events.append(mapped)

        for edge in getattr(event_summary, "relation_edges", []) or []:
            relation_type = str(getattr(edge, "relation_type", "") or "").strip().lower()
            if relation_type in {"positive", "support", "defend"}:
                mapped_type = "support"
            elif relation_type == "follow":
                mapped_type = "working_trust"
            elif relation_type in {"negative", "oppose", "suspect", "pressure"}:
                mapped_type = "attack"
            else:
                continue
            subtype = str(getattr(edge, "subtype", "") or "").strip().lower() or None
            mapped = self._social_event(
                mapped_type,
                getattr(edge, "source", None),
                getattr(edge, "target", None),
                roster,
                float(getattr(edge, "confidence", 0.8) or 0.8),
                relation=relation_type,
                subtype=subtype,
                turn=getattr(edge, "turn", None),
                source_field="event_summary.relation_edges",
            )
            if mapped:
                events.append(mapped)

        return events

    def merge_backfill(
        self,
        primary: GraphEventMappingResult,
        fallback: GraphEventMappingResult,
        allowed_event_types: Optional[Set[str]] = None,
    ) -> GraphEventMappingResult:
        allowed = set(allowed_event_types or SUPPORTED_EVENT_TYPES)
        merged_events = list(primary.events)
        seen = {self._merge_key(event) for event in primary.events}
        backfilled = 0

        for event in fallback.events:
            if event.type not in allowed:
                continue
            key = self._merge_key(event)
            if key in seen:
                continue
            seen.add(key)
            merged_events.append(event)
            backfilled += 1

        merged_stats = dict(primary.event_stats or {})
        merged_stats["source_boundary"] = (
            f"{primary.event_stats.get('source_boundary', 'unknown')}+bridge_backfill_v1"
        )
        merged_stats["event_count"] = len(merged_events)
        merged_stats["event_type_counts"] = dict(Counter(event.type for event in merged_events))
        merged_stats["bridge_backfill_event_count"] = backfilled
        merged_stats["bridge_backfill_event_types"] = sorted(allowed)
        return GraphEventMappingResult(
            events=merged_events,
            event_stats=merged_stats,
            unsupported_event_types=list(primary.unsupported_event_types or []),
        )

    @staticmethod
    def _normalize_player(value) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @staticmethod
    def _player_key(value) -> Optional[str]:
        text = GraphEventMapper._normalize_player(value)
        if text is None:
            return None
        return "".join(ch.lower() for ch in text if ch.isalnum())

    def _build_player_roster(self, players: Iterable[str]) -> Dict[str, str]:
        roster = {}
        for player in players or []:
            key = self._player_key(player)
            if key:
                roster[key] = str(player)
        return roster

    def _canonical_player(self, value, roster: Dict[str, str]) -> Optional[str]:
        normalized = self._normalize_player(value)
        if normalized is None:
            return None
        return roster.get(self._player_key(normalized))

    def _iter_targets(self, value) -> Iterable[str]:
        if value is None:
            return []
        if isinstance(value, (list, tuple, set)):
            out = []
            for item in value:
                normalized = self._normalize_player(item)
                if normalized:
                    out.append(normalized)
            return out
        text = str(value)
        if "/" in text:
            return [token.strip() for token in text.split("/") if token.strip()]
        normalized = self._normalize_player(text)
        return [normalized] if normalized else []

    def _social_event(
        self,
        event_type: str,
        source,
        target,
        roster: Dict[str, str],
        confidence: float = 1.0,
        **meta,
    ) -> Optional[SocialEvent]:
        source_name = self._canonical_player(source, roster)
        target_name = self._canonical_player(target, roster)
        if source_name is None or target_name is None or source_name == target_name:
            return None
        return SocialEvent(type=event_type, source=source_name, target=target_name, confidence=confidence, meta=meta)

    def _map_structured_event_batch(
        self,
        event_batch: StructuredEventBatch,
        roster: Dict[str, str],
    ) -> List[SocialEvent]:
        events: List[SocialEvent] = []
        for event in event_batch.events or []:
            structured_type = str(getattr(event, "type", "") or "").strip().lower()
            actor = getattr(event, "actor", None)
            target = getattr(event, "target", None)
            confidence = float(getattr(event, "confidence", 1.0) or 1.0)
            payload = dict(getattr(event, "payload", {}) or {})
            turn = getattr(event, "turn", 0)
            visibility = getattr(event, "visibility", "public")

            if structured_type == "speech_support":
                mapped = self._social_event(
                    "support",
                    actor,
                    target,
                    roster,
                    confidence,
                    source_event=structured_type,
                    turn=turn,
                    visibility=visibility,
                )
                if mapped:
                    events.append(mapped)
            elif structured_type == "speech_working_trust":
                mapped = self._social_event(
                    "working_trust",
                    actor,
                    target,
                    roster,
                    confidence,
                    source_event=structured_type,
                    turn=turn,
                    visibility=visibility,
                )
                if mapped:
                    events.append(mapped)
            elif structured_type in {"speech_attack", "night_kill_intent"}:
                mapped = self._social_event(
                    "attack",
                    actor,
                    target,
                    roster,
                    confidence,
                    source_event=structured_type,
                    turn=turn,
                    visibility=visibility,
                )
                if mapped:
                    events.append(mapped)
            elif structured_type in {"speech_vote_intent", "public_vote_record"}:
                mapped = self._social_event(
                    "vote",
                    actor,
                    target,
                    roster,
                    confidence,
                    source_event=structured_type,
                    turn=turn,
                    visibility=visibility,
                )
                if mapped:
                    events.append(mapped)
            elif structured_type == "speech_claim_role":
                source = self._canonical_player(actor, roster)
                role_name = str(payload.get("role", "") or "").strip().lower()
                if source and role_name:
                    events.append(
                        SocialEvent(
                            type="claim_role",
                            source=source,
                            target=None,
                            confidence=confidence,
                            meta={
                                "role": role_name,
                                "turn": turn,
                                "visibility": visibility,
                                "source": "structured_event_batch",
                                "source_event": structured_type,
                            },
                        )
                    )
            elif structured_type == "private_seer_result":
                result = str(payload.get("result", "") or "").strip().lower()
                source = event_batch.observer
                if result == "werewolf":
                    mapped = self._social_event(
                        "check_bad",
                        source,
                        target,
                        roster,
                        confidence,
                        source_event=structured_type,
                        turn=turn,
                        visibility=visibility,
                    )
                    if mapped:
                        events.append(mapped)
                elif result == "not_werewolf":
                    mapped = self._social_event(
                        "check_good",
                        source,
                        target,
                        roster,
                        confidence,
                        source_event=structured_type,
                        turn=turn,
                        visibility=visibility,
                    )
                    if mapped:
                        events.append(mapped)
        return events

    def _map_relational_report(self, report, roster: Dict[str, str]) -> List[SocialEvent]:
        """
        Map belief relational layer structured edges into SocialEvents.

        RelationEdge types (expected):
        - positive, support, defend -> support
        - follow -> working_trust
        - negative, oppose, suspect, pressure -> attack
        """
        if report is None:
            return []

        edges = None
        if isinstance(report, dict):
            edges = report.get("edges")
        else:
            edges = getattr(report, "edges", None)
        if not edges or not isinstance(edges, list):
            return []

        events: List[SocialEvent] = []
        for edge in edges:
            if edge is None:
                continue
            if isinstance(edge, dict):
                relation_type = str(edge.get("relation_type", "") or "").strip().lower()
                source = edge.get("source")
                target = edge.get("target")
                confidence = float(edge.get("confidence", 0.8) or 0.8)
                turn = edge.get("turn")
            else:
                relation_type = str(getattr(edge, "relation_type", "") or "").strip().lower()
                source = getattr(edge, "source", None)
                target = getattr(edge, "target", None)
                confidence = float(getattr(edge, "confidence", 0.8) or 0.8)
                turn = getattr(edge, "turn", None)

            if relation_type in {"positive", "support", "defend"}:
                mapped_type = "support"
            elif relation_type in {"follow"}:
                mapped_type = "working_trust"
            elif relation_type in {"negative", "oppose", "suspect", "pressure"}:
                mapped_type = "attack"
            else:
                continue

            event = self._social_event(
                mapped_type,
                source,
                target,
                roster,
                confidence,
                relation=relation_type,
                turn=turn,
                source_field="relational_report.edges",
            )
            if event:
                events.append(event)
        return events

    def _map_relation_summary(self, relation_summary: Dict[str, object], roster: Dict[str, str]) -> List[SocialEvent]:
        events: List[SocialEvent] = []
        support_keys = ("positives", "supports", "defends")
        attack_keys = ("negatives", "opposes", "suspects")

        for key in support_keys:
            for entry in relation_summary.get(key, []) or []:
                source = entry.get("source")
                for target in self._iter_targets(entry.get("target")):
                    event = self._social_event("support", source, target, roster, 1.0, relation=key, turn=entry.get("turn"))
                    if event:
                        events.append(event)

        for entry in relation_summary.get("follows", []) or []:
            source = entry.get("source")
            for target in self._iter_targets(entry.get("target")):
                event = self._social_event("working_trust", source, target, roster, 1.0, relation="follows", turn=entry.get("turn"))
                if event:
                    events.append(event)

        for key in attack_keys:
            for entry in relation_summary.get(key, []) or []:
                source = entry.get("source")
                for target in self._iter_targets(entry.get("target")):
                    event = self._social_event("attack", source, target, roster, 1.0, relation=key, turn=entry.get("turn"))
                    if event:
                        events.append(event)

        return events

    def _map_extracted_events(self, extracted_events: Dict[str, object], roster: Dict[str, str]) -> List[SocialEvent]:
        events: List[SocialEvent] = []

        for entry in extracted_events.get("votes", []) or []:
            source = entry.get("actor")
            for target in self._iter_targets(entry.get("target")):
                event = self._social_event("vote", source, target, roster, 1.0, turn=entry.get("turn"))
                if event:
                    events.append(event)

        for entry in extracted_events.get("claims", []) or []:
            source = self._canonical_player(entry.get("claimer"), roster)
            claimed_role = str(entry.get("claimed_role", "") or "").strip().lower()
            if source and claimed_role:
                events.append(
                    SocialEvent(
                        type="claim_role",
                        source=source,
                        target=None,
                        confidence=1.0,
                        meta={"role": claimed_role, "turn": entry.get("turn"), "source": "extracted_events.claims"},
                    )
                )
            content = str(entry.get("content", "") or "").lower()
            for target in self._iter_targets(entry.get("content")):
                if any(phrase in content for phrase in ["not a werewolf", "golden clear", "iron good", "checked good"]):
                    event = self._social_event(
                        "check_good", source, target, roster, 1.0, turn=entry.get("turn"), source_field="claim_content"
                    )
                    if event:
                        events.append(event)
                elif any(phrase in content for phrase in ["is a werewolf", "checked bad"]):
                    event = self._social_event(
                        "check_bad", source, target, roster, 1.0, turn=entry.get("turn"), source_field="claim_content"
                    )
                    if event:
                        events.append(event)

        for entry in extracted_events.get("accusations", []) or []:
            source = entry.get("actor")
            for target in self._iter_targets(entry.get("target")):
                event = self._social_event(
                    "attack",
                    source,
                    target,
                    roster,
                    1.0,
                    label=entry.get("label"),
                    turn=entry.get("turn"),
                    source_field="accusations",
                )
                if event:
                    events.append(event)

        return events

    def _map_public_facts(self, public_facts: Dict[str, object], roster: Dict[str, str]) -> List[SocialEvent]:
        events: List[SocialEvent] = []

        for entry in public_facts.get("public_claims", []) or []:
            source = self._canonical_player(entry.get("player"), roster)
            claimed_role = str(entry.get("claimed_role", "") or "").strip().lower()
            if source and claimed_role:
                events.append(
                    SocialEvent(
                        type="claim_role",
                        source=source,
                        target=None,
                        confidence=0.8,
                        meta={"role": claimed_role, "turn": entry.get("turn"), "source": "public_facts.public_claims"},
                    )
                )

        return events

    def _map_private_facts(
        self,
        private_facts: Dict[str, object],
        roster: Dict[str, str],
        agent_name: Optional[str] = None,
    ) -> List[SocialEvent]:
        events: List[SocialEvent] = []

        for target, result in (private_facts.get("confirmed_seer_results", {}) or {}).items():
            source = private_facts.get("self_role")
            if str(source) != "seer":
                continue
            source_name = self._canonical_player(agent_name, roster)
            if source_name is None:
                continue
            target_name = self._canonical_player(target, roster)
            if target_name is None:
                continue
            if result == "werewolf":
                events.append(
                    SocialEvent(
                        type="check_bad",
                        source=source_name,
                        target=target_name,
                        confidence=1.0,
                        meta={"source": "private_facts.confirmed_seer_results"},
                    )
                )
            elif result == "not_werewolf":
                events.append(
                    SocialEvent(
                        type="check_good",
                        source=source_name,
                        target=target_name,
                        confidence=1.0,
                        meta={"source": "private_facts.confirmed_seer_results"},
                    )
                )

        return events

    @staticmethod
    def _dedupe_events(events: Sequence[SocialEvent]) -> List[SocialEvent]:
        deduped: List[SocialEvent] = []
        seen = set()
        for event in events:
            key = GraphEventMapper._merge_key(event)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(event)
        return deduped

    @staticmethod
    def _merge_key(event: SocialEvent):
        role_name = None
        if event.type == "claim_role":
            role_name = str((event.meta or {}).get("role", "") or "").strip().lower()
        return (
            event.type,
            event.source,
            event.target,
            role_name,
        )
