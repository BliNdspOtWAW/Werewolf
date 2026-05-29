from __future__ import annotations

import json
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

from ...message import Message
from .schema import EventSummary, PublicEvent, PublicRelationEdge, StructuredEvent, StructuredEventBatch


class EventSummaryExtractor:
    """
    Build the shared public event summary consumed by belief and graph.

    This extractor is intentionally public-only and deterministic-first. It
    prefers missing an ambiguous event over promoting a discussion or private
    fact into a hard public event.
    """

    ROLE_NAMES = "seer|witch|guard|villager|werewolf"
    ALLOWED_EVENT_TYPES = {
        "role_claim",
        "role_claim_report",
        "role_discussion",
        "check_claim",
        "accusation",
        "vote_intent",
        "vote_record",
        "death",
        "role_reveal",
        "public_night_result",
    }
    ALLOWED_RELATION_TYPES = {"positive", "negative", "follow"}
    ALLOWED_ROLES = {"werewolf", "seer", "witch", "guard", "villager", None, ""}
    ALLOWED_RESULTS = {"werewolf", "not_werewolf", "peaceful_night", None, ""}
    SELF_CLAIM_PATTERNS = [
        re.compile(rf"\bi am (?:player\s+\d+,\s*)?(?:the\s+)?({ROLE_NAMES})\b", re.IGNORECASE),
        re.compile(rf"\bi'm (?:the\s+)?({ROLE_NAMES})\b", re.IGNORECASE),
        re.compile(rf"(?:^|[.!?]\s+)as (?:the\s+)?({ROLE_NAMES})\b", re.IGNORECASE),
    ]
    CLAIM_REPORT_PATTERNS = [
        re.compile(rf"\b(player\s+\d+)\s+claimed to be (?:the\s+)?({ROLE_NAMES})\b", re.IGNORECASE),
        re.compile(rf"\b(player\s+\d+)\s+claimed (?:the\s+)?({ROLE_NAMES})\b", re.IGNORECASE),
    ]
    ROLE_DISCUSSION_PATTERNS = [
        re.compile(rf"\b(identity|role)\s+as (?:the\s+)?({ROLE_NAMES})\b", re.IGNORECASE),
        re.compile(rf"\breveal(?:ing)?\s+(?:my\s+)?(?:own\s+)?(?:identity|role)\s+as (?:the\s+)?({ROLE_NAMES})\b", re.IGNORECASE),
    ]
    CHECK_VERB_PATTERNS = [
        re.compile(r"\b(?:checked|verified|inspected)\s+(player\s+\d+)\b", re.IGNORECASE),
    ]
    CHECK_BAD_PATTERNS = [
        re.compile(r"\b(player\s+\d+)\s+is\s+a\s+werewolf\b", re.IGNORECASE),
        re.compile(r"\b(player\s+\d+)\s+is\s+werewolf\b", re.IGNORECASE),
        re.compile(r"\b(player\s+\d+)\s+(?:checked|is)\s+bad\b", re.IGNORECASE),
    ]
    CHECK_GOOD_PATTERNS = [
        re.compile(r"\b(player\s+\d+)\s+is\s+not\s+a\s+werewolf\b", re.IGNORECASE),
        re.compile(r"\b(player\s+\d+)\s+(?:checked|is)\s+good\b", re.IGNORECASE),
    ]
    ACCUSATION_PATTERNS = [
        re.compile(r"\bi suspect\s+(player\s+\d+)\b", re.IGNORECASE),
        re.compile(r"\bsuspect\s+(player\s+\d+)\b", re.IGNORECASE),
        re.compile(r"\bi think\s+(player\s+\d+)\s+is\s+(?:a\s+)?(?:werewolf|wolf|suspicious)\b", re.IGNORECASE),
        re.compile(r"\b(player\s+\d+)\s+is\s+suspicious\b", re.IGNORECASE),
        re.compile(r"\baccuse\s+(player\s+\d+)\b", re.IGNORECASE),
    ]
    VOTE_INTENT_PATTERNS = [
        re.compile(r"\bi vote to kill\s+(player\s+\d+|pass)\b", re.IGNORECASE),
        re.compile(r"\bi vote for\s+(player\s+\d+|pass)\b", re.IGNORECASE),
        re.compile(r"\bvote to kill\s+(player\s+\d+|pass)\b", re.IGNORECASE),
    ]
    RELATION_PATTERNS = {
        ("positive", "trust"): [
            re.compile(r"\bi trust\s+(player\s+\d+)\b", re.IGNORECASE),
        ],
        ("positive", "support"): [
            re.compile(r"\bi support\s+(player\s+\d+)\b", re.IGNORECASE),
        ],
        ("positive", "agree"): [
            re.compile(r"\bi agree with\s+(player\s+\d+)\b", re.IGNORECASE),
        ],
        ("positive", "defend"): [
            re.compile(r"\bi defend\s+(player\s+\d+)\b", re.IGNORECASE),
        ],
        ("follow", "follow"): [
            re.compile(r"\bi follow\s+(player\s+\d+)\b", re.IGNORECASE),
            re.compile(r"\bi will follow\s+(player\s+\d+)\b", re.IGNORECASE),
            re.compile(r"\bi'?ll follow\s+(player\s+\d+)\b", re.IGNORECASE),
            re.compile(r"\bgo with\s+(player\s+\d+)\b", re.IGNORECASE),
            re.compile(r"\bsame as\s+(player\s+\d+)\b", re.IGNORECASE),
        ],
        ("negative", "suspect"): ACCUSATION_PATTERNS,
        ("negative", "oppose"): [
            re.compile(r"\bi oppose\s+(player\s+\d+)\b", re.IGNORECASE),
        ],
        ("negative", "pressure"): [
            re.compile(r"\bpressure\s+(player\s+\d+)\b", re.IGNORECASE),
        ],
    }
    WITHHOLDING_WORDS = ("won't reveal", "will not reveal", "not reveal", "avoid revealing", "premature", "hide")

    def build(
        self,
        observer: str,
        players: Iterable[str],
        observation: List[Message],
        turn: int = 0,
        phase: str = "",
        alive_players: Optional[Iterable[str]] = None,
        backend=None,
        use_llm: bool = False,
        conn_method: int = 0,
    ) -> EventSummary:
        normalized_players = self._normalize_players(observer, list(players or []) + self._players_mentioned_in_public(observation))
        roster = self._build_player_roster(normalized_players)
        hard_events: List[PublicEvent] = []
        relation_edges: List[PublicRelationEdge] = []
        summary_phase = self._resolve_public_summary_phase(observation, phase)

        for idx, message in enumerate(observation or []):
            if getattr(message, "visible_to", None) != "all":
                continue
            content = self._message_content(message)
            event_phase = self._infer_public_visible_phase(message, content, summary_phase or phase)
            if message.agent_name == "Moderator":
                hard_events.extend(self._moderator_events(message, content, idx, roster, event_phase))
                continue
            hard_events.extend(self._player_hard_events(message, content, idx, roster, event_phase))
            relation_edges.extend(self._player_relation_edges(message, content, idx, roster, event_phase))

        llm_stats = {
            "enabled": bool(use_llm and backend is not None),
            "candidate_hard_event_count": 0,
            "candidate_relation_edge_count": 0,
            "accepted_hard_event_count": 0,
            "accepted_relation_edge_count": 0,
            "rejected_hard_event_count": 0,
            "rejected_relation_edge_count": 0,
            "error": "",
        }
        if use_llm and backend is not None:
            try:
                llm_hard, llm_edges, rejected_hard, rejected_edges = self._llm_event_candidates(
                    backend=backend,
                    conn_method=conn_method,
                    observer=observer,
                    players=normalized_players,
                    observation=observation,
                    roster=roster,
                    phase=summary_phase or phase,
                )
                hard_events.extend(llm_hard)
                relation_edges.extend(llm_edges)
                llm_stats.update(
                    {
                        "candidate_hard_event_count": len(llm_hard) + len(rejected_hard),
                        "candidate_relation_edge_count": len(llm_edges) + len(rejected_edges),
                        "accepted_hard_event_count": len(llm_hard),
                        "accepted_relation_edge_count": len(llm_edges),
                        "rejected_hard_event_count": len(rejected_hard),
                        "rejected_relation_edge_count": len(rejected_edges),
                        "rejected_hard_event_reasons": dict(Counter(item.get("reason") for item in rejected_hard)),
                        "rejected_relation_edge_reasons": dict(Counter(item.get("reason") for item in rejected_edges)),
                    }
                )
            except Exception as exc:
                llm_stats["error"] = str(exc)[:180]

        hard_events = self._dedupe_events(hard_events)
        relation_edges = self._dedupe_edges(relation_edges)
        hard_counts = Counter(event.type for event in hard_events)
        relation_counts = Counter(edge.relation_type for edge in relation_edges)
        return EventSummary(
            version="event_summary_v1",
            boundary="public_event_summary_v1",
            observer=str(observer or ""),
            players=normalized_players,
            turn=int(turn or 0),
            phase=str(summary_phase or phase or ""),
            alive_players=[p for p in (alive_players or normalized_players) if p != "pass"],
            hard_events=hard_events,
            relation_edges=relation_edges,
            stats={
                "hard_event_count": len(hard_events),
                "relation_edge_count": len(relation_edges),
                "hard_event_type_counts": dict(hard_counts),
                "relation_edge_type_counts": dict(relation_counts),
                "input_message_count": len(observation or []),
                "source_scope": "public_messages_only",
                "llm_semantic_extraction": llm_stats,
            },
        )

    @staticmethod
    def _message_content(message: Message) -> str:
        if isinstance(message.content, (list, tuple)):
            return str(message.content[0])
        return str(message.content)

    def _infer_public_visible_phase(self, message: Message, content: str, default_phase: str) -> str:
        base_phase = str(default_phase or "")
        if getattr(message, "visible_to", None) != "all":
            return base_phase
        lowered = str(content or "").strip().lower()
        if str(getattr(message, "agent_name", "") or "") != "Moderator":
            return base_phase
        if (
            "the sun rose" in lowered
            or "public vote record:" in lowered
            or "died last night!" in lowered
            or "peaceful night" in lowered
            or "no one died" in lowered
            or re.search(r"\bplayer\s+\d+\s+are\s+[a-z]+\.", lowered)
        ):
            return "daytime"
        return base_phase

    def _resolve_public_summary_phase(self, observation: List[Message], default_phase: str) -> str:
        for message in reversed(observation or []):
            if getattr(message, "visible_to", None) != "all":
                continue
            content = self._message_content(message)
            return self._infer_public_visible_phase(message, content, default_phase)
        return str(default_phase or "")

    @staticmethod
    def _normalize_player(value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @classmethod
    def _player_key(cls, value: Optional[str]) -> Optional[str]:
        text = cls._normalize_player(value)
        if text is None:
            return None
        return "".join(ch.lower() for ch in text if ch.isalnum())

    def _normalize_players(self, observer: str, players: Iterable[str]) -> List[str]:
        normalized: List[str] = []
        seen = set()
        for player in [observer] + list(players or []):
            canonical = self._normalize_player(player)
            if canonical is None or canonical == "pass":
                continue
            key = self._player_key(canonical)
            if key in seen:
                continue
            seen.add(key)
            normalized.append(canonical)
        return normalized

    @classmethod
    def _players_mentioned_in_public(cls, observation: List[Message]) -> List[str]:
        players: List[str] = []
        seen = set()
        for message in observation or []:
            if getattr(message, "visible_to", None) != "all":
                continue
            content = cls._message_content(message)
            for raw in re.findall(r"\bPlayer\s+\d+\b", str(content or ""), re.IGNORECASE):
                canonical = "Player " + re.search(r"\d+", raw).group(0)
                key = cls._player_key(canonical)
                if key in seen:
                    continue
                seen.add(key)
                players.append(canonical)
        return players

    def _build_player_roster(self, players: Iterable[str]) -> Dict[str, str]:
        roster = {}
        for player in players or []:
            key = self._player_key(player)
            if key:
                roster[key] = str(player)
        return roster

    def _canonical_player(self, value: Optional[str], roster: Dict[str, str], allow_pass: bool = False) -> Optional[str]:
        text = self._normalize_player(value)
        if text and allow_pass and text.lower() == "pass":
            return "pass"
        key = self._player_key(text)
        return roster.get(key) if key else None

    def _base_event(self, event_type: str, message: Message, content: str, idx: int, phase: str, **kwargs) -> PublicEvent:
        return PublicEvent(
            type=event_type,
            turn=int(getattr(message, "turn", 0) or 0),
            phase=str(phase or ""),
            visibility="public",
            confidence=float(kwargs.pop("confidence", 1.0)),
            evidence_text=str(content or "")[:240],
            source_message_index=idx,
            source_actor=str(getattr(message, "agent_name", "") or ""),
            extraction_method=str(kwargs.pop("extraction_method", "rule")),
            **kwargs,
        )

    def _moderator_events(
        self,
        message: Message,
        content: str,
        idx: int,
        roster: Dict[str, str],
        phase: str,
    ) -> List[PublicEvent]:
        events: List[PublicEvent] = []
        lowered = content.lower()

        if "public vote record:" in lowered:
            records = content.split("Public vote record:", 1)[1]
            for voter, target in re.findall(r"(Player\s+\d+)\s+voted for\s+(Player\s+\d+|pass)", records, re.IGNORECASE):
                voter_name = self._canonical_player(voter, roster)
                target_name = self._canonical_player(target, roster, allow_pass=True)
                if voter_name and target_name:
                    events.append(
                        self._base_event(
                            "vote_record",
                            message,
                            f"{voter_name} voted for {target_name}",
                            idx,
                            phase,
                            actor=voter_name,
                            target=target_name,
                            payload={"source": "moderator_public_vote_record"},
                        )
                    )

        death = re.search(r"\b(Player\s+\d+)\s+died last night!", content, re.IGNORECASE)
        if death:
            target = self._canonical_player(death.group(1), roster)
            if target:
                events.append(
                    self._base_event(
                        "death",
                        message,
                        content,
                        idx,
                        phase,
                        actor="Moderator",
                        target=target,
                        payload={"source": "moderator_death_announcement"},
                    )
                )

        reveal = re.search(r"\b(Player\s+\d+)\s+are\s+([a-z]+)\.", content, re.IGNORECASE)
        if reveal:
            target = self._canonical_player(reveal.group(1), roster)
            role_name = str(reveal.group(2)).strip().lower()
            if target and role_name:
                events.append(
                    self._base_event(
                        "role_reveal",
                        message,
                        content,
                        idx,
                        phase,
                        actor="Moderator",
                        target=target,
                        role=role_name,
                    )
                )

        if "peaceful night" in lowered and "no one died" in lowered:
            events.append(
                self._base_event(
                    "public_night_result",
                    message,
                    content,
                    idx,
                    phase,
                    actor="Moderator",
                    result="peaceful_night",
                )
            )
        return events

    def _player_hard_events(
        self,
        message: Message,
        content: str,
        idx: int,
        roster: Dict[str, str],
        phase: str,
    ) -> List[PublicEvent]:
        actor = self._canonical_player(message.agent_name, roster)
        if actor is None:
            return []
        events: List[PublicEvent] = []

        role_claim = self._extract_self_claim_role(content)
        if role_claim:
            events.append(self._base_event("role_claim", message, content, idx, phase, actor=actor, role=role_claim))

        for target, role_name in self._extract_claim_reports(content, roster):
            events.append(
                self._base_event(
                    "role_claim_report",
                    message,
                    content,
                    idx,
                    phase,
                    actor=actor,
                    target=target,
                    role=role_name,
                )
            )

        discussion_role = self._extract_role_discussion(content)
        if discussion_role:
            events.append(
                self._base_event(
                    "role_discussion",
                    message,
                    content,
                    idx,
                    phase,
                    actor=actor,
                    role=discussion_role,
                    confidence=0.7,
                    payload={"polarity": "withholding" if self._has_withholding_context(content) else "discussion"},
                )
            )

        check_claim = self._extract_check_claim(content, roster)
        if check_claim:
            target, result = check_claim
            events.append(
                self._base_event(
                    "check_claim",
                    message,
                    content,
                    idx,
                    phase,
                    actor=actor,
                    target=target,
                    result=result,
                )
            )

        for target in self._extract_targets(content, self.ACCUSATION_PATTERNS, roster):
            events.append(
                self._base_event(
                    "accusation",
                    message,
                    content,
                    idx,
                    phase,
                    actor=actor,
                    target=target,
                    confidence=0.8,
                )
            )

        for target in self._extract_targets(content, self.VOTE_INTENT_PATTERNS, roster, allow_pass=True):
            events.append(
                self._base_event(
                    "vote_intent",
                    message,
                    content,
                    idx,
                    phase,
                    actor=actor,
                    target=target,
                    confidence=0.8,
                )
            )

        return events

    def _player_relation_edges(
        self,
        message: Message,
        content: str,
        idx: int,
        roster: Dict[str, str],
        phase: str,
    ) -> List[PublicRelationEdge]:
        source = self._canonical_player(message.agent_name, roster)
        if source is None:
            return []
        edges: List[PublicRelationEdge] = []
        for relation_key, patterns in self.RELATION_PATTERNS.items():
            relation_type, subtype = relation_key
            for target in self._extract_targets(content, patterns, roster):
                if target == source:
                    continue
                edges.append(
                    PublicRelationEdge(
                        relation_type=relation_type,
                        source=source,
                        target=target,
                        subtype=subtype,
                        turn=int(getattr(message, "turn", 0) or 0),
                        phase=str(phase or ""),
                        confidence=0.7 if subtype in {"suspect", "pressure"} else 0.8,
                        visibility="public",
                        evidence_text=str(content or "")[:240],
                        extraction_method="rule",
                        meta={"source_message_index": idx, "source_actor": source},
                    )
                )
        return edges

    def _extract_self_claim_role(self, content: str) -> Optional[str]:
        text = str(content or "").strip()
        if not text or self._has_withholding_context(text):
            return None
        for pattern in self.SELF_CLAIM_PATTERNS:
            match = pattern.search(text)
            if match:
                return match.group(1).lower()
        return None

    def _extract_claim_reports(self, content: str, roster: Dict[str, str]) -> List[Tuple[str, str]]:
        reports: List[Tuple[str, str]] = []
        for pattern in self.CLAIM_REPORT_PATTERNS:
            for target_raw, role_raw in pattern.findall(content or ""):
                target = self._canonical_player(target_raw, roster)
                role_name = str(role_raw or "").strip().lower()
                if target and role_name and (target, role_name) not in reports:
                    reports.append((target, role_name))
        return reports

    def _extract_role_discussion(self, content: str) -> Optional[str]:
        for pattern in self.ROLE_DISCUSSION_PATTERNS:
            match = pattern.search(content or "")
            if match:
                return match.group(match.lastindex).lower()
        return None

    def _extract_check_claim(self, content: str, roster: Dict[str, str]) -> Optional[Tuple[str, str]]:
        checked_targets = set(self._extract_targets(content, self.CHECK_VERB_PATTERNS, roster))
        if not checked_targets:
            return None
        for target in checked_targets:
            target_pattern = re.escape(target)
            if re.search(rf"\b{target_pattern}\s+is\s+not\s+a\s+werewolf\b", content, re.IGNORECASE) or re.search(
                rf"\b{target_pattern}\s+(?:checked|is)\s+good\b", content, re.IGNORECASE
            ):
                return target, "not_werewolf"
            if re.search(rf"\b{target_pattern}\s+is\s+(?:a\s+)?werewolf\b", content, re.IGNORECASE) or re.search(
                rf"\b{target_pattern}\s+(?:checked|is)\s+bad\b", content, re.IGNORECASE
            ):
                return target, "werewolf"
        for pattern in self.CHECK_GOOD_PATTERNS:
            for raw in pattern.findall(content or ""):
                target = self._canonical_player(raw, roster)
                if target in checked_targets:
                    return target, "not_werewolf"
        for pattern in self.CHECK_BAD_PATTERNS:
            for raw in pattern.findall(content or ""):
                target = self._canonical_player(raw, roster)
                if target in checked_targets:
                    return target, "werewolf"
        return None

    @staticmethod
    def _extract_json_object(text: str) -> Dict[str, object]:
        if not text:
            return {}
        cleaned = str(text).strip()
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            pass
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
        if fenced:
            try:
                parsed = json.loads(fenced.group(1))
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                pass
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            return {}
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}

    def _llm_event_candidates(
        self,
        backend,
        conn_method: int,
        observer: str,
        players: List[str],
        observation: List[Message],
        roster: Dict[str, str],
        phase: str,
    ) -> Tuple[List[PublicEvent], List[PublicRelationEdge], List[Dict[str, object]], List[Dict[str, object]]]:
        public_messages = []
        for idx, message in enumerate(observation or []):
            if getattr(message, "visible_to", None) != "all":
                continue
            public_messages.append(
                {
                    "index": idx,
                    "turn": int(getattr(message, "turn", 0) or 0),
                    "phase": str(phase or ""),
                    "speaker": str(getattr(message, "agent_name", "") or ""),
                    "visibility": "public",
                    "text": self._message_content(message),
                }
            )
        if not public_messages:
            return [], [], [], []

        messages = self._build_llm_prompt(observer=observer, players=players, public_messages=public_messages)
        raw = backend._get_response(messages, conn_method, max_tokens=900, T=0.0)
        parsed = self._extract_json_object(raw)
        valid_hard, rejected_hard = self._validate_llm_hard_events(
            parsed.get("hard_events", []) if isinstance(parsed, dict) else [],
            public_messages,
            roster,
            phase,
        )
        valid_edges, rejected_edges = self._validate_llm_relation_edges(
            parsed.get("relation_edges", []) if isinstance(parsed, dict) else [],
            public_messages,
            roster,
            phase,
        )
        return valid_hard, valid_edges, rejected_hard, rejected_edges

    @staticmethod
    def _build_llm_prompt(observer: str, players: List[str], public_messages: List[Dict[str, object]]) -> List[Dict[str, str]]:
        system = {
            "role": "system",
            "content": (
                "You are a strict JSON public event tagger for a Werewolf game. "
                "Extract only atomic events directly supported by public message evidence. "
                "Do not infer hidden roles, truthfulness, motives, or private information. "
                "Return exactly one valid JSON object and nothing else."
            ),
        }
        user = {
            "role": "user",
            "content": (
                "Output exactly this JSON shape:\n"
                '{"hard_events":[],"relation_edges":[],"rejected_or_ambiguous":[]}\n\n'
                "Allowed hard event types: role_claim, role_claim_report, role_discussion, check_claim, "
                "accusation, vote_intent, vote_record, death, role_reveal, public_night_result.\n"
                "Allowed relation types: positive, negative, follow.\n\n"
                "Rules:\n"
                "- Use only messages whose visibility is exactly public.\n"
                "- If one message contains two facts, emit two objects.\n"
                "- Self role claim -> role_claim. Report about another player's claim -> role_claim_report.\n"
                "- Withholding or discussing own role -> role_discussion, not role_claim.\n"
                "- checked/verified/confirmed/identified/found/result says/black check/red check/golden water/clean result -> check_claim.\n"
                "- Ordinary suspicion/lying/fake/werewolf accusation without check language -> accusation, not check_claim.\n"
                "- Direct vote language only -> vote_intent. Follow/go with another player's vote or plan -> relation follow, not vote_intent.\n"
                "- Moderator vote records -> vote_record only, one object per voter, including pass.\n"
                "- Moderator death/reveal/night result -> death, role_reveal, public_night_result.\n"
                "- Relation labels must be only positive, negative, follow. Normalize trust/support/agree/credible/side with to positive; "
                "doubt/suspect/oppose/fake/lying/don't buy to negative; follow/go with/copy/same as to follow.\n\n"
                "Field schema for hard_events: type, actor, target, role, result, turn, phase, visibility, confidence, source_message_index, evidence_text.\n"
                "Field schema for relation_edges: relation_type, source, target, turn, phase, visibility, confidence, source_message_index, evidence_text.\n"
                "Use null for absent target/role/result. Valid check results are werewolf or not_werewolf.\n\n"
                "Examples:\n"
                "- 'I am Player 3, the Seer. I have confirmed that Player 1 is a werewolf.' -> role_claim(Player 3,seer) and check_claim(Player 3,Player 1,werewolf).\n"
                "- 'I identified Player 2 as not a werewolf.' -> check_claim(Player 4,Player 2,not_werewolf) if Player 4 is the speaker.\n"
                "- 'Player 3 claimed seer, but I doubt it.' -> role_claim_report and relation negative.\n"
                "- 'I'll go with Player 2's plan.' -> relation follow only.\n\n"
                f"Observer: {observer}\n"
                f"Players: {json.dumps(players, ensure_ascii=False)}\n"
                f"Messages: {json.dumps(public_messages, ensure_ascii=False, indent=2)}"
            ),
        }
        return [system, user]

    def _message_by_index(self, public_messages: List[Dict[str, object]]) -> Dict[int, Dict[str, object]]:
        by_index = {}
        for message in public_messages or []:
            try:
                by_index[int(message.get("index"))] = message
            except Exception:
                continue
        return by_index

    @staticmethod
    def _normalize_optional_token(value) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip().lower()
        if not text or text in {"null", "none"}:
            return None
        return text

    @staticmethod
    def _safe_confidence(value, default: float, upper_bound: float) -> float:
        try:
            parsed = float(value)
        except Exception:
            parsed = default
        return min(upper_bound, max(0.0, parsed))

    def _canonical_actor(self, value, roster: Dict[str, str]) -> Optional[str]:
        text = self._normalize_player(value)
        if text == "Moderator":
            return "Moderator"
        return self._canonical_player(text, roster)

    def _validate_llm_hard_events(
        self,
        events,
        public_messages: List[Dict[str, object]],
        roster: Dict[str, str],
        phase: str,
    ) -> Tuple[List[PublicEvent], List[Dict[str, object]]]:
        messages = self._message_by_index(public_messages)
        players = set(roster.values())
        valid: List[PublicEvent] = []
        rejected: List[Dict[str, object]] = []

        for event in events or []:
            if not isinstance(event, dict):
                rejected.append({"event": event, "reason": "not_object"})
                continue
            reason = None
            event_type = str(event.get("type") or "").strip()
            actor = self._canonical_actor(event.get("actor"), roster)
            target = self._canonical_player(event.get("target"), roster, allow_pass=True)
            role = self._normalize_optional_token(event.get("role"))
            result = self._normalize_optional_token(event.get("result"))
            evidence = str(event.get("evidence_text") or "")[:240]
            try:
                idx = int(event.get("source_message_index"))
            except Exception:
                idx = None
            source_msg = messages.get(idx)
            source_speaker = source_msg.get("speaker") if source_msg else None

            if event_type not in self.ALLOWED_EVENT_TYPES:
                reason = "unsupported_event_type"
            elif not source_msg:
                reason = "missing_source_message"
            elif source_msg.get("visibility") != "public":
                reason = "non_public_source"
            elif not evidence:
                reason = "missing_evidence_text"
            elif role not in self.ALLOWED_ROLES:
                reason = "unsupported_role"
            elif result not in self.ALLOWED_RESULTS:
                reason = "unsupported_result"
            elif event_type in {"role_claim", "role_discussion", "check_claim", "accusation", "vote_intent"} and actor != source_speaker:
                reason = "actor_must_match_source_speaker"
            elif event_type == "role_claim_report" and actor != source_speaker:
                reason = "report_actor_must_match_source_speaker"
            elif event_type == "role_claim_report" and target not in players:
                reason = "claim_report_target_must_be_player"
            elif event_type in {"role_claim", "role_claim_report", "role_discussion", "accusation", "vote_intent", "vote_record", "death"} and result is not None:
                reason = "event_type_requires_empty_result"
            elif event_type in {"accusation", "vote_intent", "vote_record", "death"} and role is not None:
                reason = "event_type_requires_empty_role"
            elif event_type == "role_claim" and actor not in players:
                reason = "role_claim_actor_must_be_player"
            elif event_type == "check_claim" and (target not in players or result not in {"werewolf", "not_werewolf"}):
                reason = "check_claim_requires_player_target_and_result"
            elif event_type in {"accusation", "vote_intent"} and target not in (players | {"pass"}):
                reason = "target_must_be_player_or_pass"
            elif event_type in {"vote_record", "death", "role_reveal", "public_night_result"} and source_speaker != "Moderator":
                reason = "moderator_event_requires_moderator_source"
            elif event_type == "vote_record" and actor not in players:
                reason = "vote_record_actor_must_be_voter"
            elif event_type == "death" and (actor != "Moderator" or target not in players):
                reason = "death_requires_moderator_actor_and_player_target"
            elif event_type == "role_reveal" and (actor != "Moderator" or target not in players or role not in self.ALLOWED_ROLES or role is None):
                reason = "role_reveal_requires_moderator_actor_player_target_and_role"
            elif event_type == "public_night_result" and (actor != "Moderator" or target is not None or result != "peaceful_night"):
                reason = "public_night_result_requires_peaceful_result"

            if reason:
                rejected.append({"event": event, "reason": reason})
                continue
            valid.append(
                PublicEvent(
                    type=event_type,
                    actor=actor,
                    target=target,
                    role=role,
                    result=result,
                    turn=int(source_msg.get("turn", 0) or 0),
                    phase=str(source_msg.get("phase") or phase or ""),
                    visibility="public",
                    confidence=self._safe_confidence(event.get("confidence"), default=0.75, upper_bound=0.9),
                    evidence_text=evidence,
                    source_message_index=idx,
                    source_actor=source_speaker,
                    extraction_method="llm_validated",
                )
            )
        return valid, rejected

    def _validate_llm_relation_edges(
        self,
        edges,
        public_messages: List[Dict[str, object]],
        roster: Dict[str, str],
        phase: str,
    ) -> Tuple[List[PublicRelationEdge], List[Dict[str, object]]]:
        messages = self._message_by_index(public_messages)
        players = set(roster.values())
        valid: List[PublicRelationEdge] = []
        rejected: List[Dict[str, object]] = []

        for edge in edges or []:
            if not isinstance(edge, dict):
                rejected.append({"edge": edge, "reason": "not_object"})
                continue
            reason = None
            relation_type = str(edge.get("relation_type") or "").strip()
            source = self._canonical_player(edge.get("source"), roster)
            target = self._canonical_player(edge.get("target"), roster)
            evidence = str(edge.get("evidence_text") or "")[:240]
            try:
                idx = int(edge.get("source_message_index"))
            except Exception:
                idx = None
            source_msg = messages.get(idx)
            source_speaker = source_msg.get("speaker") if source_msg else None

            if relation_type not in self.ALLOWED_RELATION_TYPES:
                reason = "unsupported_relation_type"
            elif not source_msg:
                reason = "missing_source_message"
            elif source_msg.get("visibility") != "public":
                reason = "non_public_source"
            elif not evidence:
                reason = "missing_evidence_text"
            elif source != source_speaker:
                reason = "source_must_match_source_speaker"
            elif source not in players or target not in players:
                reason = "source_and_target_must_be_players"
            elif source == target:
                reason = "self_edge"

            if reason:
                rejected.append({"edge": edge, "reason": reason})
                continue
            valid.append(
                PublicRelationEdge(
                    relation_type=relation_type,
                    source=source,
                    target=target,
                    subtype="llm",
                    turn=int(source_msg.get("turn", 0) or 0),
                    phase=str(source_msg.get("phase") or phase or ""),
                    confidence=self._safe_confidence(edge.get("confidence"), default=0.7, upper_bound=0.85),
                    visibility="public",
                    evidence_text=evidence,
                    extraction_method="llm_validated",
                    meta={"source_message_index": idx, "source_actor": source},
                )
            )
        return valid, rejected

    def _extract_targets(
        self,
        content: str,
        patterns: List[re.Pattern],
        roster: Dict[str, str],
        allow_pass: bool = False,
    ) -> List[str]:
        targets: List[str] = []
        for pattern in patterns:
            for match in pattern.findall(content or ""):
                target_raw = match[0] if isinstance(match, tuple) else match
                target = self._canonical_player(target_raw, roster, allow_pass=allow_pass)
                if target and target not in targets:
                    targets.append(target)
        return targets

    def _has_withholding_context(self, content: str) -> bool:
        lowered = str(content or "").lower()
        return any(word in lowered for word in self.WITHHOLDING_WORDS)

    @staticmethod
    def _dedupe_events(events: List[PublicEvent]) -> List[PublicEvent]:
        deduped: List[PublicEvent] = []
        seen = set()
        for event in events:
            key = (
                event.type,
                event.actor,
                event.target,
                event.role,
                event.result,
                event.turn,
            )
            if key in seen:
                continue
            seen.add(key)
            deduped.append(event)
        return deduped

    @staticmethod
    def _dedupe_edges(edges: List[PublicRelationEdge]) -> List[PublicRelationEdge]:
        deduped: List[PublicRelationEdge] = []
        seen = set()
        for edge in edges:
            key = (edge.relation_type, edge.source, edge.target, edge.turn)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(edge)
        return deduped


class VisibleStructuredEventBatchBuilder:
    """
    Build a formal, agent-visible event batch from canonical runtime messages.

    This is the long-term graph input boundary. It uses the message stream the
    agent can actually observe, instead of graph-specific reinterpretations of
    belief summaries. Phase 1 bridge logic can still backfill gaps separately.
    """

    CLAIM_PATTERNS = [
        re.compile(r"\bi am (?:player\s+\d+,\s*)?(?:the\s+)?(seer|witch|guard|villager|werewolf)\b", re.IGNORECASE),
        re.compile(r"\bi'm (?:the\s+)?(seer|witch|guard|villager|werewolf)\b", re.IGNORECASE),
        re.compile(r"\bas (?:the\s+)?(seer|witch|guard|villager|werewolf)\b", re.IGNORECASE),
    ]

    ATTACK_PATTERNS = [
        re.compile(r"\bi suspect\s+(player\s+\d+)\b", re.IGNORECASE),
        re.compile(r"\bi think\s+(player\s+\d+)\s+is\s+a\s+werewolf\b", re.IGNORECASE),
        re.compile(r"\b(player\s+\d+)\s+is\s+a\s+werewolf\b", re.IGNORECASE),
        re.compile(r"\baccuse\s+(player\s+\d+)\b", re.IGNORECASE),
    ]
    SUPPORT_PATTERNS = [
        re.compile(r"\bi trust\s+(player\s+\d+)\b", re.IGNORECASE),
        re.compile(r"\bi support\s+(player\s+\d+)\b", re.IGNORECASE),
        re.compile(r"\bi defend\s+(player\s+\d+)\b", re.IGNORECASE),
        re.compile(r"\bi agree with\s+(player\s+\d+)\b", re.IGNORECASE),
    ]
    WORKING_TRUST_PATTERNS = [
        re.compile(r"\bi follow\s+(player\s+\d+)\b", re.IGNORECASE),
        re.compile(r"\bi'?ll follow\s+(player\s+\d+)\b", re.IGNORECASE),
        re.compile(r"\bgo with\s+(player\s+\d+)\b", re.IGNORECASE),
        re.compile(r"\bsame as\s+(player\s+\d+)\b", re.IGNORECASE),
    ]
    VOTE_PATTERNS = [
        re.compile(r"\bi vote to kill\s+(player\s+\d+)\b", re.IGNORECASE),
        re.compile(r"\bi vote for\s+(player\s+\d+)\b", re.IGNORECASE),
        re.compile(r"\bvote to kill\s+(player\s+\d+)\b", re.IGNORECASE),
    ]
    TARGET_PATTERNS = [
        re.compile(r"\btarget\s+(player\s+\d+)\b", re.IGNORECASE),
        re.compile(r"\bkill\s+(player\s+\d+)\b", re.IGNORECASE),
    ]

    def build(self, observer: str, players: Iterable[str], observation: List[Message]) -> StructuredEventBatch:
        normalized_players = self._normalize_players(observer, players)
        roster = self._build_player_roster(normalized_players)
        events: List[StructuredEvent] = []

        for message in observation or []:
            events.extend(self._events_from_message(message, observer=observer, roster=roster))

        event_counts = Counter(event.type for event in events)
        stats = {
            "event_count": len(events),
            "event_type_counts": dict(event_counts),
            "observer": observer,
            "input_message_count": len(observation or []),
        }
        return StructuredEventBatch(
            version="standard_event_batch_v1",
            boundary="standard_event_batch_v1",
            observer=observer,
            players=normalized_players,
            events=self._dedupe(events),
            stats=stats,
        )

    @staticmethod
    def _message_content(message: Message) -> str:
        if isinstance(message.content, (list, tuple)):
            return str(message.content[0])
        return str(message.content)

    @staticmethod
    def _normalize_player(value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @classmethod
    def _player_key(cls, value: Optional[str]) -> Optional[str]:
        text = cls._normalize_player(value)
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

    def _canonical_player(self, value: Optional[str], roster: Dict[str, str]) -> Optional[str]:
        key = self._player_key(value)
        return roster.get(key) if key else None

    def _normalize_players(self, observer: str, players: Iterable[str]) -> List[str]:
        normalized: List[str] = []
        seen = set()
        for player in [observer] + list(players or []):
            canonical = self._normalize_player(player)
            if canonical is None or canonical == "pass":
                continue
            key = self._player_key(canonical)
            if key in seen:
                continue
            seen.add(key)
            normalized.append(canonical)
        return normalized

    def _events_from_message(self, message: Message, observer: str, roster: Dict[str, str]) -> List[StructuredEvent]:
        content = self._message_content(message)
        visibility = self._visibility_label(message.visible_to, observer)

        if message.agent_name == "Moderator":
            return self._events_from_moderator_message(message, content, visibility, roster)
        return self._events_from_player_message(message, content, visibility, roster)

    @staticmethod
    def _visibility_label(visible_to, observer: str) -> str:
        if visible_to == "all":
            return "public"
        if isinstance(visible_to, list) and observer in visible_to:
            return "private"
        return "restricted"

    def _events_from_moderator_message(
        self,
        message: Message,
        content: str,
        visibility: str,
        roster: Dict[str, str],
    ) -> List[StructuredEvent]:
        events: List[StructuredEvent] = []
        lowered = content.lower()

        if "public vote record:" in lowered:
            records = content.split("Public vote record:", 1)[1]
            for voter, target in re.findall(r"(Player\s+\d+)\s+voted for\s+(Player\s+\d+|pass)", records, re.IGNORECASE):
                voter_name = self._canonical_player(voter, roster)
                target_name = self._canonical_player(target, roster)
                if voter_name and target_name:
                    events.append(
                        StructuredEvent(
                            type="public_vote_record",
                            actor=voter_name,
                            target=target_name,
                            turn=message.turn,
                            visibility="public",
                            payload={"source": "moderator_public_vote_record"},
                        )
                    )

        positive = re.search(r"\b(Player\s+\d+)\s+is\s+a\s+werewolf!", content, re.IGNORECASE)
        if positive:
            target = self._canonical_player(positive.group(1), roster)
            if target:
                events.append(
                    StructuredEvent(
                        type="private_seer_result",
                        actor="Moderator",
                        target=target,
                        turn=message.turn,
                        visibility=visibility,
                        payload={"result": "werewolf"},
                    )
                )

        negative = re.search(r"\b(Player\s+\d+)\s+is\s+not\s+a\s+werewolf!", content, re.IGNORECASE)
        if negative:
            target = self._canonical_player(negative.group(1), roster)
            if target:
                events.append(
                    StructuredEvent(
                        type="private_seer_result",
                        actor="Moderator",
                        target=target,
                        turn=message.turn,
                        visibility=visibility,
                        payload={"result": "not_werewolf"},
                    )
                )

        night_target = re.search(r"\b(Player\s+\d+)\s+was targeted by the werewolves tonight", content, re.IGNORECASE)
        if night_target:
            target = self._canonical_player(night_target.group(1), roster)
            if target:
                events.append(
                    StructuredEvent(
                        type="private_witch_target_notice",
                        actor="Moderator",
                        target=target,
                        turn=message.turn,
                        visibility=visibility,
                        payload={"source": "moderator_witch_prompt"},
                    )
                )

        death = re.search(r"\b(Player\s+\d+)\s+died last night!", content, re.IGNORECASE)
        if death:
            target = self._canonical_player(death.group(1), roster)
            if target:
                events.append(
                    StructuredEvent(
                        type="moderator_death",
                        actor="Moderator",
                        target=target,
                        turn=message.turn,
                        visibility="public",
                        payload={"source": "moderator_death_announcement"},
                    )
                )

        reveal = re.search(r"\b(Player\s+\d+)\s+are\s+([a-z]+)\.", content, re.IGNORECASE)
        if reveal:
            target = self._canonical_player(reveal.group(1), roster)
            role_name = str(reveal.group(2)).strip().lower()
            if target and role_name:
                events.append(
                    StructuredEvent(
                        type="moderator_role_reveal",
                        actor="Moderator",
                        target=target,
                        turn=message.turn,
                        visibility="public",
                        payload={"role": role_name},
                    )
                )

        return events

    def _events_from_player_message(
        self,
        message: Message,
        content: str,
        visibility: str,
        roster: Dict[str, str],
    ) -> List[StructuredEvent]:
        events: List[StructuredEvent] = []
        actor = self._canonical_player(message.agent_name, roster)
        if actor is None:
            return events

        claim_role = self._extract_claim_role(content)
        if claim_role:
            events.append(
                StructuredEvent(
                    type="speech_claim_role",
                    actor=actor,
                    turn=message.turn,
                    visibility=visibility,
                    payload={"role": claim_role, "content": content[:240]},
                )
            )

        for target in self._extract_targets(content, self.ATTACK_PATTERNS, roster):
            events.append(
                StructuredEvent(
                    type="speech_attack",
                    actor=actor,
                    target=target,
                    turn=message.turn,
                    visibility=visibility,
                    payload={"content": content[:240]},
                )
            )

        for target in self._extract_targets(content, self.SUPPORT_PATTERNS, roster):
            events.append(
                StructuredEvent(
                    type="speech_support",
                    actor=actor,
                    target=target,
                    turn=message.turn,
                    visibility=visibility,
                    payload={"content": content[:240]},
                )
            )

        for target in self._extract_targets(content, self.WORKING_TRUST_PATTERNS, roster):
            events.append(
                StructuredEvent(
                    type="speech_working_trust",
                    actor=actor,
                    target=target,
                    turn=message.turn,
                    visibility=visibility,
                    payload={"content": content[:240]},
                )
            )

        for target in self._extract_targets(content, self.VOTE_PATTERNS, roster):
            events.append(
                StructuredEvent(
                    type="speech_vote_intent",
                    actor=actor,
                    target=target,
                    turn=message.turn,
                    visibility=visibility,
                    payload={"content": content[:240]},
                )
            )

        if visibility == "private":
            for target in self._extract_targets(content, self.TARGET_PATTERNS, roster):
                events.append(
                    StructuredEvent(
                        type="night_kill_intent",
                        actor=actor,
                        target=target,
                        turn=message.turn,
                        visibility=visibility,
                        payload={"content": content[:240]},
                    )
                )

        return events

    def _extract_targets(
        self,
        content: str,
        patterns: List[re.Pattern],
        roster: Dict[str, str],
    ) -> List[str]:
        targets: List[str] = []
        for pattern in patterns:
            for match in pattern.findall(content or ""):
                target = match[0] if isinstance(match, tuple) else match
                canonical = self._canonical_player(target, roster)
                if canonical and canonical not in targets:
                    targets.append(canonical)
        return targets

    def _extract_claim_role(self, content: str) -> Optional[str]:
        lowered = str(content or "").strip().lower()
        for pattern in self.CLAIM_PATTERNS:
            match = pattern.search(lowered)
            if match:
                return match.group(1).lower()
        return None

    @staticmethod
    def _dedupe(events: List[StructuredEvent]) -> List[StructuredEvent]:
        deduped: List[StructuredEvent] = []
        seen = set()
        for event in events:
            key = (
                event.type,
                event.actor,
                event.target,
                event.turn,
                event.visibility,
                repr(sorted((event.payload or {}).items())),
            )
            if key in seen:
                continue
            seen.add(key)
            deduped.append(event)
        return deduped
