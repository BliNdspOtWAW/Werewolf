import ast
import json
import re
from dataclasses import asdict, is_dataclass
from typing import Dict, List, Optional

from ...message import Message
from ..events import EventSummary

END_OF_MESSAGE = "<EOS>"
ROLE_KEYS = ["werewolf", "seer", "witch", "guard", "villager"]
ROLE_LEVEL_TO_PROB = {"high": 0.8, "medium": 0.5, "low": 0.2, "uncertain": 0.35, "ruled_out": 0.0, "certain": 1.0}


class BeliefState:
    def __init__(self, arg, agent_name: str, role_desc: str, players=None):
        self.arg = arg
        self.agent_name = agent_name
        self.role_desc = role_desc
        self.players = [p for p in (players or []) if p != agent_name and p != "pass"]
        self.history_messages: List[Message] = []
        self.private_facts: Dict[str, object] = {}
        self.event_summary: Optional[EventSummary] = None
        # Compatibility view derived from `event_summary`; not an independent source.
        self.public_facts: Dict[str, object] = {}
        # Legacy LLM summary. Kept only for compatibility/debug; not a trusted source.
        self.extracted_events: Dict[str, object] = {}
        # Legacy relation view derived from `event_summary.relation_edges` where possible.
        self.relation_summary: Dict[str, object] = {}
        # Legacy alias. New code should use `event_summary.relation_edges`.
        self.relational_report = None
        self.first_order_beliefs: Dict[str, dict] = {}
        self.second_order_beliefs: Dict[str, dict] = {}
        self.second_order_self_views: Dict[str, dict] = {}
        self.role_beliefs: Dict[str, dict] = {}
        self.behavior_beliefs: Dict[str, dict] = {}
        self.rule_adjustments: List[dict] = []
        self.trace: List[dict] = []
        self.graph_summary = None
        self.graph_state = None
        self.probe_gaps: List[dict] = []
        self.current_probe_plan: Optional[dict] = None
        self.last_world_model_rollouts: List[dict] = []
        self.current_final_action: Optional[dict] = None
        self.current_probe_intent: Optional[dict] = None
        self.last_probe_memory_id: Optional[str] = None

    def reset(self, players, history_messages):
        self.players = [p for p in (players or []) if p != self.agent_name and p != "pass"]
        self.history_messages = history_messages or []
        self.private_facts = {}
        self.event_summary = None
        self.public_facts = {}
        self.extracted_events = {}
        self.relation_summary = {}
        self.relational_report = None
        self.first_order_beliefs = {}
        self.second_order_beliefs = {}
        self.second_order_self_views = {}
        self.role_beliefs = {}
        self.behavior_beliefs = {}
        self.rule_adjustments = []
        self.trace = []
        self.graph_summary = None
        self.graph_state = None
        self.probe_gaps = []
        self.current_probe_plan = None
        self.last_world_model_rollouts = []
        self.current_final_action = None
        self.current_probe_intent = None
        self.last_probe_memory_id = None

    @staticmethod
    def should_skip_first_night_analysis(turn, day_night) -> bool:
        return turn == 1 and day_night == "night"

    @staticmethod
    def message_content(message):
        return message.content[0] if isinstance(message.content, (list, tuple)) else message.content

    def build_conversations(self, observation: List[Message]):
        conversations = []
        for msg in observation:
            content = self.message_content(msg)
            if msg.agent_name == self.agent_name:
                conversations.append({"role": "assistant", "content": f"{msg.agent_name}: {content}{END_OF_MESSAGE}"})
            else:
                conversations.append({"role": "user", "content": f"{msg.agent_name}: {content}{END_OF_MESSAGE}"})
        return conversations

    def build_chat_history(self) -> str:
        conv_lines = []
        for msg in self.history_messages:
            conv_lines.append(f"{msg.agent_name}: {self.message_content(msg)}{END_OF_MESSAGE}")
        return "\n".join(conv_lines) if conv_lines else "(No messages yet.)"

    @staticmethod
    def alive_players_text(alives) -> str:
        alives = list(alives) if alives else []
        alives = [a for a in alives if a != "pass"]
        return "Living players now: " + ", ".join(alives) + "." if alives else "Living players: (none)."

    @staticmethod
    def extract_self_claimed_role(content: str) -> Optional[str]:
        text = str(content or "").strip()
        if not text:
            return None
        lowered = text.lower()

        patterns = [
            r"\bi am (?:player\s+\d+,\s*)?(?:the\s+)?(seer|witch|guard|villager)\b",
            r"\bi'm (?:the\s+)?(seer|witch|guard|villager)\b",
            r"\bas (?:the\s+)?(seer|witch|guard|villager)\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, lowered, re.IGNORECASE)
            if match:
                return match.group(1).lower()
        return None

    def extract_known_werewolf_teammates(self, role: str) -> List[str]:
        if role != "werewolf":
            return []

        known_teammates = set()
        for msg in self.history_messages:
            if msg.agent_name != "Moderator":
                continue
            content = self.message_content(msg)
            if "werewolves" not in content.lower():
                continue
            match = re.search(
                r"tell you that\s+(.+?)\s+are all of the\s+\d+\s+werewolves",
                content,
                re.IGNORECASE | re.DOTALL,
            )
            if not match:
                continue
            teammate_block = match.group(1)
            for player in self.players + [self.agent_name]:
                if player != self.agent_name and player in teammate_block:
                    known_teammates.add(player)
        return sorted(known_teammates)

    def extract_confirmed_seer_results(self, role: str) -> dict:
        if role != "seer":
            return {}

        confirmed_results = {}
        for msg in self.history_messages:
            if msg.agent_name != "Moderator":
                continue
            content = self.message_content(msg)
            positive = re.search(r"\b(Player\s+\d+)\s+is\s+a\s+werewolf!", content, re.IGNORECASE)
            if positive:
                confirmed_results[positive.group(1)] = "werewolf"
                continue
            negative = re.search(r"\b(Player\s+\d+)\s+is\s+not\s+a\s+werewolf!", content, re.IGNORECASE)
            if negative:
                confirmed_results[negative.group(1)] = "not_werewolf"
        return confirmed_results

    def extract_witch_save_facts(self, role: str) -> dict:
        if role != "witch":
            return {}

        saved_players = []
        peaceful_turns = set()
        for msg in self.history_messages:
            if msg.agent_name != "Moderator":
                continue
            content = self.message_content(msg)
            if "It was a peaceful night and no one died!" in content:
                peaceful_turns.add(msg.turn)

        for idx, msg in enumerate(self.history_messages):
            if msg.agent_name != "Moderator":
                continue
            content = self.message_content(msg)
            target_match = re.search(
                r"\b(Player\s+\d+)\s+was targeted by the werewolves tonight",
                content,
                re.IGNORECASE,
            )
            if not target_match:
                continue
            target = target_match.group(1)
            choice_yes = False
            for reply in self.history_messages[idx + 1 :]:
                if reply.turn != msg.turn:
                    break
                if reply.agent_name != self.agent_name:
                    continue
                reply_text = str(self.message_content(reply)).strip()
                if re.search(r"(?i)\byes\b", reply_text):
                    choice_yes = True
                break
            if choice_yes:
                saved_players.append(
                    {
                        "player": target,
                        "turn": msg.turn,
                        "peaceful_night_confirmed": msg.turn in peaceful_turns,
                    }
                )

        return {"witch_saved_players": saved_players}

    def refresh_facts(self, turn: int, day_night: str, role: str, alives):
        self.refresh_private_facts(turn, day_night, role, alives)
        self.public_facts = self._derive_public_facts(turn, day_night, alives)

    def refresh_private_facts(self, turn: int, day_night: str, role: str, alives):
        known_teammates = self.extract_known_werewolf_teammates(role)
        confirmed_seer_results = self.extract_confirmed_seer_results(role)
        witch_save_facts = self.extract_witch_save_facts(role)

        self.private_facts = {
            "self_role": role,
            "known_werewolf_teammates": known_teammates,
            "confirmed_seer_results": confirmed_seer_results,
            **witch_save_facts,
        }

    def set_event_summary(self, summary: dict):
        self.extracted_events = summary or {}

    def set_public_event_summary(self, summary: Optional[EventSummary], turn: int = 0, day_night: str = "", alives=None):
        self.event_summary = summary
        self.public_facts = self._derive_public_facts(turn, day_night, alives)
        self.relation_summary = self._derive_relation_summary()
        self.relational_report = None

    def _derive_public_facts(self, turn: int = 0, day_night: str = "", alives=None) -> Dict[str, object]:
        facts = self.event_summary.facts() if self.event_summary is not None else {}
        claims = []
        for item in facts.get("claims", []) or []:
            claims.append(
                {
                    "player": item.get("actor"),
                    "claim": item.get("evidence_text", ""),
                    "turn": item.get("turn", 0),
                    "claimed_role": item.get("role"),
                }
            )
        return {
            "turn": turn,
            "day_night": day_night,
            "alive_players": [p for p in (alives or []) if p != "pass"],
            "public_claims": claims[-8:],
            "claims": facts.get("claims", [])[-8:],
            "check_claims": facts.get("check_claims", [])[-8:],
            "vote_records": facts.get("vote_records", [])[-8:],
            "vote_intents": facts.get("vote_intents", [])[-8:],
            "accusations": facts.get("accusations", [])[-8:],
            "deaths": facts.get("deaths", [])[-8:],
            "role_reveals": facts.get("role_reveals", [])[-8:],
        }

    def _derive_relation_summary(self) -> Dict[str, object]:
        grouped = {
            "positives": [],
            "negatives": [],
            "supports": [],
            "opposes": [],
            "suspects": [],
            "defends": [],
            "follows": [],
            "coordination_signals": [],
            "notes": "",
        }
        if self.event_summary is None:
            return grouped
        key_map = {
            "positive": "positives",
            "negative": "negatives",
            "support": "supports",
            "oppose": "opposes",
            "suspect": "suspects",
            "defend": "defends",
            "follow": "follows",
            "pressure": "suspects",
        }
        for edge in self.event_summary.relation_edges or []:
            key = key_map.get(str(edge.relation_type or "").strip().lower())
            if not key:
                continue
            grouped[key].append(
                {
                    "source": edge.source,
                    "target": edge.target,
                    "content": edge.evidence_text,
                    "turn": edge.turn,
                    "confidence": edge.confidence,
                    "subtype": getattr(edge, "subtype", None),
                }
            )
        return grouped

    def set_relation_summary(self, summary: dict):
        self.relation_summary = summary or {}

    def set_relational_report(self, report):
        """
        Store the structured relational report, while keeping legacy `relation_summary`
        populated for compatibility with existing decision prompts.
        """
        self.relational_report = report
        legacy = None
        if report is not None:
            to_legacy = getattr(report, "to_legacy_relation_summary", None)
            if callable(to_legacy):
                try:
                    legacy = to_legacy()
                except Exception:
                    legacy = None
        if legacy is not None:
            self.relation_summary = legacy or {}

    def add_trace(self, stage: str, player: Optional[str], reason: str, changed_fields: Optional[List[str]] = None):
        self.trace.append(
            {
                "stage": stage,
                "player": player,
                "reason": reason,
                "changed_fields": changed_fields or [],
            }
        )

    def set_graph_projection(self, graph_summary=None, graph_state=None):
        self.graph_summary = graph_summary
        self.graph_state = graph_state

    def set_probe_gaps(self, gaps):
        self.probe_gaps = list(gaps or [])

    def set_probe_plan(self, plan):
        self.current_probe_plan = dict(plan or {}) if plan else None

    def set_world_model_rollouts(self, rollouts):
        self.last_world_model_rollouts = list(rollouts or [])

    def set_final_action(self, action):
        self.current_final_action = dict(action or {}) if action else None

    def set_probe_intent(self, intent):
        self.current_probe_intent = dict(intent or {}) if intent else None
        self.last_probe_memory_id = (
            self.current_probe_intent.get("memory_id")
            if isinstance(self.current_probe_intent, dict)
            else None
        )

    def format_graph_summary_log(self) -> str:
        if self.graph_summary is None:
            return "None"
        payload = asdict(self.graph_summary) if is_dataclass(self.graph_summary) else self.graph_summary
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def format_probe_gap_log(self) -> str:
        if not self.probe_gaps:
            return "None"
        return json.dumps(self.probe_gaps, ensure_ascii=False, indent=2)

    def format_probe_plan_log(self) -> str:
        if not self.current_probe_plan:
            return "None"
        plan = self.current_probe_plan or {}
        targets = ", ".join([str(player) for player in (plan.get("probe_target", []) or []) if str(player)]) or "None"
        gap_items = list(plan.get("gap_information", []) or [])
        lines = [
            f"Probe Target: {targets}",
            f"Probe Goal: {plan.get('probe_goal', '') or 'None'}",
            f"Reason: {plan.get('reason', '') or 'None'}",
        ]
        if gap_items:
            lines.append("Gap Information:")
            for idx, gap in enumerate(gap_items[:3], start=1):
                summary = str(gap.get("summary", "") or "")
                priority = gap.get("priority", "")
                target_players = ", ".join([str(player) for player in (gap.get("target_players", []) or []) if str(player)]) or "None"
                lines.append(
                    f"  {idx}. {gap.get('gap_id', 'gap')} | type={gap.get('gap_type', 'unknown')} | "
                    f"priority={priority} | targets={target_players}"
                )
                if summary:
                    lines.append(f"     summary: {summary}")
        final_action = plan.get("final_action", {}) or {}
        if final_action:
            lines.append("Default Final Action:")
            lines.append(f"  action_text: {final_action.get('action_text', '') or 'None'}")
            lines.append(f"  inner_rationale: {final_action.get('inner_rationale', '') or 'None'}")
        candidate_actions = list(plan.get("candidate_actions", []) or [])
        if candidate_actions:
            lines.append("Candidate Actions:")
            for idx, action in enumerate(candidate_actions[:3], start=1):
                lines.append(f"  {idx}. {action.get('action_id', f'a{idx}')}: {action.get('action_text', '') or 'None'}")
                lines.append(f"     rationale: {action.get('inner_rationale', '') or 'None'}")
        return "\n".join(lines)

    def format_world_model_rollouts_log(self) -> str:
        if not self.last_world_model_rollouts:
            return "None"
        lines = []
        for idx, item in enumerate(self.last_world_model_rollouts[:3], start=1):
            first_order = item.get("predicted_first_order_beliefs", {}) or {}
            second_order = item.get("predicted_second_order_beliefs", {}) or {}
            second_order_self = item.get("predicted_second_order_self_views", {}) or {}
            fo_keys = ", ".join(sorted(first_order.keys())[:5]) or "None"
            so_keys = ", ".join(sorted(second_order.keys())[:5]) or "None"
            sos_keys = ", ".join(sorted(second_order_self.keys())[:5]) or "None"
            lines.append(f"Rollout {idx}: {item.get('action_id', f'a{idx}')}")
            lines.append(f"  action_text: {item.get('action_text', '') or 'None'}")
            lines.append(f"  inner_rationale: {item.get('inner_rationale', '') or 'None'}")
            lines.append(f"  predicted_first_order_players: {fo_keys}")
            lines.append(f"  predicted_second_order_observers: {so_keys}")
            lines.append(f"  predicted_second_order_self_view_observers: {sos_keys}")
            if first_order:
                lines.append("  first_order_details:")
                for player, payload in list(first_order.items())[:4]:
                    role_payload = (payload or {}).get("role_belief") or self._default_role_belief()
                    behavior_payload = (payload or {}).get("behavior_belief") or self._default_behavior_belief()
                    lines.append(
                        f"    - {player}: role(top_role={role_payload.get('top_role', 'uncertain')}, "
                        f"confidence={role_payload.get('confidence', 0.0)}); "
                        f"behavior(goal={behavior_payload.get('current_goal', 'uncertain')}, "
                        f"next={behavior_payload.get('predicted_next_action', 'uncertain')})"
                    )
            if second_order:
                lines.append("  second_order_details:")
                detail_count = 0
                for observer, target_map in list(second_order.items())[:4]:
                    for target, target_payload in list((target_map or {}).items())[:3]:
                        role_payload = (target_payload or {}).get("role_belief") or self._default_role_belief()
                        behavior_payload = (target_payload or {}).get("behavior_belief") or self._default_behavior_belief()
                        lines.append(
                            f"    - {observer} -> {target}: role(top_role={role_payload.get('top_role', 'uncertain')}, "
                            f"confidence={role_payload.get('confidence', 0.0)}); "
                            f"behavior(goal={behavior_payload.get('current_goal', 'uncertain')}, "
                            f"next={behavior_payload.get('predicted_next_action', 'uncertain')})"
                        )
                        detail_count += 1
                        if detail_count >= 8:
                            break
                    if detail_count >= 8:
                        break
            lines.append(f"  context_note: {item.get('context_note', '') or 'None'}")
        return "\n".join(lines)

    def format_final_action_log(self) -> str:
        if not self.current_final_action:
            return "None"
        action = self.current_final_action or {}
        return "\n".join(
            [
                f"Selected Action ID: {action.get('action_id', '') or 'None'}",
                f"Selected Action Text: {action.get('action_text', '') or 'None'}",
                f"Selected Inner Rationale: {action.get('inner_rationale', '') or 'None'}",
            ]
        )

    def format_probe_intent_log(self) -> str:
        if not self.current_probe_intent:
            return "None"
        return json.dumps(self.current_probe_intent, ensure_ascii=False, indent=2)

    @staticmethod
    def _normalize_role_levels(role_likelihoods: dict) -> dict:
        normalized = {}
        total = 0.0
        for key in ROLE_KEYS:
            level = str(role_likelihoods.get(key, "uncertain")).lower()
            prob = ROLE_LEVEL_TO_PROB.get(level, ROLE_LEVEL_TO_PROB["uncertain"])
            normalized[key] = prob
            total += prob
        if total > 0:
            normalized = {k: round(v / total, 3) for k, v in normalized.items()}
        return normalized

    def _ensure_first_order_entry(self, player: str) -> dict:
        return self.first_order_beliefs.setdefault(
            player,
            {
                "role_belief": {},
                "behavior_belief": {},
            },
        )

    def _ensure_second_order_subject(self, player: str) -> dict:
        return self.second_order_beliefs.setdefault(player, {})

    def _ensure_second_order_self_view(self, player: str) -> dict:
        return self.second_order_self_views.setdefault(
            player,
            {
                "role_belief": {},
                "behavior_belief": {},
            },
        )

    @staticmethod
    def _default_role_belief() -> dict:
        return {
            "role_levels": {k: "uncertain" for k in ROLE_KEYS},
            "role_probs": BeliefState._normalize_role_levels({k: "uncertain" for k in ROLE_KEYS}),
            "top_role": "uncertain",
            "confidence": 0.0,
            "uncertainty_note": "uncertain",
            "evidence": [],
            "status": "hypothesis",
        }

    @staticmethod
    def _default_behavior_belief() -> dict:
        return {
            "current_goal": "uncertain",
            "behavior_pattern": "uncertain",
            "predicted_next_action": "uncertain",
            "confidence": 0.0,
            "evidence": [],
        }

    def set_role_belief(
        self,
        player: str,
        role_likelihoods: dict,
        top_role: str,
        uncertainty_note: str,
        evidence: Optional[List[dict]] = None,
        status: str = "hypothesis",
    ):
        normalized = self._normalize_role_levels(role_likelihoods)
        top_prob = max(normalized.values()) if normalized else 0.0
        payload = {
            "role_levels": {k: str(role_likelihoods.get(k, "uncertain")).lower() for k in ROLE_KEYS},
            "role_probs": normalized,
            "top_role": top_role,
            "confidence": round(top_prob, 3),
            "uncertainty_note": uncertainty_note,
            "evidence": evidence or [],
            "status": status,
        }
        self.role_beliefs[player] = payload
        self._ensure_first_order_entry(player)["role_belief"] = dict(payload)

    def set_behavior_belief(
        self,
        player: str,
        current_goal: str,
        behavior_pattern: str = "uncertain",
        predicted_next_action: str = "uncertain",
        confidence: float = 0.5,
        evidence: Optional[List[dict]] = None,
    ):
        payload = {
            "current_goal": current_goal,
            "behavior_pattern": behavior_pattern,
            "predicted_next_action": predicted_next_action,
            "confidence": round(confidence, 3),
            "evidence": evidence or [],
        }
        self.behavior_beliefs[player] = payload
        self._ensure_first_order_entry(player)["behavior_belief"] = dict(payload)

    def set_second_order_role_belief(
        self,
        player: str,
        role_likelihoods: dict,
        top_role: str,
        uncertainty_note: str,
        evidence: Optional[List[dict]] = None,
        status: str = "hypothesis",
        target_player: Optional[str] = None,
    ):
        normalized = self._normalize_role_levels(role_likelihoods)
        top_prob = max(normalized.values()) if normalized else 0.0
        payload = {
            "role_levels": {k: str(role_likelihoods.get(k, "uncertain")).lower() for k in ROLE_KEYS},
            "role_probs": normalized,
            "top_role": top_role,
            "confidence": round(top_prob, 3),
            "uncertainty_note": uncertainty_note,
            "evidence": evidence or [],
            "status": status,
        }
        if not target_player:
            raise ValueError("target_player is required for strict second-order role beliefs")
        subject = self._ensure_second_order_subject(player)
        target_entry = subject.setdefault(
            target_player,
            {
                "role_belief": {},
                "behavior_belief": {},
            },
        )
        target_entry["role_belief"] = payload

    def set_second_order_behavior_belief(
        self,
        player: str,
        current_goal: str,
        behavior_pattern: str = "uncertain",
        predicted_next_action: str = "uncertain",
        confidence: float = 0.5,
        evidence: Optional[List[dict]] = None,
        target_player: Optional[str] = None,
    ):
        payload = {
            "current_goal": current_goal,
            "behavior_pattern": behavior_pattern,
            "predicted_next_action": predicted_next_action,
            "confidence": round(confidence, 3),
            "evidence": evidence or [],
        }
        if not target_player:
            raise ValueError("target_player is required for strict second-order behavior beliefs")
        subject = self._ensure_second_order_subject(player)
        target_entry = subject.setdefault(
            target_player,
            {
                "role_belief": {},
                "behavior_belief": {},
            },
        )
        target_entry["behavior_belief"] = payload

    def set_second_order_self_view(
        self,
        player: str,
        role_likelihoods: dict,
        top_role: str,
        uncertainty_note: str,
        current_goal: str,
        behavior_pattern: str = "uncertain",
        predicted_next_action: str = "uncertain",
        confidence: float = 0.5,
        evidence: Optional[List[dict]] = None,
        status: str = "hypothesis",
    ):
        role_payload = {
            "role_levels": {k: str(role_likelihoods.get(k, "uncertain")).lower() for k in ROLE_KEYS},
            "role_probs": self._normalize_role_levels(role_likelihoods),
            "top_role": top_role,
            "confidence": round(
                max(self._normalize_role_levels(role_likelihoods).values()) if role_likelihoods else 0.0,
                3,
            ),
            "uncertainty_note": uncertainty_note,
            "evidence": evidence or [],
            "status": status,
        }
        behavior_payload = {
            "current_goal": current_goal,
            "behavior_pattern": behavior_pattern,
            "predicted_next_action": predicted_next_action,
            "confidence": round(confidence, 3),
            "evidence": evidence or [],
        }
        self.second_order_self_views[player] = {
            "role_belief": role_payload,
            "behavior_belief": behavior_payload,
        }

    def get_second_order_self_view(self, player: str) -> dict:
        return self.second_order_self_views.get(
            player,
            {
                "role_belief": self._default_role_belief(),
                "behavior_belief": self._default_behavior_belief(),
            },
        )

    def apply_role_rule_adjustment(
        self,
        player: str,
        role_level_updates: dict,
        reason: str,
        evidence_summary: str,
        top_role_override: Optional[str] = None,
    ):
        current = self.role_beliefs.get(player)
        if not current:
            return
        if current.get("status") == "confirmed":
            return

        role_levels = dict(current.get("role_levels", {}))
        for key, value in (role_level_updates or {}).items():
            if key in ROLE_KEYS:
                role_levels[key] = str(value).lower()

        normalized = self._normalize_role_levels(role_levels)
        if top_role_override:
            top_role = top_role_override
        elif normalized:
            top_role = max(normalized, key=normalized.get)
        else:
            top_role = current.get("top_role", "uncertain")

        uncertainty_note = current.get("uncertainty_note", "uncertain")
        if reason not in uncertainty_note:
            if uncertainty_note and uncertainty_note != "uncertain":
                uncertainty_note = f"{uncertainty_note} | rule: {reason}"
            else:
                uncertainty_note = f"rule: {reason}"

        evidence = list(current.get("evidence", []))
        evidence.append({"type": "belief_rule", "summary": evidence_summary})
        status = "rule_adjusted" if current.get("status") != "confirmed" else "confirmed"

        self.set_role_belief(
            player=player,
            role_likelihoods=role_levels,
            top_role=top_role,
            uncertainty_note=uncertainty_note,
            evidence=evidence,
            status=status,
        )
        self.rule_adjustments.append(
            {
                "player": player,
                "updates": {k: role_levels.get(k, "uncertain") for k in ROLE_KEYS},
                "reason": reason,
                "evidence": evidence_summary,
            }
        )
        self.add_trace("belief_rule", player, reason, ["role_beliefs"])

    def format_event_summary_log(self) -> str:
        if self.event_summary is not None:
            return json.dumps(self.event_summary.to_payload(), ensure_ascii=False)
        if not self.extracted_events:
            return "None"
        return json.dumps(self.extracted_events, ensure_ascii=False)

    def format_relation_summary_log(self) -> str:
        if not self.relation_summary:
            return "None"
        return json.dumps(self.relation_summary, ensure_ascii=False)

    def format_role_belief_log(self) -> str:
        if not self.role_beliefs:
            return "None"
        lines = []
        for player, pdata in self.role_beliefs.items():
            likelihood_text = ", ".join(
                [f"{k}={pdata.get('role_levels', {}).get(k, 'uncertain')}" for k in ROLE_KEYS]
            )
            lines.append(
                f"{player}: {likelihood_text}; "
                f"top_role={pdata.get('top_role', 'uncertain')}; "
                f"confidence={pdata.get('confidence', 0.0)}; "
                f"status={pdata.get('status', 'hypothesis')}; "
                f"uncertainty={pdata.get('uncertainty_note', 'uncertain')}"
            )
        return "\n".join(lines)

    def format_behavior_belief_log(self) -> str:
        if not self.behavior_beliefs:
            return "None"
        lines = []
        for player, pdata in self.behavior_beliefs.items():
            lines.append(
                f"{player}: goal={pdata.get('current_goal', 'uncertain')}; "
                f"pattern={pdata.get('behavior_pattern', 'uncertain')}; "
                f"next={pdata.get('predicted_next_action', 'uncertain')}; "
                f"confidence={pdata.get('confidence', 0.0)}"
            )
        return "\n".join(lines)

    def format_first_order_belief_log(self) -> str:
        if not self.first_order_beliefs:
            return "None"
        lines = []
        for player, pdata in self.first_order_beliefs.items():
            role_payload = pdata.get("role_belief") or self._default_role_belief()
            behavior_payload = pdata.get("behavior_belief") or self._default_behavior_belief()
            role_levels = role_payload.get("role_levels", {})
            role_text = ", ".join([f"{k}={role_levels.get(k, 'uncertain')}" for k in ROLE_KEYS])
            lines.append(
                f"{player}: "
                f"role[top_role={role_payload.get('top_role', 'uncertain')}; confidence={role_payload.get('confidence', 0.0)}; "
                f"levels={role_text}; uncertainty={role_payload.get('uncertainty_note', 'uncertain')}] "
                f"behavior[goal={behavior_payload.get('current_goal', 'uncertain')}; "
                f"pattern={behavior_payload.get('behavior_pattern', 'uncertain')}; "
                f"next={behavior_payload.get('predicted_next_action', 'uncertain')}; "
                f"confidence={behavior_payload.get('confidence', 0.0)}]"
            )
        return "\n".join(lines)

    def format_second_order_belief_log(self) -> str:
        if not self.second_order_beliefs and not self.second_order_self_views:
            return "None"
        lines = []
        players = []
        seen = set()
        for source in list(self.second_order_beliefs.keys()) + list(self.second_order_self_views.keys()):
            if source not in seen:
                seen.add(source)
                players.append(source)
        for player in players:
            pdata = self.second_order_beliefs.get(player, {})
            lines.append(f"{player} believes:")
            self_view = self.second_order_self_views.get(player)
            if self_view:
                role_payload = self_view.get("role_belief") or self._default_role_belief()
                behavior_payload = self_view.get("behavior_belief") or self._default_behavior_belief()
                role_levels = role_payload.get("role_levels", {})
                role_text = ", ".join([f"{k}={role_levels.get(k, 'uncertain')}" for k in ROLE_KEYS])
                lines.append(
                    f"  self_view: role[top_role={role_payload.get('top_role', 'uncertain')}; "
                    f"confidence={role_payload.get('confidence', 0.0)}; levels={role_text}; "
                    f"uncertainty={role_payload.get('uncertainty_note', 'uncertain')}] "
                    f"behavior[goal={behavior_payload.get('current_goal', 'uncertain')}; "
                    f"pattern={behavior_payload.get('behavior_pattern', 'uncertain')}; "
                    f"next={behavior_payload.get('predicted_next_action', 'uncertain')}; "
                    f"confidence={behavior_payload.get('confidence', 0.0)}]"
                )
            for target, target_payload in (pdata or {}).items():
                role_payload = target_payload.get("role_belief") or self._default_role_belief()
                behavior_payload = target_payload.get("behavior_belief") or self._default_behavior_belief()
                role_levels = role_payload.get("role_levels", {})
                role_text = ", ".join([f"{k}={role_levels.get(k, 'uncertain')}" for k in ROLE_KEYS])
                lines.append(
                    f"  -> {target}: role[top_role={role_payload.get('top_role', 'uncertain')}; "
                    f"confidence={role_payload.get('confidence', 0.0)}; levels={role_text}; "
                    f"uncertainty={role_payload.get('uncertainty_note', 'uncertain')}] "
                    f"behavior[goal={behavior_payload.get('current_goal', 'uncertain')}; "
                    f"pattern={behavior_payload.get('behavior_pattern', 'uncertain')}; "
                    f"next={behavior_payload.get('predicted_next_action', 'uncertain')}; "
                    f"confidence={behavior_payload.get('confidence', 0.0)}]"
                )
        return "\n".join(lines)

    def format_rule_adjustment_log(self) -> str:
        if not self.rule_adjustments:
            return "None"
        lines = []
        for item in self.rule_adjustments[-16:]:
            update_text = ", ".join(
                [f"{k}={item.get('updates', {}).get(k, 'uncertain')}" for k in ROLE_KEYS]
            )
            lines.append(
                f"{item.get('player', 'n/a')}: {update_text}; reason={item.get('reason', '')}; "
                f"evidence={item.get('evidence', '')}"
            )
        return "\n".join(lines)

    def format_trace_log(self) -> str:
        if not self.trace:
            return "None"
        lines = []
        for item in self.trace[-16:]:
            changed = ", ".join(item.get("changed_fields", [])) if item.get("changed_fields") else "none"
            player = item.get("player") or "n/a"
            lines.append(
                f"{item.get('stage', 'unknown')}: player={player}; fields={changed}; reason={item.get('reason', '')}"
            )
        return "\n".join(lines)

    def prompt_summary(self) -> str:
        lines = []
        if self.event_summary is not None:
            payload = self.event_summary.to_payload()
            lines.append("Public Event Summary:")
            facts = payload.get("facts", {})
            compact = {
                "facts": facts,
                "relation_edges": payload.get("relation_edges", [])[-12:],
                "stats": payload.get("stats", {}),
            }
            lines.append(json.dumps(compact, ensure_ascii=False))
        if self.first_order_beliefs:
            lines.append("Strict First-Order Beliefs:")
            for player, pdata in self.first_order_beliefs.items():
                role_payload = pdata.get("role_belief") or self._default_role_belief()
                behavior_payload = pdata.get("behavior_belief") or self._default_behavior_belief()
                levels = role_payload.get("role_levels", {})
                level_text = ", ".join([f"{k}={levels.get(k, 'uncertain')}" for k in ROLE_KEYS])
                lines.append(
                    f"- {player}: role(top_role={role_payload.get('top_role', 'uncertain')}, "
                    f"confidence={role_payload.get('confidence', 0.0)}, levels={level_text}, "
                    f"uncertainty={role_payload.get('uncertainty_note', 'uncertain')}); "
                    f"behavior(goal={behavior_payload.get('current_goal', 'uncertain')}, "
                    f"pattern={behavior_payload.get('behavior_pattern', 'uncertain')}, "
                    f"next={behavior_payload.get('predicted_next_action', 'uncertain')}, "
                    f"confidence={behavior_payload.get('confidence', 0.0)})"
                )
        if self.second_order_beliefs or self.second_order_self_views:
            lines.append("Strict Second-Order Beliefs:")
            players = []
            seen = set()
            for source in list(self.second_order_beliefs.keys()) + list(self.second_order_self_views.keys()):
                if source not in seen:
                    seen.add(source)
                    players.append(source)
            for player in players:
                pdata = self.second_order_beliefs.get(player, {})
                lines.append(f"- {player} believes:")
                self_view = self.second_order_self_views.get(player)
                if self_view:
                    self_role = self_view.get("role_belief") or self._default_role_belief()
                    self_behavior = self_view.get("behavior_belief") or self._default_behavior_belief()
                    lines.append(
                        f"  {player} self_view: role(top_role={self_role.get('top_role', 'uncertain')}, "
                        f"confidence={self_role.get('confidence', 0.0)}, "
                        f"uncertainty={self_role.get('uncertainty_note', 'uncertain')}); "
                        f"behavior(goal={self_behavior.get('current_goal', 'uncertain')}, "
                        f"pattern={self_behavior.get('behavior_pattern', 'uncertain')}, "
                        f"next={self_behavior.get('predicted_next_action', 'uncertain')}, "
                        f"confidence={self_behavior.get('confidence', 0.0)})"
                    )
                targets = list((pdata or {}).items())[:4]
                if not targets:
                    lines.append("  no target-level second-order beliefs recorded.")
                    continue
                for target, target_payload in targets:
                    target_role = target_payload.get("role_belief") or self._default_role_belief()
                    target_behavior = target_payload.get("behavior_belief") or self._default_behavior_belief()
                    lines.append(
                        f"  {player} -> {target}: role(top_role={target_role.get('top_role', 'uncertain')}, "
                        f"confidence={target_role.get('confidence', 0.0)}, "
                        f"uncertainty={target_role.get('uncertainty_note', 'uncertain')}); "
                        f"behavior(goal={target_behavior.get('current_goal', 'uncertain')}, "
                        f"pattern={target_behavior.get('behavior_pattern', 'uncertain')}, "
                        f"next={target_behavior.get('predicted_next_action', 'uncertain')}, "
                        f"confidence={target_behavior.get('confidence', 0.0)})"
                    )
        if self.current_probe_plan:
            lines.append("Current Probe Plan:")
            lines.append(json.dumps(self.current_probe_plan, ensure_ascii=False))
        return "\n".join(lines)

    def to_decision_payload(self) -> dict:
        event_payload = self.event_summary.to_payload() if self.event_summary is not None else {}
        graph_payload = None
        if self.graph_summary is not None:
            graph_payload = asdict(self.graph_summary) if is_dataclass(self.graph_summary) else self.graph_summary
        return {
            "private_facts": self.private_facts,
            "event_summary": event_payload,
            "first_order_beliefs": self.first_order_beliefs,
            "second_order_beliefs": self.second_order_beliefs,
            "second_order_self_views": self.second_order_self_views,
            "role_beliefs": self.role_beliefs,
            "behavior_beliefs": self.behavior_beliefs,
            "graph_summary": graph_payload,
            "probe_gaps": self.probe_gaps,
            "probe_plan": self.current_probe_plan,
            "world_model_rollouts": self.last_world_model_rollouts,
            "final_action": self.current_final_action,
            "probe_intent": self.current_probe_intent,
            "rule_adjustments": self.rule_adjustments,
        }

    def _default_graph_gaps(self) -> List[dict]:
        graph_payload = None
        if self.graph_summary is not None:
            graph_payload = asdict(self.graph_summary) if is_dataclass(self.graph_summary) else self.graph_summary
        if not graph_payload:
            return []
        gaps = []
        for idx, item in enumerate(graph_payload.get("top_node_gaps", []) or []):
            player = str(item.get("player", "") or "")
            if player == self.agent_name:
                continue
            score = float(item.get("score", 0.0) or 0.0)
            gaps.append(
                {
                    "gap_id": f"node_gap_{player or idx}",
                    "gap_type": "node_gap",
                    "priority": round(score, 4),
                    "target_players": [player] if player else [],
                    "summary": f"{player} has a high node-level uncertainty score in the current belief graph.",
                }
            )
        for idx, item in enumerate(graph_payload.get("top_edge_gaps", []) or []):
            players = [str(x) for x in (item.get("edge", []) or []) if str(x)]
            if self.agent_name in players:
                continue
            score = float(item.get("score", 0.0) or 0.0)
            gaps.append(
                {
                    "gap_id": f"edge_gap_{'_'.join(players) or idx}",
                    "gap_type": "edge_gap",
                    "priority": round(score, 4),
                    "target_players": players,
                    "summary": f"The relation between {' and '.join(players) or 'unknown players'} is highly ambiguous in the current belief graph.",
                }
            )
        for idx, item in enumerate(graph_payload.get("top_local_conflicts", []) or []):
            nodes = [str(x) for x in (item.get("nodes", []) or []) if str(x)]
            if self.agent_name in nodes:
                continue
            score = float(item.get("score", 0.0) or 0.0)
            gaps.append(
                {
                    "gap_id": f"local_conflict_{'_'.join(nodes) or idx}",
                    "gap_type": "local_conflict",
                    "priority": round(score, 4),
                    "target_players": nodes,
                    "summary": f"A local conflict exists among {', '.join(nodes) if nodes else 'unknown players'} in the belief graph.",
                }
            )
        gaps.sort(key=lambda gap: float(gap.get("priority", 0.0) or 0.0), reverse=True)
        return gaps[:3]

    def to_memory_snapshot(self, include_graph: bool = False) -> dict:
        graph_payload = None
        graph_gaps: List[dict] = []
        if include_graph and self.graph_summary is not None:
            graph_payload = asdict(self.graph_summary) if is_dataclass(self.graph_summary) else self.graph_summary
            graph_gaps = list(self.probe_gaps or self._default_graph_gaps())
        return {
            "belief_state": self.to_decision_payload(),
            "belief_summary": self.prompt_summary(),
            "graph_summary": graph_payload,
            "graph_gaps": graph_gaps,
        }


