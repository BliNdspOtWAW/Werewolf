from __future__ import annotations

import json
import os
import pickle
import random
import re
import uuid
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from .world_model import SimpleWorldModel
from ..utils import build_wolf_private_coordination_payload


@dataclass
class MemoryContextSnapshot:
    belief_state: Dict[str, Any] = field(default_factory=dict)
    belief_summary: str = ""
    graph_summary: Optional[Dict[str, Any]] = None
    graph_gaps: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ProbeIntentRecord:
    gap_id: str = ""
    gap_information: str = ""
    target_players: List[str] = field(default_factory=list)
    strategy_type: str = ""
    strategy_id: str = ""
    probe_goal: str = ""
    public_utterance: str = ""
    private_rationale: str = ""


@dataclass
class PolicyMemoryResult:
    context_after: Optional[MemoryContextSnapshot] = None
    target_player_utterances: List[Dict[str, Any]] = field(default_factory=list)
    target_player_true_roles: List[Dict[str, Any]] = field(default_factory=list)
    all_player_true_roles: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class PolicyMemoryItem:
    memory_id: str
    game_id: int
    turn: int
    phase: str
    self_role: str
    alive_players: List[str]
    context_before: MemoryContextSnapshot
    utterance: str
    probe_intent: Optional[ProbeIntentRecord] = None
    result: Optional[PolicyMemoryResult] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class PolicyMemoryStore:
    def __init__(self, args):
        self.args = args
        self.root_dir = self._resolve_root_dir(args)
        os.makedirs(self.root_dir, exist_ok=True)
        self.store_path = os.path.join(self.root_dir, "policy_memory.pkl")
        self._items: List[PolicyMemoryItem] = self._load()

    @staticmethod
    def _resolve_root_dir(args) -> str:
        explicit = getattr(args, "policy_memory_dir", None) if args else None
        if explicit:
            return explicit
        legacy = getattr(args, "probe_memory_dir", None) if args else None
        if legacy:
            return legacy
        return os.path.normpath("./memory/policy")

    def _load(self) -> List[PolicyMemoryItem]:
        if not os.path.exists(self.store_path):
            return []
        try:
            with open(self.store_path, "rb") as f:
                loaded = pickle.load(f)
            if not isinstance(loaded, list):
                return []
            normalized = []
            for item in loaded:
                result = getattr(item, "result", None)
                legacy_context_after = getattr(item, "context_after", None)
                if result is None:
                    result = PolicyMemoryResult(context_after=legacy_context_after)
                    setattr(item, "result", result)
                elif getattr(result, "context_after", None) is None and legacy_context_after is not None:
                    result.context_after = legacy_context_after
                normalized.append(item)
            return normalized
        except Exception:
            return []

    def save(self):
        with open(self.store_path, "wb") as f:
            pickle.dump(self._items, f)

    @property
    def items(self) -> List[PolicyMemoryItem]:
        return list(self._items)

    def add_pending(self, item: PolicyMemoryItem):
        self._items = [existing for existing in self._items if existing.memory_id != item.memory_id]
        self._items.append(item)
        self.save()

    def get_latest_pending(self, agent_name: str) -> Optional[PolicyMemoryItem]:
        for item in reversed(self._items):
            if getattr(item, "result", None) is None and item.metadata.get("agent_name") == agent_name:
                return item
            result = getattr(item, "result", None)
            if (
                result is not None
                and getattr(result, "context_after", None) is None
                and item.metadata.get("agent_name") == agent_name
            ):
                return item
        return None

    def finalize_context_after(
        self,
        memory_id: str,
        context_after: MemoryContextSnapshot,
        target_player_utterances: Optional[List[Dict[str, Any]]] = None,
        target_player_true_roles: Optional[List[Dict[str, Any]]] = None,
        all_player_true_roles: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[PolicyMemoryItem]:
        for item in self._items:
            if item.memory_id == memory_id:
                result = getattr(item, "result", None) or PolicyMemoryResult()
                result.context_after = context_after
                if target_player_utterances is not None:
                    result.target_player_utterances = list(target_player_utterances or [])
                if target_player_true_roles is not None:
                    result.target_player_true_roles = list(target_player_true_roles or [])
                if all_player_true_roles is not None:
                    result.all_player_true_roles = list(all_player_true_roles or [])
                item.result = result
                self.save()
                return item
        return None

    def finalize_latest_pending(
        self,
        agent_name: str,
        context_after: MemoryContextSnapshot,
        target_player_utterances: Optional[List[Dict[str, Any]]] = None,
        target_player_true_roles: Optional[List[Dict[str, Any]]] = None,
        all_player_true_roles: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[PolicyMemoryItem]:
        item = self.get_latest_pending(agent_name)
        if item is None:
            return None
        return self.finalize_context_after(
            item.memory_id,
            context_after=context_after,
            target_player_utterances=target_player_utterances,
            target_player_true_roles=target_player_true_roles,
            all_player_true_roles=all_player_true_roles,
        )

    @staticmethod
    def _snapshot_to_query_text(snapshot: MemoryContextSnapshot, role: str = "", phase: str = "") -> str:
        belief_payload = snapshot.belief_state or {}
        belief_summary = snapshot.belief_summary or json.dumps(
            {
                "first_order_beliefs": belief_payload.get("first_order_beliefs", {}),
                "second_order_beliefs": belief_payload.get("second_order_beliefs", {}),
                "role_beliefs": belief_payload.get("role_beliefs", {}),
                "behavior_beliefs": belief_payload.get("behavior_beliefs", {}),
                "rule_adjustments": belief_payload.get("rule_adjustments", []),
            },
            ensure_ascii=False,
        )
        gap_text = " | ".join(
            [
                str(gap.get("summary", ""))
                for gap in list(snapshot.graph_gaps or [])[:3]
                if isinstance(gap, dict)
            ]
        )
        graph_bits = []
        graph_summary = snapshot.graph_summary or {}
        for key in ("top_node_gaps", "top_edge_gaps", "top_local_conflicts"):
            values = graph_summary.get(key, [])
            if values:
                graph_bits.append(f"{key}={json.dumps(values[:2], ensure_ascii=False)}")
        return (
            f"role={role}\n"
            f"phase={phase}\n"
            f"belief={belief_summary}\n"
            f"gaps={gap_text}\n"
            f"graph={' | '.join(graph_bits)}"
        ).strip()

    @staticmethod
    def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
        if a.numel() == 0 or b.numel() == 0:
            return 0.0
        denom = torch.norm(a) * torch.norm(b)
        if float(denom) <= 1e-8:
            return 0.0
        return float(torch.dot(a, b) / denom)

    @staticmethod
    def _overlap_score(current_gaps: List[Dict[str, Any]], memory_gaps: List[Dict[str, Any]]) -> float:
        current_tokens = {
            str(gap.get("gap_id", "")) or str(gap.get("summary", "")).lower()
            for gap in current_gaps or []
            if isinstance(gap, dict)
        }
        memory_tokens = {
            str(gap.get("gap_id", "")) or str(gap.get("summary", "")).lower()
            for gap in memory_gaps or []
            if isinstance(gap, dict)
        }
        if not current_tokens or not memory_tokens:
            return 0.0
        intersection = len(current_tokens.intersection(memory_tokens))
        union = len(current_tokens.union(memory_tokens))
        return intersection / max(union, 1)

    def retrieve_similar(
        self,
        snapshot: MemoryContextSnapshot,
        role: str,
        phase: str,
        embedding_model=None,
        topk: int = 3,
    ) -> List[PolicyMemoryItem]:
        completed_items = [
            item
            for item in self._items
            if getattr(getattr(item, "result", None), "context_after", None) is not None
            and item.probe_intent is not None
        ]
        if not completed_items:
            return []
        if embedding_model is None:
            return completed_items[:topk]

        query_text = self._snapshot_to_query_text(snapshot, role=role, phase=phase)
        query_embedding = torch.from_numpy(embedding_model.encode(query_text))
        scored = []
        for item in completed_items:
            item_text = self._snapshot_to_query_text(item.context_before, role=item.self_role, phase=item.phase)
            item_embedding = torch.from_numpy(embedding_model.encode(item_text))
            semantic = self._cosine_similarity(query_embedding, item_embedding)
            role_match = 1.0 if item.self_role == role else 0.0
            phase_match = 1.0 if item.phase == phase else 0.0
            gap_match = self._overlap_score(snapshot.graph_gaps, item.context_before.graph_gaps)
            final_score = semantic * 0.6 + role_match * 0.1 + phase_match * 0.1 + gap_match * 0.2
            scored.append((item, final_score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [item for item, _ in scored[:topk]]

    @staticmethod
    def build_memory_hints(items: List[PolicyMemoryItem]) -> List[Dict[str, Any]]:
        hints = []
        for item in items or []:
            probe_intent = item.probe_intent or ProbeIntentRecord()
            result = getattr(item, "result", None)
            after_context = getattr(result, "context_after", None)
            after_summary = ""
            if after_context is not None:
                after_summary = (
                    after_context.belief_summary
                    or json.dumps(after_context.belief_state, ensure_ascii=False)[:220]
                )[:220]
            before_summary = (
                item.context_before.belief_summary
                or json.dumps(item.context_before.belief_state, ensure_ascii=False)[:300]
            )[:300]
            hints.append(
                {
                    "memory_id": item.memory_id,
                    "similar_context": before_summary,
                    "gap_information": probe_intent.gap_information,
                    "target_players": list(probe_intent.target_players or []),
                    "probe_goal": probe_intent.probe_goal,
                    "public_utterance": getattr(probe_intent, "public_utterance", ""),
                    "private_rationale": getattr(probe_intent, "private_rationale", ""),
                    "result_hint": after_summary,
                }
            )
        return hints


class ProbePolicy:
    """
    Probe planner that optionally consumes graph gaps and retrieval memory.
    """

    def __init__(self, belief_state, memory_store: Optional[PolicyMemoryStore] = None):
        self.belief_state = belief_state
        self.memory_store = memory_store

    @staticmethod
    def _normalize_enabled_roles(raw_value) -> List[str]:
        if raw_value is None:
            return []
        if isinstance(raw_value, str):
            values = [part.strip().lower() for part in raw_value.split(",")]
            return [value for value in values if value]
        if isinstance(raw_value, (list, tuple, set)):
            return [str(item).strip().lower() for item in raw_value if str(item).strip()]
        return []

    @staticmethod
    def _sample_strategy_by_risk(strategies: List[Dict[str, Any]], arg=None) -> Dict[str, Any]:
        items = [item for item in (strategies or []) if isinstance(item, dict)]
        if not items:
            return {}
        low_w = float(getattr(arg, "probe_risk_low", 0.25) if arg is not None else 0.25)
        med_w = float(getattr(arg, "probe_risk_medium", 0.5) if arg is not None else 0.5)
        high_w = float(getattr(arg, "probe_risk_high", 0.25) if arg is not None else 0.25)
        weights = {"low": max(0.0, low_w), "medium": max(0.0, med_w), "high": max(0.0, high_w)}
        total = sum(weights.values())
        if total <= 0:
            weights = {"low": 0.25, "medium": 0.5, "high": 0.25}
            total = 1.0
        for key in list(weights.keys()):
            weights[key] = weights[key] / total
        present_by_risk = {}
        for item in items:
            risk = str(item.get("risk_level", "") or "").strip().lower()
            if risk and risk not in present_by_risk:
                present_by_risk[risk] = item
        if not present_by_risk:
            return items[0]
        positive = [(risk, item, weights.get(risk, 0.0)) for risk, item in present_by_risk.items() if weights.get(risk, 0.0) > 0]
        if not positive:
            return present_by_risk.get("medium") or next(iter(present_by_risk.values()))
        population = [item for _, item, _ in positive]
        pop_weights = [weight for _, _, weight in positive]
        return random.choices(population, weights=pop_weights, k=1)[0]

    @staticmethod
    def _coerce_snapshot(snapshot) -> MemoryContextSnapshot:
        if isinstance(snapshot, MemoryContextSnapshot):
            return snapshot
        if isinstance(snapshot, dict):
            return MemoryContextSnapshot(
                belief_state=dict(snapshot.get("belief_state", {}) or {}),
                belief_summary=str(snapshot.get("belief_summary", "")),
                graph_summary=snapshot.get("graph_summary"),
                graph_gaps=list(snapshot.get("graph_gaps", []) or []),
            )
        return MemoryContextSnapshot(belief_summary=str(snapshot or ""))

    @staticmethod
    def _graph_payload(graph_summary) -> Dict[str, Any]:
        if graph_summary is None:
            return {}
        return asdict(graph_summary) if is_dataclass(graph_summary) else dict(graph_summary)

    def extract_topk_gaps(self, topk: int = 3) -> List[Dict[str, Any]]:
        graph_payload = self._graph_payload(getattr(self.belief_state, "graph_summary", None))
        gaps: List[Dict[str, Any]] = []
        self_name = getattr(self.belief_state, "agent_name", "")

        for idx, item in enumerate(graph_payload.get("top_node_gaps", []) or []):
            player = str(item.get("player", "") or "")
            if player == self_name:
                continue
            score = float(item.get("score", 0.0) or 0.0)
            gaps.append(
                {
                    "gap_id": f"node_gap_{player or idx}",
                    "gap_type": "node_gap",
                    "priority": round(score, 4),
                    "target_players": [player] if player else [],
                    "summary": f"{player} has a high node-level uncertainty score in the current belief graph.",
                    "source_kind": "graph_node",
                    "payload": item,
                }
            )

        for idx, item in enumerate(graph_payload.get("top_edge_gaps", []) or []):
            edge = item.get("edge", []) or []
            players = [str(x) for x in edge if str(x)]
            if self_name in players:
                continue
            score = float(item.get("score", 0.0) or 0.0)
            gaps.append(
                {
                    "gap_id": f"edge_gap_{'_'.join(players) or idx}",
                    "gap_type": "edge_gap",
                    "priority": round(score, 4),
                    "target_players": players,
                    "summary": f"The relation between {' and '.join(players) or 'unknown players'} is highly ambiguous in the current belief graph.",
                    "source_kind": "graph_edge",
                    "payload": item,
                }
            )

        for idx, item in enumerate(graph_payload.get("top_local_conflicts", []) or []):
            nodes = [str(x) for x in (item.get("nodes", []) or []) if str(x)]
            if self_name in nodes:
                continue
            score = float(item.get("score", 0.0) or 0.0)
            gaps.append(
                {
                    "gap_id": f"local_conflict_{'_'.join(nodes) or idx}",
                    "gap_type": "local_conflict",
                    "priority": round(score, 4),
                    "target_players": nodes,
                    "summary": f"A local conflict exists among {', '.join(nodes) if nodes else 'unknown players'} in the belief graph.",
                    "source_kind": "graph_local_conflict",
                    "payload": item,
                }
            )

        gaps.sort(key=lambda gap: float(gap.get("priority", 0.0) or 0.0), reverse=True)
        return gaps[:topk]

    @staticmethod
    def _default_probe_focus(
        belief_summary: str,
        gaps: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if gaps:
            gap = gaps[0]
            target_players = [str(player) for player in (gap.get("target_players", []) or []) if str(player)]
            target_phrase = ", ".join(target_players) if target_players else "the most uncertain player"
            return {
                "gap_id": gap.get("gap_id", ""),
                "gap_information": gap.get("summary", ""),
                "target_players": target_players,
                "probe_goal": f"Reduce uncertainty around {target_phrase} by eliciting a more specific and testable explanation.",
            }
        return {
            "gap_id": "",
            "gap_information": belief_summary[:240],
            "target_players": [],
            "probe_goal": "Elicit more specific information that reduces ambiguity in the current belief state.",
        }

    @staticmethod
    def _fallback_strategy_candidates(focus: Dict[str, Any]) -> List[Dict[str, Any]]:
        targets = [str(player) for player in (focus.get("target_players", []) or []) if str(player)]
        target_phrase = ", ".join(targets) if targets else "the key uncertain player"
        goal = str(focus.get("probe_goal", "") or "Reduce uncertainty by extracting a clearer stance.")
        return [
            {
                "strategy_id": "s_low",
                "strategy_type": "commitment_probe",
                "risk_level": "low",
                "target_players": targets,
                "probe_goal": goal,
                "public_utterance": f"{target_phrase}, give me a concrete read, a forced vote, and one condition that would make you change your mind.",
                "private_rationale": "Low-risk commitment probe that keeps flexibility while forcing a testable stance.",
            },
            {
                "strategy_id": "s_medium",
                "strategy_type": "relationship_or_claim_pressure",
                "risk_level": "medium",
                "target_players": targets,
                "probe_goal": goal,
                "public_utterance": f"{target_phrase}, explain the suspicious inconsistency or relationship here, and choose between the two concrete lines in front of you-no hedging.",
                "private_rationale": "Medium-risk public pressure line that creates accountability and reveals whether their story holds up under forced alternatives.",
            },
            {
                "strategy_id": "s_high",
                "strategy_type": "role_conflict_or_fake_claim",
                "risk_level": "high",
                "target_players": targets,
                "probe_goal": goal,
                "public_utterance": f"I'm willing to make this a role/claim confrontation if needed: {target_phrase}, react right now and give a hard public position-no soft fence-sitting.",
                "private_rationale": "High-risk confrontation line meant to force an immediate reaction, trigger counter-positioning, and surface alignment-revealing commitments.",
            },
        ]

    @staticmethod
    def _normalize_target_players(value) -> List[str]:
        def canonicalize_player_name(text: str) -> str:
            raw = str(text or "").strip()
            if not raw:
                return ""
            raw = re.sub(r"\s+", " ", raw)
            match = re.fullmatch(r"(?i)player[\s_-]*(\d+)", raw)
            if match:
                return f"Player {int(match.group(1))}"
            return raw

        if value is None:
            return []
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return []
            if text.startswith("[") and text.endswith("]"):
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, list):
                        normalized = [canonicalize_player_name(item) for item in parsed if str(item).strip()]
                        return [item for item in normalized if item]
                except Exception:
                    pass
            split_players = re.findall(r"(?i)player[\s_-]*\d+", text, re.IGNORECASE)
            if split_players:
                normalized = [canonicalize_player_name(player) for player in split_players]
                return [item for item in normalized if item]
            canonical = canonicalize_player_name(text)
            return [canonical] if canonical else []
        if isinstance(value, (list, tuple, set)):
            normalized = []
            for item in value:
                text = canonicalize_player_name(item)
                if text:
                    normalized.append(text)
            return normalized
        text = canonicalize_player_name(value)
        return [text] if text else []

    @staticmethod
    def _build_legal_actions(task_content: str, alives) -> List[str]:
        match = re.search(r"\[([^\]]+)\]", task_content or "")
        if match:
            return [opt.strip() for opt in match.group(1).split(",") if opt.strip()]
        return [player for player in (alives or []) if player and player != "pass"]

    def generate_probe_strategies(
        self,
        backend,
        arg,
        global_prompt: str,
        role: str,
        turn: int,
        day_night: str,
        belief_payload: Dict[str, Any],
        fallback_belief_summary: str,
        gaps: List[Dict[str, Any]],
        memory_hints: List[Dict[str, Any]],
        graph_enabled: bool,
    ) -> Dict[str, Any]:
        focus = self._default_probe_focus(fallback_belief_summary, gaps)
        payload = {
            "role": role,
            "turn": turn,
            "phase": day_night,
            "belief_state": belief_payload,
            "top_graph_gaps": gaps if graph_enabled else [],
            "probe_focus": focus,
            "memory_hints": memory_hints,
        }
        request = [
            {
                "role": "system",
                "content": (
                    (global_prompt.strip() + "\n\n" if global_prompt else "")
                    + self.belief_state.role_desc
                    + "\n\nYou are generating probe strategy rollout candidates for a werewolf agent. "
                    + "Generate exactly 3 distinct candidate probe strategies for the current turn. "
                    + "Use the provided structured belief state as the main context. "
                    + "Pay explicit attention to both first-order beliefs and second-order beliefs when choosing whom to probe and what reaction to elicit. "
                    + "Use graph gaps if provided; otherwise reason directly from the belief state. "
                    + "You must return exactly one low-risk strategy, one medium-risk strategy, and one high-risk strategy. "
                    + "They should be meaningfully different, not three paraphrases of the same question. "
                    + "Each strategy must include both a natural public_utterance that could be said aloud in the game and a private_rationale describing the internal purpose of the strategy. "
                    + "The public_utterance must be natural public speech only, not meta commentary, not instructions to yourself, and not hidden notes like 'watch for' or 'track'. "
                    + "Make the public_utterance sound like a real player speaking at the table, not like a strategic memo or policy document. Prefer concise, conversational language. Avoid overly abstract terms like 'framework', 'pressure vote', 'claim discipline', or other analytical jargon unless a real player would naturally say them in context. "
                    + "The private_rationale may describe what reaction you want to provoke or what you plan to learn. "
                    + "Return exactly one valid JSON object and nothing else."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Generate exactly 3 brief candidate probe strategies for this turn: one low-risk, one medium-risk, and one high-risk. "
                    "Return JSON only in this shape: "
                    '{"strategies":[{"strategy_id":"...","strategy_type":"...","risk_level":"low|medium|high","target_players":["..."],"probe_goal":"...","public_utterance":"...","private_rationale":"..."}]}'
                    "\n\nInput:\n"
                    + json.dumps(payload, ensure_ascii=False)
                ),
            },
        ]
        conn_method = getattr(arg, "use_api_server", 0) if arg else 0
        response = backend._get_response(request, conn_method, max_tokens=260, T=0.2)
        schema_hint = '{"strategies":[{"strategy_id":"...","strategy_type":"...","risk_level":"low|medium|high","target_players":["..."],"probe_goal":"...","public_utterance":"...","private_rationale":"..."}]}'
        parsed = SimpleWorldModel._repair_structure(
            SimpleWorldModel._parse_structured_response(backend, arg, response, schema_hint),
            backend=backend,
        )
        if not isinstance(parsed, dict):
            parsed = {}
        strategies = []
        for idx, item in enumerate(parsed.get("strategies", []) or []):
            if not isinstance(item, dict):
                continue
            candidate = dict(item)
            candidate["strategy_id"] = str(candidate.get("strategy_id", "") or f"s{idx + 1}")
            candidate["strategy_type"] = str(candidate.get("strategy_type", "") or "")
            risk_level = str(candidate.get("risk_level", "") or "").strip().lower()
            if risk_level not in {"low", "medium", "high"}:
                risk_level = ""
            candidate["risk_level"] = risk_level
            candidate["target_players"] = self._normalize_target_players(
                candidate.get("target_players", candidate.get("target_player"))
            )
            candidate.pop("target_player", None)
            candidate.pop("probe_method", None)
            candidate["probe_goal"] = str(candidate.get("probe_goal", "") or focus.get("probe_goal", ""))
            candidate["public_utterance"] = str(candidate.get("public_utterance", "") or "")
            candidate["private_rationale"] = str(candidate.get("private_rationale", "") or "")
            if not candidate.get("target_players"):
                candidate["target_players"] = list(focus.get("target_players", []) or [])
            if candidate.get("public_utterance"):
                strategies.append(candidate)
        if not strategies:
            strategies = self._fallback_strategy_candidates(focus)
        normalized = []
        by_risk = {str(item.get("risk_level", "")): item for item in strategies if isinstance(item, dict)}
        fallback_by_risk = {str(item.get("risk_level", "")): item for item in self._fallback_strategy_candidates(focus)}
        for risk in ("low", "medium", "high"):
            chosen = by_risk.get(risk) or fallback_by_risk.get(risk)
            if not chosen:
                continue
            normalized.append(chosen)
        return {
            "gap_id": focus.get("gap_id", ""),
            "gap_information": focus.get("gap_information", ""),
            "target_players": list(focus.get("target_players", []) or []),
            "probe_goal": focus.get("probe_goal", ""),
            "strategies": normalized[:3],
        }

    @staticmethod
    def _fallback_focal_actions(
        probe_target: List[str],
        probe_goal: str,
        choice_task: bool,
        legal_actions: List[str],
    ) -> Dict[str, Any]:
        targets = [str(player) for player in (probe_target or []) if str(player)]
        target_text = ", ".join(targets) if targets else "the key uncertain players"
        goal = str(probe_goal or "Reduce uncertainty by forcing clearer commitments.")
        if choice_task:
            action = legal_actions[0] if legal_actions else "pass"
            return {
                "probe_target": targets,
                "probe_goal": goal,
                "reason": "Fallback vote-style probe plan when structured generation fails.",
                "final_action": {
                    "action_text": action,
                    "inner_rationale": f"Use a legal vote action while still pursuing probe goal: {goal}",
                },
                "candidate_actions": [
                    {
                        "action_id": "a1",
                        "action_text": legal_actions[0] if legal_actions else action,
                        "inner_rationale": f"Direct vote pressure on {legal_actions[0] if legal_actions else 'the most suspicious target'}.",
                    },
                    {
                        "action_id": "a2",
                        "action_text": legal_actions[1] if len(legal_actions) > 1 else action,
                        "inner_rationale": f"Alternative legal vote to compare downstream belief shifts while keeping probe target {target_text} in focus.",
                    },
                    {
                        "action_id": "a3",
                        "action_text": legal_actions[2] if len(legal_actions) > 2 else action,
                        "inner_rationale": f"Third legal vote option that still serves the probe goal: {goal}",
                    },
                ],
            }
        return {
            "probe_target": targets,
            "probe_goal": goal,
            "reason": "Fallback probe plan built from the most uncertain current gap.",
            "final_action": {
                "action_text": f"{target_text}, give me a concrete read, a preferred vote, and the one fact that would make you change your mind.",
                "inner_rationale": "Direct commitment-forcing line that creates a testable public stance.",
            },
            "candidate_actions": [
                {
                    "action_id": "a1",
                    "action_text": f"{target_text}, give me a concrete read, a preferred vote, and the one fact that would make you change your mind.",
                    "inner_rationale": "Low-conflict commitment probe.",
                },
                {
                    "action_id": "a2",
                    "action_text": f"{target_text}, stop hedging and choose between the two main lines on the table right now.",
                    "inner_rationale": "Forced-choice pressure to expose alignment.",
                },
                {
                    "action_id": "a3",
                    "action_text": f"{target_text}, if your story is consistent, walk us through exactly why your current position should survive one more round of scrutiny.",
                    "inner_rationale": "Narrative-stability probe that aims to surface contradictions.",
                },
            ],
        }

    def generate_focal_probe_plan(
        self,
        backend,
        arg,
        global_prompt: str,
        role: str,
        turn: int,
        day_night: str,
        task_content: str,
        choice_task: bool,
        legal_actions: List[str],
        belief_payload: Dict[str, Any],
        fallback_belief_summary: str,
        gaps: List[Dict[str, Any]],
        wolf_private_coordination: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        focus = self._default_probe_focus(fallback_belief_summary, gaps)
        payload = {
            "role": role,
            "turn": turn,
            "phase": day_night,
            "moderator_request": task_content,
            "choice_task": bool(choice_task),
            "legal_actions": list(legal_actions or []),
            "belief_state": belief_payload,
            "gap_information": gaps,
            "default_probe_focus": focus,
        }
        if wolf_private_coordination:
            payload["wolf_private_coordination"] = wolf_private_coordination
        schema_hint, request = self.build_focal_probe_request(payload, global_prompt)
        conn_method = getattr(arg, "use_api_server", 0) if arg else 0
        response = backend._get_response(request, conn_method, max_tokens=500, T=0.2)
        parsed = SimpleWorldModel._repair_structure(
            SimpleWorldModel._parse_structured_response(backend, arg, response, schema_hint),
            backend=backend,
        )
        if not isinstance(parsed, dict):
            parsed = {}

        probe_target = self._normalize_target_players(parsed.get("probe_target"))
        if not probe_target:
            probe_target = list(focus.get("target_players", []) or [])
        probe_goal = str(parsed.get("probe_goal", "") or focus.get("probe_goal", ""))
        reason = str(parsed.get("reason", "") or "")

        def normalize_action(item, fallback_id: str):
            if not isinstance(item, dict):
                return None
            action_text = str(item.get("action_text", "") or "").strip()
            inner_rationale = str(item.get("inner_rationale", "") or "").strip()
            action_id = str(item.get("action_id", "") or fallback_id)
            if not action_text:
                return None
            if choice_task:
                matched = action_text if action_text in legal_actions else ""
                if not matched:
                    lowered = action_text.lower()
                    matched = next((opt for opt in legal_actions if opt.lower() == lowered), "")
                if not matched:
                    return None
                action_text = matched
            return {
                "action_id": action_id,
                "action_text": action_text,
                "inner_rationale": inner_rationale or "Probe-driven action aligned with the current uncertainty gap.",
            }

        candidate_actions = []
        for idx, item in enumerate(parsed.get("candidate_actions", []) or []):
            normalized = normalize_action(item, f"a{idx + 1}")
            if normalized:
                candidate_actions.append(normalized)

        fallback = self._fallback_focal_actions(
            probe_target=probe_target,
            probe_goal=probe_goal,
            choice_task=choice_task,
            legal_actions=legal_actions,
        )
        if not candidate_actions:
            candidate_actions = list(fallback["candidate_actions"])
        if len(candidate_actions) < 3:
            existing_texts = {str(item.get("action_text", "")) for item in candidate_actions}
            for item in fallback["candidate_actions"]:
                if str(item.get("action_text", "")) in existing_texts:
                    continue
                candidate_actions.append(dict(item))
                existing_texts.add(str(item.get("action_text", "")))
                if len(candidate_actions) >= 3:
                    break
        candidate_actions = candidate_actions[:3]

        return {
            "gap_information": gaps,
            "probe_target": probe_target,
            "probe_goal": probe_goal,
            "reason": reason or fallback["reason"],
            "candidate_actions": candidate_actions,
        }

    def build_focal_probe_request(
        self,
        payload: Dict[str, Any],
        global_prompt: str,
    ) -> Tuple[str, List[Dict[str, str]]]:
        schema_hint = (
            '{"probe_target":["..."],"probe_goal":"...","reason":"...",'
            '"candidate_actions":[{"action_id":"a1","action_text":"...","inner_rationale":"..."},'
            '{"action_id":"a2","action_text":"...","inner_rationale":"..."},'
            '{"action_id":"a3","action_text":"...","inner_rationale":"..."}]}'
        )
        request = [
            {
                "role": "system",
                "content": (
                    (global_prompt.strip() + "\n\n" if global_prompt else "")
                    + self.belief_state.role_desc
                    + "\n\nYou are designing a focal-agent probe plan for a werewolf player. "
                    + "Use the provided structured belief state and gap information to infer the best probe target and probe goal. "
                    + "Then generate several final-form candidate actions directly. Each candidate action must already be the actual public utterance or legal vote, plus an inner rationale explaining why it is useful and what effect it aims to cause. "
                    + "These are exploratory candidates, not the final commitment yet. Do not overconsider the consequences of the act. "
                    + "Your job at this stage is to propose plausible options for later rollout and selection, especially make more strategic choices. "
                    + "If wolf_private_coordination is provided, treat it as the private wolf-team plan from the night and use it as high-priority strategic context distinct from the public conversation. "
                    + "Prefer candidates that may include an identity operation such as a fake Seer claim, a fake power-role claim, or another deliberate public role-positioning move. "
                    + "All candidates center around the same probe target. "
                    + "Do not output abstract plans, action labels, or realizations. The action_text must itself be the final public expression. "
                    + "When choice_task is true, every action_text must be exactly one legal choice from legal_actions. "
                    + "When choice_task is false, action_text must be a natural public utterance that could be spoken directly at the table. "
                    + "Return exactly one JSON object and nothing else."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Infer probe_target and probe_goal from the provided gap information, then generate exactly 3 candidate_actions. "
                    "Candidate actions should be exploratory options for later rollout and final selection, not the final decision yet. "
                    "All candidates center around the same probe target. "
                    "Return JSON only in this shape: "
                    + schema_hint
                    + "\n\nInput:\n"
                    + json.dumps(payload, ensure_ascii=False)
                ),
            },
        ]
        return schema_hint, request

    def run(
        self,
        backend,
        arg,
        global_prompt: str,
        role: str,
        turn: int,
        day_night: str,
        alives,
        msgs,
        context_snapshot: MemoryContextSnapshot,
        graph_enabled: bool,
        memory_enabled: bool,
        topk: int = 3,
    ):
        context_snapshot = self._coerce_snapshot(context_snapshot)
        gaps = self.extract_topk_gaps(topk=topk) if graph_enabled else []
        self.belief_state.set_probe_gaps(gaps)
        memory_hints: List[Dict[str, Any]] = []
        belief_payload = self.belief_state.to_decision_payload()
        if memory_enabled and self.memory_store is not None:
            embedding_model = getattr(msgs, "model_sym", None) if msgs is not None else None
            similar = self.memory_store.retrieve_similar(
                context_snapshot,
                role=role,
                phase=day_night,
                embedding_model=embedding_model,
                topk=3,
            )
            memory_hints = self.memory_store.build_memory_hints(similar)
        probe_plan = self.generate_probe_strategies(
            backend=backend,
            arg=arg,
            global_prompt=global_prompt,
            role=role,
            turn=turn,
            day_night=day_night,
            belief_payload=belief_payload,
            fallback_belief_summary=context_snapshot.belief_summary,
            gaps=gaps,
            memory_hints=memory_hints,
            graph_enabled=graph_enabled,
        )
        strategies = list(probe_plan.get("strategies", []) or [])
        enabled_roles = self._normalize_enabled_roles(getattr(arg, "probe_enabled_roles", None) if arg is not None else None)
        if enabled_roles and str(role or "").strip().lower() not in enabled_roles:
            self.belief_state.set_probe_intent(None)
            return {
                "probe_gaps": gaps,
                "probe_intent": None,
                "probe_strategies": [],
                "memory_hints": memory_hints,
            }
        selected_strategy = self._sample_strategy_by_risk(strategies, arg=arg)
        probe_intent = {
            "gap_id": probe_plan.get("gap_id", ""),
            "gap_information": probe_plan.get("gap_information", ""),
            "target_players": list(selected_strategy.get("target_players", probe_plan.get("target_players", [])) or []),
            "strategy_type": str(selected_strategy.get("strategy_type", "")),
            "strategy_id": str(selected_strategy.get("strategy_id", "s1")),
            "probe_goal": str(selected_strategy.get("probe_goal", probe_plan.get("probe_goal", ""))),
            "public_utterance": str(selected_strategy.get("public_utterance", "")),
            "private_rationale": str(selected_strategy.get("private_rationale", "")),
            "strategy_candidates": strategies,
        }
        memory_id = f"policy_{uuid.uuid4().hex[:12]}"
        probe_intent["memory_id"] = memory_id
        probe_intent["memory_hints"] = memory_hints
        self.belief_state.set_probe_intent(probe_intent)
        return {
            "probe_gaps": gaps,
            "probe_intent": probe_intent,
            "probe_strategies": strategies,
            "memory_hints": memory_hints,
        }

    def run_focal(
        self,
        backend,
        arg,
        global_prompt: str,
        role: str,
        turn: int,
        day_night: str,
        alives,
        task_content: str,
        context_snapshot: MemoryContextSnapshot,
        graph_enabled: bool,
        topk: int = 3,
        observation=None,
        agent_name: str = "",
    ):
        context_snapshot = self._coerce_snapshot(context_snapshot)
        gaps = self.extract_topk_gaps(topk=topk) if graph_enabled else []
        self.belief_state.set_probe_gaps(gaps)
        self.belief_state.set_probe_intent(None)

        legal_actions = self._build_legal_actions(task_content, alives)
        choice_task = bool(legal_actions and re.search(r"\[([^\]]+)\]", task_content or ""))
        wolf_private_coordination = build_wolf_private_coordination_payload(
            observation=observation,
            agent_name=agent_name or getattr(self.belief_state, "agent_name", ""),
            role=role,
        )
        probe_plan = self.generate_focal_probe_plan(
            backend=backend,
            arg=arg,
            global_prompt=global_prompt,
            role=role,
            turn=turn,
            day_night=day_night,
            task_content=task_content,
            choice_task=choice_task,
            legal_actions=legal_actions if choice_task else [],
            belief_payload=self.belief_state.to_decision_payload(),
            fallback_belief_summary=context_snapshot.belief_summary,
            gaps=gaps,
            wolf_private_coordination=wolf_private_coordination,
        )
        self.belief_state.set_probe_plan(probe_plan)
        return {
            "probe_gaps": gaps,
            "probe_plan": probe_plan,
        }
