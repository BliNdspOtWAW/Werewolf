import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import json
import re

from .belief import BeliefHeuristicRuleAdjuster, ROLE_KEYS
from .events import EventSummaryExtractor
from ..prompts import (
    build_behavior_inference_system_prompt,
    build_behavior_inference_user_prompt,
    build_incremental_behavior_inference_user_prompt,
    build_incremental_identity_analysis_user_prompt,
    build_incremental_second_order_belief_user_prompt,
    build_identity_analysis_system_prompt,
    build_identity_analysis_user_prompt,
    build_second_order_belief_system_prompt,
    build_second_order_belief_user_prompt,
)


class RoleInferencePolicy:
    def __init__(self, belief_state):
        self.belief_state = belief_state
        self.event_extractor = EventSummaryExtractor()
        self.rule_adjuster = BeliefHeuristicRuleAdjuster(belief_state)

    @staticmethod
    def _clean_response(text: str) -> str:
        text = re.sub(r"^\s*(\[)?[a-zA-Z0-9\s]*(\])?:\s*", "", text or "")
        text = re.sub(r"<EOS>$", "", text).strip()
        text = text.replace("**", "").strip("`")
        return text

    @staticmethod
    def _parse_level(text: str, key: str) -> str:
        pattern = rf"(?im)^\s*[-*]?\s*{re.escape(key)}\s*(?::|=|-)?\s*(high|medium|low)\s*$"
        m = re.search(pattern, text)
        return m.group(1).lower() if m else "uncertain"

    @staticmethod
    def _parse_field(text: str, label: str) -> str:
        pattern = rf"(?im)^\s*[-*]?\s*{re.escape(label)}\s*(?::|=|-)?\s*(.+?)\s*$"
        m = re.search(pattern, text)
        return m.group(1).strip() if m else "uncertain"

    @staticmethod
    def _normalize_top_role(value: str) -> str:
        lowered = str(value or "").strip().lower()
        for role in ROLE_KEYS:
            if role in lowered:
                return role
        return "uncertain"

    @staticmethod
    def _parse_confidence(value: str) -> float:
        text = str(value or "").strip()
        match = re.search(r"([01](?:\.\d+)?|\d{1,3}(?:\.\d+)?)", text)
        if not match:
            return 0.5
        parsed = float(match.group(1))
        if parsed > 1.0:
            parsed = parsed / 100.0
        return max(0.0, min(1.0, parsed))

    @staticmethod
    def _build_uncertain_role_levels() -> dict:
        return {key: "uncertain" for key in ROLE_KEYS}

    @staticmethod
    def _with_role_override(base_levels: dict, overrides: dict) -> dict:
        merged = {key: str((base_levels or {}).get(key, "uncertain")).lower() for key in ROLE_KEYS}
        for key, value in (overrides or {}).items():
            if key in ROLE_KEYS:
                merged[key] = str(value).lower()
        return merged

    @staticmethod
    def _extract_json_block(text: str):
        if not text:
            return {}
        text = str(text).strip()
        candidates = [text]
        fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
        candidates.extend(fenced)
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            candidates.append(match.group(0))
        for candidate in candidates:
            normalized = candidate.strip().strip("`").strip()
            try:
                parsed = json.loads(normalized)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                try:
                    parsed = ast.literal_eval(normalized)
                    if isinstance(parsed, dict):
                        return parsed
                except Exception:
                    continue
        return {}

    def _normalize_second_order_role_payload(self, payload: dict, fallback_note: str = "uncertain") -> dict:
        role_levels = {
            key: str((payload or {}).get("role_levels", {}).get(key, "uncertain")).lower()
            for key in ROLE_KEYS
        }
        top_role = self._normalize_top_role((payload or {}).get("top_role", "uncertain"))
        uncertainty_note = str((payload or {}).get("uncertainty_note", fallback_note) or fallback_note)
        status = str((payload or {}).get("status", "hypothesis") or "hypothesis")
        return {
            "role_levels": role_levels,
            "top_role": top_role,
            "uncertainty_note": uncertainty_note,
            "status": status,
        }

    def _normalize_second_order_behavior_payload(self, payload: dict, fallback_goal: str = "uncertain") -> dict:
        confidence = self._parse_confidence((payload or {}).get("confidence", 0.0))
        return {
            "current_goal": str((payload or {}).get("current_goal", fallback_goal) or fallback_goal),
            "behavior_pattern": str((payload or {}).get("behavior_pattern", "uncertain") or "uncertain"),
            "predicted_next_action": str((payload or {}).get("predicted_next_action", "uncertain") or "uncertain"),
            "confidence": confidence,
        }

    def _build_second_order_self_result_from_first_order(self, observer: str) -> dict:
        bs = self.belief_state
        observer_first_order = bs.first_order_beliefs.get(
            observer,
            {"role_belief": bs._default_role_belief(), "behavior_belief": bs._default_behavior_belief()},
        )
        observer_role = observer_first_order.get("role_belief") or bs._default_role_belief()
        observer_behavior = observer_first_order.get("behavior_belief") or bs._default_behavior_belief()
        return {
            "role_payload": {
                "role_levels": observer_role.get("role_levels", self._build_uncertain_role_levels()),
                "top_role": observer_role.get("top_role", "uncertain"),
                "uncertainty_note": f"Estimated {observer}'s self-view from first-order prior.",
                "status": "hypothesis",
            },
            "behavior_payload": {
                "current_goal": observer_behavior.get("current_goal", "uncertain"),
                "behavior_pattern": observer_behavior.get("behavior_pattern", "uncertain"),
                "predicted_next_action": observer_behavior.get("predicted_next_action", "uncertain"),
                "confidence": min(float(observer_behavior.get("confidence", 0.0) or 0.0), 0.6),
            },
            "evidence": [
                {"type": "second_order_self_fill", "summary": f"Filled {observer}'s self-view from first-order prior."}
            ],
        }

    def _build_relation_maps(self):
        bs = self.belief_state
        relation_summary = getattr(bs, "relation_summary", {}) or {}
        suspect_map = {}
        defend_map = {}

        for item in relation_summary.get("suspects", []) or []:
            source = item.get("source")
            target = item.get("target")
            if source and target:
                suspect_map.setdefault(source, set()).add(target)
        for key in ("defends", "supports", "positives", "follows"):
            for item in relation_summary.get(key, []) or []:
                source = item.get("source")
                target = item.get("target")
                if source and target:
                    defend_map.setdefault(source, set()).add(target)
        return suspect_map, defend_map

    @staticmethod
    def _unique_player_mentions(text: str, candidates) -> list:
        if not text:
            return []
        seen = set()
        ordered = []
        for player in candidates or []:
            if player in text and player not in seen:
                seen.add(player)
                ordered.append(player)
        return ordered

    @staticmethod
    def _cap_recent(entries, limit: int = 8):
        return list(entries or [])[-limit:]

    def _latest_message_from_speaker(self, speaker_name: str):
        for msg in reversed(self.belief_state.history_messages or []):
            if getattr(msg, "agent_name", None) == speaker_name:
                return msg
        return None

    def _build_public_utterance_patch(self, speaker_name: str, turn, day_night: str, alives=None) -> dict:
        bs = self.belief_state
        latest = self._latest_message_from_speaker(speaker_name)
        utterance = self._clean_response(bs.message_content(latest)) if latest is not None else ""
        roster = [p for p in ([bs.agent_name] + list(alives or bs.players or [])) if p and p != "pass"]
        mentioned_targets = [p for p in self._unique_player_mentions(utterance, roster) if p != speaker_name]
        lowered = utterance.lower()
        suspicion_markers = ["suspect", "suspicious", "wolf", "werewolf", "liar", "fake", "vote", "execute", "eliminate"]
        defense_markers = ["trust", "defend", "support", "agree", "innocent", "villager", "protect"]
        suspect_targets = list(mentioned_targets) if any(marker in lowered for marker in suspicion_markers) else []
        defend_targets = list(mentioned_targets) if any(marker in lowered for marker in defense_markers) else []
        vote_targets = []
        if "vote" in lowered or "eliminate" in lowered or "execute" in lowered:
            vote_targets = list(mentioned_targets[:1])
        claimed_role = bs.extract_self_claimed_role(utterance)
        return {
            "speaker": speaker_name,
            "utterance": utterance,
            "turn": turn,
            "day_night": day_night,
            "mentioned_targets": mentioned_targets,
            "suspect_targets": suspect_targets,
            "defend_targets": defend_targets,
            "vote_targets": vote_targets,
            "claimed_role": claimed_role,
        }

    def _apply_public_utterance_patch(self, patch: dict, turn, day_night: str, alives=None):
        bs = self.belief_state
        public_facts = dict(bs.public_facts or {})
        public_facts["turn"] = turn
        public_facts["day_night"] = day_night
        public_facts["alive_players"] = [p for p in (alives or public_facts.get("alive_players", []) or []) if p != "pass"]

        claims = list(public_facts.get("claims", []) or [])
        public_claims = list(public_facts.get("public_claims", []) or [])
        accusations = list(public_facts.get("accusations", []) or [])
        vote_intents = list(public_facts.get("vote_intents", []) or [])

        speaker = patch.get("speaker")
        utterance = patch.get("utterance", "")
        turn_value = patch.get("turn", turn)
        claimed_role = patch.get("claimed_role")
        if claimed_role:
            claim_item = {
                "actor": speaker,
                "target": speaker,
                "role": claimed_role,
                "evidence_text": utterance,
                "turn": turn_value,
            }
            claims.append(claim_item)
            public_claims.append(
                {
                    "player": speaker,
                    "claim": utterance,
                    "turn": turn_value,
                    "claimed_role": claimed_role,
                }
            )
        for target in patch.get("suspect_targets", []) or []:
            accusations.append(
                {
                    "actor": speaker,
                    "target": target,
                    "evidence_text": utterance,
                    "turn": turn_value,
                }
            )
        for target in patch.get("vote_targets", []) or []:
            vote_intents.append(
                {
                    "actor": speaker,
                    "target": target,
                    "evidence_text": utterance,
                    "turn": turn_value,
                }
            )

        public_facts["claims"] = self._cap_recent(claims)
        public_facts["public_claims"] = self._cap_recent(public_claims)
        public_facts["accusations"] = self._cap_recent(accusations)
        public_facts["vote_intents"] = self._cap_recent(vote_intents)
        bs.public_facts = public_facts

        relation_summary = dict(bs.relation_summary or {})
        for key in ("suspects", "defends", "supports", "positives", "negatives", "follows", "coordination_signals", "opposes"):
            relation_summary.setdefault(key, [])
        for target in patch.get("suspect_targets", []) or []:
            relation_summary["suspects"].append(
                {"source": speaker, "target": target, "content": utterance, "turn": turn_value, "confidence": 0.7}
            )
        for target in patch.get("defend_targets", []) or []:
            relation_summary["defends"].append(
                {"source": speaker, "target": target, "content": utterance, "turn": turn_value, "confidence": 0.65}
            )
        relation_summary["suspects"] = self._cap_recent(relation_summary.get("suspects", []))
        relation_summary["defends"] = self._cap_recent(relation_summary.get("defends", []))
        bs.relation_summary = relation_summary

    def update_first_order_for_speaker(self, backend, global_prompt: str, turn, day_night: str, speaker_name: str, patch: dict):
        bs = self.belief_state
        if not speaker_name or speaker_name == bs.agent_name:
            return
        conn_method = getattr(bs.arg, "use_api_server", 0) if bs.arg else 0
        system_msg = build_identity_analysis_system_prompt(global_prompt, bs.role_desc)
        prior_role = bs.first_order_beliefs.get(speaker_name, {}).get("role_belief", bs._default_role_belief())
        user_msg = build_incremental_identity_analysis_user_prompt(
            speaker=speaker_name,
            latest_public_utterance=patch.get("utterance", ""),
            turn=turn,
            day_night=day_night,
            prior_role_belief=prior_role,
            public_facts=bs.public_facts,
            relation_summary=bs.relation_summary,
        )
        try:
            response = backend._get_response([system_msg, user_msg], conn_method, max_tokens=180, T=0.2)
            response = self._clean_response(response)
            role_levels = {key: self._parse_level(response, key.capitalize()) for key in ROLE_KEYS}
            top_role = self._normalize_top_role(self._parse_field(response, "Most likely role"))
            uncertainty = self._parse_field(response, "Uncertainty")
            evidence = [
                {"type": "incremental_public_utterance", "summary": f"Updated from latest public utterance by {speaker_name}."}
            ]
            bs.set_role_belief(
                player=speaker_name,
                role_likelihoods=role_levels,
                top_role=top_role,
                uncertainty_note=uncertainty,
                evidence=evidence,
                status="hypothesis",
            )
            bs.add_trace(
                "belief_update",
                speaker_name,
                f"Incrementally updated first-order role belief from the latest public utterance by {speaker_name}.",
                ["first_order_beliefs"],
            )
        except Exception as e:
            bs.add_trace(
                "belief_update",
                speaker_name,
                f"Incremental first-order role update failed: {str(e)[:80]}",
                ["first_order_beliefs"],
            )

        system_msg = build_behavior_inference_system_prompt(global_prompt, bs.role_desc)
        role_belief = bs.first_order_beliefs.get(speaker_name, {}).get("role_belief", bs._default_role_belief())
        user_msg = build_incremental_behavior_inference_user_prompt(
            speaker=speaker_name,
            latest_public_utterance=patch.get("utterance", ""),
            turn=turn,
            day_night=day_night,
            role_likelihoods=role_belief.get("role_levels", {}),
            most_likely_role=role_belief.get("top_role", "uncertain"),
            uncertainty=role_belief.get("uncertainty_note", "uncertain"),
            public_facts=bs.public_facts,
            relation_summary=bs.relation_summary,
        )
        try:
            response = backend._get_response([system_msg, user_msg], conn_method, max_tokens=160, T=0.2)
            response = self._clean_response(response)
            current_goal = self._parse_field(response, "Current goal")
            behavior_pattern = self._parse_field(response, "Behavior pattern")
            predicted_next_action = self._parse_field(response, "Predicted next action")
            confidence = self._parse_confidence(self._parse_field(response, "Confidence"))
            evidence = [
                {"type": "incremental_public_utterance", "summary": f"Behavior updated from latest public utterance by {speaker_name}."}
            ]
            bs.set_behavior_belief(
                player=speaker_name,
                current_goal=current_goal,
                behavior_pattern=behavior_pattern,
                predicted_next_action=predicted_next_action,
                confidence=confidence,
                evidence=evidence,
            )
            bs.add_trace(
                "behavior_update",
                speaker_name,
                f"Incrementally updated first-order behavior belief from the latest public utterance by {speaker_name}.",
                ["first_order_beliefs"],
            )
        except Exception as e:
            bs.add_trace(
                "behavior_update",
                speaker_name,
                f"Incremental behavior update failed: {str(e)[:80]}",
                ["first_order_beliefs"],
            )

    def _infer_second_order_for_speaker_fallback(self, speaker_name: str, mentioned_targets: list):
        bs = self.belief_state
        suspect_map, defend_map = self._build_relation_maps()
        self_result = self._build_second_order_self_result_from_first_order(speaker_name)
        bs.set_second_order_self_view(
            player=speaker_name,
            role_likelihoods=self_result["role_payload"].get("role_levels", self._build_uncertain_role_levels()),
            top_role=self_result["role_payload"].get("top_role", "uncertain"),
            uncertainty_note=self_result["role_payload"].get("uncertainty_note", "uncertain"),
            current_goal=self_result["behavior_payload"].get("current_goal", "uncertain"),
            behavior_pattern=self_result["behavior_payload"].get("behavior_pattern", "uncertain"),
            predicted_next_action=self_result["behavior_payload"].get("predicted_next_action", "uncertain"),
            confidence=self_result["behavior_payload"].get("confidence", 0.0),
            evidence=self_result["evidence"],
            status=self_result["role_payload"].get("status", "hypothesis"),
        )
        suspected_targets = suspect_map.get(speaker_name, set())
        defended_targets = defend_map.get(speaker_name, set())
        for target in mentioned_targets:
            target_first_order = bs.first_order_beliefs.get(target, {})
            target_role = target_first_order.get("role_belief") or bs._default_role_belief()
            target_behavior = target_first_order.get("behavior_belief") or bs._default_behavior_belief()
            base_levels = target_role.get("role_levels", self._build_uncertain_role_levels())
            if target in suspected_targets:
                role_levels = self._with_role_override(base_levels, {"werewolf": "high", "villager": "low"})
                top_role = "werewolf"
                uncertainty = f"{speaker_name} publicly suspected {target}."
                current_goal = f"Build pressure on {target}."
                behavior_pattern = "aggressive suspicion"
                predicted_next_action = f"Continue accusing or voting against {target}."
                confidence = 0.7
            elif target in defended_targets:
                role_levels = self._with_role_override(base_levels, {"werewolf": "low", "villager": "medium"})
                top_role = "villager"
                uncertainty = f"{speaker_name} publicly defended {target}."
                current_goal = f"Protect or align with {target}."
                behavior_pattern = "public defense"
                predicted_next_action = f"Defend {target} or avoid voting them."
                confidence = 0.62
            else:
                role_levels = {k: str(base_levels.get(k, "uncertain")).lower() for k in ROLE_KEYS}
                top_role = target_role.get("top_role", "uncertain")
                uncertainty = f"No explicit stance beyond mentioning {target}; copied from first-order prior."
                current_goal = target_behavior.get("current_goal", f"Monitor {target}.")
                behavior_pattern = target_behavior.get("behavior_pattern", "uncertain")
                predicted_next_action = target_behavior.get("predicted_next_action", "uncertain")
                confidence = min(float(target_behavior.get("confidence", 0.0) or 0.0), 0.45)
            evidence = [{"type": "incremental_second_order_fallback", "summary": f"Updated {speaker_name} -> {target} from local public utterance patch."}]
            bs.set_second_order_role_belief(
                player=speaker_name,
                role_likelihoods=role_levels,
                top_role=top_role,
                uncertainty_note=uncertainty,
                evidence=evidence,
                status="hypothesis",
                target_player=target,
            )
            bs.set_second_order_behavior_belief(
                player=speaker_name,
                current_goal=current_goal,
                behavior_pattern=behavior_pattern,
                predicted_next_action=predicted_next_action,
                confidence=confidence,
                evidence=evidence,
                target_player=target,
            )

    def update_second_order_for_speaker(self, backend, global_prompt: str, turn, day_night: str, speaker_name: str, patch: dict):
        bs = self.belief_state
        mentioned_targets = [t for t in (patch.get("mentioned_targets", []) or []) if t != speaker_name]
        if backend is None:
            self._infer_second_order_for_speaker_fallback(speaker_name, mentioned_targets)
            return

        conn_method = getattr(bs.arg, "use_api_server", 0) if bs.arg else 0
        system_msg = build_second_order_belief_system_prompt(global_prompt, bs.role_desc)
        speaker_first_order = bs.first_order_beliefs.get(
            speaker_name,
            {"role_belief": bs._default_role_belief(), "behavior_belief": bs._default_behavior_belief()},
        )
        target_first_order_map = {
            target: bs.first_order_beliefs.get(
                target,
                {"role_belief": bs._default_role_belief(), "behavior_belief": bs._default_behavior_belief()},
            )
            for target in mentioned_targets
        }
        prior_second_order_targets = {
            target: deepcopy((bs.second_order_beliefs.get(speaker_name, {}) or {}).get(target, {}))
            for target in mentioned_targets
        }
        user_msg = build_incremental_second_order_belief_user_prompt(
            speaker_player=speaker_name,
            latest_public_utterance=patch.get("utterance", ""),
            mentioned_targets=mentioned_targets,
            turn=turn,
            day_night=day_night,
            speaker_first_order=speaker_first_order,
            target_first_order_map=target_first_order_map,
            prior_second_order_targets=prior_second_order_targets,
            public_facts=bs.public_facts,
            relation_summary=bs.relation_summary,
        )
        try:
            response = backend._get_response([system_msg, user_msg], conn_method, max_tokens=420, T=0.2)
            parsed = self._extract_json_block(response)
            if not isinstance(parsed, dict) or not parsed:
                raise ValueError("empty incremental second-order payload")
            self_view_payload = parsed.get("self_view", {}) or {}
            if isinstance(self_view_payload, dict) and self_view_payload:
                role_payload = self._normalize_second_order_role_payload(
                    self_view_payload,
                    fallback_note=f"Estimated what {speaker_name} believes about self.",
                )
                behavior_payload = self._normalize_second_order_behavior_payload(
                    self_view_payload,
                    fallback_goal="Maintain current self-model.",
                )
                evidence = [{"type": "incremental_second_order_llm", "summary": f"Updated {speaker_name}'s self-view from latest public utterance."}]
                bs.set_second_order_self_view(
                    player=speaker_name,
                    role_likelihoods=role_payload.get("role_levels", self._build_uncertain_role_levels()),
                    top_role=role_payload.get("top_role", "uncertain"),
                    uncertainty_note=role_payload.get("uncertainty_note", "uncertain"),
                    current_goal=behavior_payload.get("current_goal", "Maintain current self-model."),
                    behavior_pattern=behavior_payload.get("behavior_pattern", "uncertain"),
                    predicted_next_action=behavior_payload.get("predicted_next_action", "uncertain"),
                    confidence=behavior_payload.get("confidence", 0.0),
                    evidence=evidence,
                    status=role_payload.get("status", "hypothesis"),
                )
            else:
                self_result = self._build_second_order_self_result_from_first_order(speaker_name)
                bs.set_second_order_self_view(
                    player=speaker_name,
                    role_likelihoods=self_result["role_payload"].get("role_levels", self._build_uncertain_role_levels()),
                    top_role=self_result["role_payload"].get("top_role", "uncertain"),
                    uncertainty_note=self_result["role_payload"].get("uncertainty_note", "uncertain"),
                    current_goal=self_result["behavior_payload"].get("current_goal", "uncertain"),
                    behavior_pattern=self_result["behavior_payload"].get("behavior_pattern", "uncertain"),
                    predicted_next_action=self_result["behavior_payload"].get("predicted_next_action", "uncertain"),
                    confidence=self_result["behavior_payload"].get("confidence", 0.0),
                    evidence=self_result["evidence"],
                    status=self_result["role_payload"].get("status", "hypothesis"),
                )
            items = parsed.get("targets", []) or []
            seen_targets = set()
            for item in items:
                if not isinstance(item, dict):
                    continue
                target = str(item.get("player", "") or "").strip()
                if not target or target not in mentioned_targets:
                    continue
                seen_targets.add(target)
                role_payload = self._normalize_second_order_role_payload(
                    item,
                    fallback_note=f"Estimated what {speaker_name} believes about {target}.",
                )
                behavior_payload = self._normalize_second_order_behavior_payload(
                    item,
                    fallback_goal=f"Monitor {target}.",
                )
                evidence = [{"type": "incremental_second_order_llm", "summary": f"Updated {speaker_name} -> {target} from latest public utterance."}]
                bs.set_second_order_role_belief(
                    player=speaker_name,
                    role_likelihoods=role_payload.get("role_levels", self._build_uncertain_role_levels()),
                    top_role=role_payload.get("top_role", "uncertain"),
                    uncertainty_note=role_payload.get("uncertainty_note", "uncertain"),
                    evidence=evidence,
                    status=role_payload.get("status", "hypothesis"),
                    target_player=target,
                )
                bs.set_second_order_behavior_belief(
                    player=speaker_name,
                    current_goal=behavior_payload.get("current_goal", f"Monitor {target}."),
                    behavior_pattern=behavior_payload.get("behavior_pattern", "uncertain"),
                    predicted_next_action=behavior_payload.get("predicted_next_action", "uncertain"),
                    confidence=behavior_payload.get("confidence", 0.0),
                    evidence=evidence,
                    target_player=target,
                )
            missing = [target for target in mentioned_targets if target not in seen_targets]
            if missing:
                self._infer_second_order_for_speaker_fallback(speaker_name, missing)
            bs.add_trace(
                "second_order_update",
                speaker_name,
                f"Incrementally updated second-order beliefs for {speaker_name} on self-view and mentioned targets: {', '.join(mentioned_targets) if mentioned_targets else 'self only'}.",
                ["second_order_beliefs", "second_order_self_views"],
            )
        except Exception as e:
            self._infer_second_order_for_speaker_fallback(speaker_name, mentioned_targets)
            bs.add_trace(
                "second_order_update",
                speaker_name,
                f"Incremental second-order fallback for {speaker_name}: {str(e)[:80]}",
                ["second_order_beliefs", "second_order_self_views"],
            )

    def _infer_second_order_beliefs_fallback(self):
        bs = self.belief_state
        bs.second_order_beliefs = {}
        bs.second_order_self_views = {}
        suspect_map, defend_map = self._build_relation_maps()
        target_pool = [p for p in ([bs.agent_name] + list(bs.players or [])) if p and p != "pass"]

        for observer in bs.players:
            self_result = self._build_second_order_self_result_from_first_order(observer)
            bs.set_second_order_self_view(
                player=observer,
                role_likelihoods=self_result["role_payload"].get("role_levels", self._build_uncertain_role_levels()),
                top_role=self_result["role_payload"].get("top_role", "uncertain"),
                uncertainty_note=self_result["role_payload"].get("uncertainty_note", "uncertain"),
                current_goal=self_result["behavior_payload"].get("current_goal", "uncertain"),
                behavior_pattern=self_result["behavior_payload"].get("behavior_pattern", "uncertain"),
                predicted_next_action=self_result["behavior_payload"].get("predicted_next_action", "uncertain"),
                confidence=self_result["behavior_payload"].get("confidence", 0.0),
                evidence=self_result["evidence"],
                status=self_result["role_payload"].get("status", "hypothesis"),
            )
            suspected_targets = suspect_map.get(observer, set())
            defended_targets = defend_map.get(observer, set())

            for target in target_pool:
                if target == observer:
                    continue
                target_first_order = bs.first_order_beliefs.get(target, {})
                target_role = target_first_order.get("role_belief") or bs._default_role_belief()
                base_levels = target_role.get("role_levels", self._build_uncertain_role_levels())
                evidence = [{"type": "projection", "summary": f"Estimated what {observer} believes about {target}."}]
                current_goal = "uncertain"
                behavior_pattern = "uncertain"
                predicted_next_action = "uncertain"
                confidence = 0.35

                if target in suspected_targets:
                    role_levels = self._with_role_override(
                        base_levels,
                        {"werewolf": "high", "villager": "low"},
                    )
                    top_role = "werewolf"
                    uncertainty_note = f"{observer} publicly pressured or suspected {target}."
                    current_goal = f"Build pressure on {target}."
                    behavior_pattern = "aggressive suspicion"
                    predicted_next_action = f"Continue accusing or voting against {target}."
                    confidence = 0.7
                    evidence.append({"type": "relation_summary", "summary": f"{observer} publicly suspected {target}."})
                elif target in defended_targets:
                    role_levels = self._with_role_override(
                        base_levels,
                        {"werewolf": "low", "villager": "medium"},
                    )
                    top_role = "villager"
                    uncertainty_note = f"{observer} publicly defended or aligned with {target}."
                    current_goal = f"Protect or align with {target}."
                    behavior_pattern = "public defense"
                    predicted_next_action = f"Defend {target} or avoid voting them."
                    confidence = 0.62
                    evidence.append({"type": "relation_summary", "summary": f"{observer} publicly defended {target}."})
                else:
                    role_levels = {k: str(base_levels.get(k, "uncertain")).lower() for k in ROLE_KEYS}
                    top_role = target_role.get("top_role", "uncertain")
                    uncertainty_note = f"No direct public stance from {observer} to {target}; copied from first-order prior."
                    current_goal = f"Monitor {target}."
                    behavior_pattern = "uncertain"
                    predicted_next_action = f"React to future information about {target}."
                    confidence = min(float(target_role.get("confidence", 0.0) or 0.0), 0.45)

                bs.set_second_order_role_belief(
                    player=observer,
                    role_likelihoods=role_levels,
                    top_role=top_role,
                    uncertainty_note=uncertainty_note,
                    evidence=evidence,
                    status="hypothesis",
                    target_player=target,
                )
                bs.set_second_order_behavior_belief(
                    player=observer,
                    current_goal=current_goal,
                    behavior_pattern=behavior_pattern,
                    predicted_next_action=predicted_next_action,
                    confidence=confidence,
                    evidence=evidence,
                    target_player=target,
                )

        if bs.second_order_beliefs:
            bs.add_trace(
                "second_order_update",
                None,
                "Projected second-order beliefs from first-order beliefs and public relation signals.",
                ["second_order_beliefs", "second_order_self_views"],
            )

    def _infer_second_order_beliefs(self, backend=None, global_prompt: str = "", turn=0, day_night: str = "", log_writer=None):
        bs = self.belief_state
        bs.second_order_beliefs = {}
        bs.second_order_self_views = {}
        if backend is None or not bs.players:
            self._infer_second_order_beliefs_fallback()
            return

        chat_history = bs.build_chat_history()
        conn_method = getattr(bs.arg, "use_api_server", 0) if bs.arg else 0
        system_msg = build_second_order_belief_system_prompt(global_prompt, bs.role_desc)
        relation_summary = getattr(bs, "relation_summary", {}) or {}
        public_facts = getattr(bs, "public_facts", {}) or {}
        target_first_order_map = {}
        target_pool = [p for p in ([bs.agent_name] + list(bs.players or [])) if p and p != "pass"]
        for player in target_pool:
            target_first_order_map[player] = bs.first_order_beliefs.get(
                player,
                {
                    "role_belief": bs._default_role_belief(),
                    "behavior_belief": bs._default_behavior_belief(),
                },
            )

        def _infer_one_observer(observer: str):
            observer_prior = target_first_order_map.get(observer, {})
            user_msg = build_second_order_belief_user_prompt(
                chat_history=chat_history,
                observer_player=observer,
                turn=turn,
                day_night=day_night,
                observer_first_order=observer_prior,
                target_first_order_map={k: v for k, v in target_first_order_map.items() if k != observer},
                public_facts=public_facts,
                relation_summary=relation_summary,
            )
            response = backend._get_response([system_msg, user_msg], conn_method, max_tokens=700, T=0.2)
            parsed = self._extract_json_block(response)
            if not isinstance(parsed, dict) or not parsed:
                raise ValueError("empty second-order belief payload")

            target_results = {}
            seen_targets = set()
            for item in parsed.get("targets", []) or []:
                if not isinstance(item, dict):
                    continue
                target = str(item.get("player", "") or "").strip()
                if not target or target == observer or target not in target_pool:
                    continue
                seen_targets.add(target)
                role_payload = self._normalize_second_order_role_payload(
                    item,
                    fallback_note=f"Estimated what {observer} believes about {target}.",
                )
                behavior_payload = self._normalize_second_order_behavior_payload(
                    item,
                    fallback_goal=f"Monitor {target}.",
                )
                target_results[target] = {
                    "role_payload": role_payload,
                    "behavior_payload": behavior_payload,
                    "evidence": [
                        {"type": "second_order_llm", "summary": f"LLM-estimated what {observer} believes about {target}."}
                    ],
                }

            self_view_payload = parsed.get("self_view", {}) or {}
            if isinstance(self_view_payload, dict) and self_view_payload:
                observer_self_result = {
                    "role_payload": self._normalize_second_order_role_payload(
                        self_view_payload,
                        fallback_note=f"Estimated what {observer} believes about self.",
                    ),
                    "behavior_payload": self._normalize_second_order_behavior_payload(
                        self_view_payload,
                        fallback_goal="Maintain current self-model.",
                    ),
                    "evidence": [
                        {"type": "second_order_self_llm", "summary": f"LLM-estimated what {observer} believes about self."}
                    ],
                }
            else:
                observer_self_result = self._build_second_order_self_result_from_first_order(observer)
            for target in target_pool:
                if target == observer or target in seen_targets:
                    continue
                target_first_order = target_first_order_map.get(target, {})
                target_role = (target_first_order or {}).get("role_belief") or bs._default_role_belief()
                target_behavior = (target_first_order or {}).get("behavior_belief") or bs._default_behavior_belief()
                target_results[target] = {
                    "role_payload": {
                        "role_levels": target_role.get("role_levels", self._build_uncertain_role_levels()),
                        "top_role": target_role.get("top_role", "uncertain"),
                        "uncertainty_note": f"Missing explicit LLM output for {target}; copied from first-order prior.",
                        "status": "hypothesis",
                    },
                    "behavior_payload": {
                        "current_goal": target_behavior.get("current_goal", f"Monitor {target}."),
                        "behavior_pattern": target_behavior.get("behavior_pattern", "uncertain"),
                        "predicted_next_action": target_behavior.get("predicted_next_action", "uncertain"),
                        "confidence": min(float(target_behavior.get("confidence", 0.0) or 0.0), 0.45),
                    },
                    "evidence": [
                        {"type": "second_order_fill", "summary": f"Filled missing second-order target {target} from first-order prior."}
                    ],
                }
            return observer, observer_self_result, target_results

        max_workers = int(getattr(bs.arg, "second_order_inference_workers", 4) or 4) if bs.arg else 4
        max_workers = max(1, min(max_workers, len(bs.players)))
        observer_results = {}
        errors = []

        if max_workers == 1:
            for observer in bs.players:
                try:
                    observer_name, observer_self_result, target_results = _infer_one_observer(observer)
                    observer_results[observer_name] = {
                        "self_view": observer_self_result,
                        "targets": target_results,
                    }
                except Exception as e:
                    errors.append((observer, e))
        else:
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="second-order") as executor:
                future_map = {
                    executor.submit(_infer_one_observer, observer): observer
                    for observer in bs.players
                }
                for future in as_completed(future_map):
                    observer = future_map[future]
                    try:
                        observer_name, observer_self_result, target_results = future.result()
                        observer_results[observer_name] = {
                            "self_view": observer_self_result,
                            "targets": target_results,
                        }
                    except Exception as e:
                        errors.append((observer, e))

        if errors or len(observer_results) != len(bs.players):
            for observer, e in errors:
                bs.add_trace(
                    "second_order_update",
                    observer,
                    f"Fallback due to second-order inference error: {str(e)[:80]}",
                    ["second_order_beliefs", "second_order_self_views"],
                )
            self._infer_second_order_beliefs_fallback()
            return

        for observer in bs.players:
            observer_bundle = observer_results.get(observer, {})
            observer_self_result = observer_bundle.get("self_view") or self._build_second_order_self_result_from_first_order(observer)
            target_results = observer_bundle.get("targets", {})
            self_role_payload = observer_self_result.get("role_payload", {})
            self_behavior_payload = observer_self_result.get("behavior_payload", {})
            self_evidence = observer_self_result.get("evidence", [])
            bs.set_second_order_self_view(
                player=observer,
                role_likelihoods=self_role_payload.get("role_levels", self._build_uncertain_role_levels()),
                top_role=self_role_payload.get("top_role", "uncertain"),
                uncertainty_note=self_role_payload.get("uncertainty_note", "uncertain"),
                current_goal=self_behavior_payload.get("current_goal", "uncertain"),
                behavior_pattern=self_behavior_payload.get("behavior_pattern", "uncertain"),
                predicted_next_action=self_behavior_payload.get("predicted_next_action", "uncertain"),
                confidence=self_behavior_payload.get("confidence", 0.0),
                evidence=self_evidence,
                status=self_role_payload.get("status", "hypothesis"),
            )
            for target, result in target_results.items():
                role_payload = result.get("role_payload", {})
                behavior_payload = result.get("behavior_payload", {})
                evidence = result.get("evidence", [])
                bs.set_second_order_role_belief(
                    player=observer,
                    role_likelihoods=role_payload.get("role_levels", self._build_uncertain_role_levels()),
                    top_role=role_payload.get("top_role", "uncertain"),
                    uncertainty_note=role_payload.get("uncertainty_note", "uncertain"),
                    evidence=evidence,
                    status=role_payload.get("status", "hypothesis"),
                    target_player=target,
                )
                bs.set_second_order_behavior_belief(
                    player=observer,
                    current_goal=behavior_payload.get("current_goal", f"Monitor {target}."),
                    behavior_pattern=behavior_payload.get("behavior_pattern", "uncertain"),
                    predicted_next_action=behavior_payload.get("predicted_next_action", "uncertain"),
                    confidence=behavior_payload.get("confidence", 0.0),
                    evidence=evidence,
                    target_player=target,
                )

        bs.add_trace(
            "second_order_update",
            None,
            "Updated second-order beliefs from LLM using first-order priors and public evidence.",
            ["second_order_beliefs", "second_order_self_views"],
        )
        if log_writer:
            log_writer("Second-Order Belief Update", "LLM second-order belief refresh completed.", True)

    def _update_intermediate_belief_layer(self, backend, global_prompt: str, turn, day_night, role: str, log_writer=None):
        bs = self.belief_state
        try:
            event_summary = self.event_extractor.build(
                observer=bs.agent_name,
                players=[bs.agent_name] + list(bs.players or []),
                observation=bs.history_messages,
                turn=turn,
                phase=day_night,
                alive_players=[bs.agent_name] + list(bs.players or []),
                backend=backend,
                use_llm=bool(getattr(bs.arg, "use_llm_event_summary", 1)) if bs.arg else True,
                conn_method=getattr(bs.arg, "use_api_server", 0) if bs.arg else 0,
            )
        except Exception as e:
            event_summary = None
            bs.set_event_summary({"important_events": [], "claims": [], "accusations": [], "votes": [], "notes": str(e)[:120]})
        bs.set_public_event_summary(event_summary, turn=turn, day_night=day_night, alives=[bs.agent_name] + list(bs.players or []))
        bs.add_trace(
            "event_extraction",
            None,
            "Built public-only event summary for belief and graph preprocessing.",
            ["event_summary"],
        )
        if log_writer:
            log_writer("Event Summary", bs.format_event_summary_log(), True)

    def _apply_private_fact_beliefs(self):
        bs = self.belief_state
        known_werewolf_teammates = set(bs.private_facts.get("known_werewolf_teammates", []))
        confirmed_seer_results = bs.private_facts.get("confirmed_seer_results", {})

        for player in bs.players:
            if player in known_werewolf_teammates:
                role_levels = {
                    "werewolf": "certain",
                    "seer": "ruled_out",
                    "witch": "ruled_out",
                    "guard": "ruled_out",
                    "villager": "ruled_out",
                }
                bs.set_role_belief(
                    player=player,
                    role_likelihoods=role_levels,
                    top_role="werewolf",
                    uncertainty_note="Confirmed from private werewolf teammate information.",
                    evidence=[{"type": "private_fact", "summary": "known werewolf teammate"}],
                    status="confirmed",
                )
                bs.add_trace("belief_update", player, "Fixed from private teammate information.", ["role_beliefs"])
                continue
            if confirmed_seer_results.get(player) == "werewolf":
                role_levels = {
                    "werewolf": "certain",
                    "seer": "ruled_out",
                    "witch": "ruled_out",
                    "guard": "ruled_out",
                    "villager": "ruled_out",
                }
                bs.set_role_belief(
                    player=player,
                    role_likelihoods=role_levels,
                    top_role="werewolf",
                    uncertainty_note="Confirmed from private seer verification result.",
                    evidence=[{"type": "private_fact", "summary": "seer verified werewolf"}],
                    status="confirmed",
                )
                bs.add_trace("belief_update", player, "Fixed from seer verification result.", ["role_beliefs"])
                continue
            if confirmed_seer_results.get(player) == "not_werewolf":
                role_levels = {
                    "werewolf": "ruled_out",
                    "seer": "medium",
                    "witch": "medium",
                    "guard": "medium",
                    "villager": "medium",
                }
                bs.set_role_belief(
                    player=player,
                    role_likelihoods=role_levels,
                    top_role="uncertain",
                    uncertainty_note="Confirmed from private seer verification result: not a werewolf.",
                    evidence=[{"type": "private_fact", "summary": "seer verified not werewolf"}],
                    status="confirmed",
                )
                bs.add_trace("belief_update", player, "Ruled out werewolf from seer verification result.", ["role_beliefs"])

    def _apply_first_night_limited_inference(self, role: str):
        bs = self.belief_state
        visible_messages = [
            msg for msg in (bs.history_messages or [])
            if msg.agent_name not in {"Moderator", bs.agent_name}
        ]
        if role == "werewolf":
            known_werewolf_teammates = set(bs.private_facts.get("known_werewolf_teammates", []))
            for player in known_werewolf_teammates:
                bs.set_behavior_belief(
                    player,
                    current_goal="Coordinate with the wolf camp on the opening night plan.",
                    behavior_pattern="coordinated deception",
                    predicted_next_action="Align with the shared night discussion while preserving cover.",
                    confidence=1.0,
                    evidence=[{"type": "private_fact", "summary": "confirmed werewolf teammate"}],
                )
                bs.add_trace("behavior_update", player, "Seeded first-night coordination belief from private teammate information.", ["behavior_beliefs"])

        mention_targets = {}
        for msg in visible_messages:
            speaker = msg.agent_name
            text = self._clean_response(bs.message_content(msg))
            if not text:
                continue
            target = None
            for player in bs.players:
                if player != speaker and player in text:
                    target = player
                    break
            if target is None:
                continue
            mention_targets.setdefault(target, []).append(speaker)

        for target, speakers in mention_targets.items():
            if target in bs.role_beliefs and bs.role_beliefs[target].get("status") == "confirmed":
                continue
            speaker_list = ", ".join(speakers[:2])
            bs.set_role_belief(
                player=target,
                role_likelihoods={
                    "werewolf": "low",
                    "seer": "uncertain",
                    "witch": "uncertain",
                    "guard": "uncertain",
                    "villager": "low",
                },
                top_role="uncertain",
                uncertainty_note="First-night provisional inference from visible night discussion only.",
                evidence=[{"type": "first_night_inference", "summary": f"Mentioned during night discussion by {speaker_list}."}],
                status="hypothesis",
            )
            bs.add_trace("belief_update", target, "Seeded first-night provisional belief from visible night discussion.", ["role_beliefs"])

        for saved in (bs.private_facts.get("witch_saved_players", []) or []):
            player = saved.get("player")
            if not player:
                continue
            bs.add_trace(
                "private_fact",
                player,
                "Recorded witch save outcome for later belief updates.",
                ["private_facts"],
            )

    def update(self, backend, global_prompt: str, turn, day_night, role: str, alives=None, log_writer=None):
        bs = self.belief_state
        bs.refresh_private_facts(turn, day_night, role, alives)
        self._update_intermediate_belief_layer(backend, global_prompt, turn, day_night, role, log_writer=log_writer)
        self._apply_private_fact_beliefs()
        if bs.should_skip_first_night_analysis(turn, day_night):
            self._apply_first_night_limited_inference(role)
            bs.second_order_beliefs = {}
            bs.second_order_self_views = {}
            bs.add_trace(
                "second_order_update",
                None,
                "Skipped second-order belief update during first-night limited mode.",
                ["second_order_beliefs", "second_order_self_views"],
            )
            if log_writer:
                log_writer(
                    "Belief Snapshot",
                    "First-night limited belief mode: private facts and night-visible coordination were applied, while public heavy identity inference and second-order updates stayed off.",
                    True,
                )
                log_writer("Belief Snapshot", bs.format_first_order_belief_log(), True)
            return

        chat_history = bs.build_chat_history()
        conn_method = getattr(bs.arg, "use_api_server", 0) if bs.arg else 0
        system_msg = build_identity_analysis_system_prompt(global_prompt, bs.role_desc)

        for player in bs.players:
            if player in bs.role_beliefs and bs.role_beliefs[player].get("status") == "confirmed":
                continue

            user_msg = build_identity_analysis_user_prompt(chat_history, player, turn, day_night)
            try:
                response = backend._get_response([system_msg, user_msg], conn_method, max_tokens=220, T=0.2)
                response = self._clean_response(response)
                role_levels = {key: self._parse_level(response, key.capitalize()) for key in ROLE_KEYS}
                top_role = self._normalize_top_role(self._parse_field(response, "Most likely role"))
                uncertainty = self._parse_field(response, "Uncertainty")
                evidence = [{"type": "public_reasoning", "summary": uncertainty}]
                if bs.event_summary is not None:
                    evidence.append({"type": "event_summary", "summary": "public event summary available"})
                bs.set_role_belief(
                    player=player,
                    role_likelihoods=role_levels,
                    top_role=top_role,
                    uncertainty_note=uncertainty,
                    evidence=evidence,
                    status="hypothesis",
                )
                bs.add_trace(
                    "belief_update",
                    player,
                    "Updated from public speech/vote identity analysis with intermediate belief context available.",
                    ["role_beliefs"],
                )
            except Exception as e:
                bs.set_role_belief(
                    player=player,
                    role_likelihoods={key: "uncertain" for key in ROLE_KEYS},
                    top_role="uncertain",
                    uncertainty_note=str(e)[:120],
                    evidence=[{"type": "error", "summary": str(e)[:120]}],
                    status="hypothesis",
                )
                bs.add_trace(
                    "belief_update",
                    player,
                    f"Fallback due to inference error: {str(e)[:80]}",
                    ["role_beliefs"],
                )

        self.rule_adjuster.apply()
        self._infer_second_order_beliefs(
            backend=backend,
            global_prompt=global_prompt,
            turn=turn,
            day_night=day_night,
            log_writer=log_writer,
        )

        if log_writer:
            log_writer("Belief Rule Adjustments", bs.format_rule_adjustment_log(), True)
            log_writer("Belief Snapshot", bs.format_first_order_belief_log(), True)
            log_writer("Second-Order Beliefs", bs.format_second_order_belief_log(), True)

    def infer_behavior(self, backend, global_prompt: str, turn, day_night, role: str, log_writer=None):
        bs = self.belief_state
        if bs.should_skip_first_night_analysis(turn, day_night):
            known_werewolf_teammates = set(bs.private_facts.get("known_werewolf_teammates", []))
            if role == "werewolf":
                for player in known_werewolf_teammates:
                    bs.set_behavior_belief(
                        player,
                        current_goal="Coordinate with the wolf camp while avoiding exposure.",
                        behavior_pattern="coordinated deception",
                        predicted_next_action="Support the shared wolf opening plan if possible.",
                        confidence=1.0,
                        evidence=[{"type": "private_fact", "summary": "confirmed werewolf teammate"}],
                    )
                    bs.add_trace("behavior_update", player, "Kept first-night teammate coordination behavior belief.", ["behavior_beliefs"])
            bs.second_order_beliefs = {}
            bs.second_order_self_views = {}
            bs.add_trace(
                "second_order_update",
                None,
                "Skipped second-order belief update during first-night limited behavior mode.",
                ["second_order_beliefs", "second_order_self_views"],
            )
            if log_writer:
                log_writer(
                    "Behavior Beliefs",
                    "First-night limited behavior mode: teammate coordination beliefs were kept, while public heavy behavior inference and second-order updates stayed off.",
                    True,
                )
                if bs.behavior_beliefs:
                    log_writer("Behavior Beliefs", bs.format_behavior_belief_log(), True)
            return

        if not bs.players:
            return

        chat_history = bs.build_chat_history()
        known_werewolf_teammates = set(bs.private_facts.get("known_werewolf_teammates", []))
        conn_method = getattr(bs.arg, "use_api_server", 0) if bs.arg else 0
        system_msg = build_behavior_inference_system_prompt(global_prompt, bs.role_desc)

        for player in bs.players:
            if player == bs.agent_name:
                continue
            if role == "werewolf" and player in known_werewolf_teammates:
                bs.set_behavior_belief(
                    player,
                    current_goal="Coordinate with the wolf camp while avoiding exposure.",
                    behavior_pattern="coordinated deception",
                    predicted_next_action="Support the shared wolf plan if possible.",
                    confidence=1.0,
                    evidence=[{"type": "private_fact", "summary": "confirmed werewolf teammate"}],
                )
                bs.add_trace("behavior_update", player, "Behavior fixed from known teammate status.", ["behavior_beliefs"])
                continue

            role_belief = bs.first_order_beliefs.get(player, {}).get("role_belief", bs.role_beliefs.get(player, {}))
            user_msg = build_behavior_inference_user_prompt(
                chat_history=chat_history,
                player=player,
                turn=turn,
                day_night=day_night,
                role_likelihoods=role_belief.get("role_levels", {}),
                most_likely_role=role_belief.get("top_role", "uncertain"),
                uncertainty=role_belief.get("uncertainty_note", "uncertain"),
            )
            try:
                response = backend._get_response([system_msg, user_msg], conn_method, max_tokens=180, T=0.2)
                response = self._clean_response(response)
                current_goal = self._parse_field(response, "Current goal")
                behavior_pattern = self._parse_field(response, "Behavior pattern")
                predicted_next_action = self._parse_field(response, "Predicted next action")
                confidence_text = self._parse_field(response, "Confidence")
                confidence = self._parse_confidence(confidence_text)
                evidence = [{"type": "public_reasoning", "summary": current_goal}]
                if bs.event_summary is not None:
                    evidence.append({"type": "event_summary", "summary": "public relations available"})
                bs.set_behavior_belief(
                    player=player,
                    current_goal=current_goal,
                    behavior_pattern=behavior_pattern,
                    predicted_next_action=predicted_next_action,
                    confidence=confidence,
                    evidence=evidence,
                )
                bs.add_trace(
                    "behavior_update",
                    player,
                    "Updated from observed behavior, current role beliefs, and relation intermediate layer.",
                    ["behavior_beliefs"],
                )
            except Exception as e:
                bs.set_behavior_belief(
                    player=player,
                    current_goal=f"(behavior inference failed: {str(e)[:80]})",
                    behavior_pattern="uncertain",
                    predicted_next_action="uncertain",
                    confidence=0.0,
                    evidence=[{"type": "error", "summary": str(e)[:120]}],
                )
                bs.add_trace(
                    "behavior_update",
                    player,
                    f"Fallback due to behavior inference error: {str(e)[:80]}",
                    ["behavior_beliefs"],
                )

        if log_writer:
            log_writer("Behavior Beliefs", bs.format_behavior_belief_log(), True)
        self._infer_second_order_beliefs(
            backend=backend,
            global_prompt=global_prompt,
            turn=turn,
            day_night=day_night,
            log_writer=log_writer,
        )
        if log_writer:
            log_writer("Second-Order Beliefs", bs.format_second_order_belief_log(), True)
