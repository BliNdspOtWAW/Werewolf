import ast
import json
import re
import sys
import traceback

from ..prompts import (
    build_action_selector_prompt,
    build_candidate_action_prompt,
    build_decision_system_prompt,
    build_hidden_info_rule,
    build_realization_prompt,
    build_werewolf_coordination_rule,
    get_first_night_note,
    is_choice_task,
)
from ..utils import normalize_text_for_log
from .probe import MemoryContextSnapshot, PolicyMemoryItem, ProbeIntentRecord
from .world_model import SimpleWorldModel, WorldModel


class DecisionPolicy:
    def __init__(self, belief_state, world_model_mode: str = "simple", capabilities: dict = None):
        self.belief_state = belief_state
        self.capabilities = dict(capabilities or {})
        self.world_model_mode = str(world_model_mode or "simple").strip().lower()

    def _build_world_model(self, belief_state):
        if self.world_model_mode == "full":
            return WorldModel(belief_state)
        return SimpleWorldModel(belief_state)

    def _memory_enabled(self) -> bool:
        return bool(self.capabilities.get("use_memory", False))

    @staticmethod
    def _clean_response(text: str) -> str:
        text = re.sub(r"^\s*(\[)?[a-zA-Z0-9\s]*(\])?:\s*", "", text or "")
        text = re.sub(r"<EOS>$", "", text).strip()
        return normalize_text_for_log(text)

    @staticmethod
    def _extract_json_block(text: str) -> dict:
        if not text:
            return {}
        text = text.strip()
        candidates = [text]
        fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
        candidates.extend(block for block in fenced if block)
        array_fenced = re.findall(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL | re.IGNORECASE)
        candidates.extend(block for block in array_fenced if block)
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            candidates.append(match.group(0))
        array_match = re.search(r"\[.*\]", text, re.DOTALL)
        if array_match:
            candidates.append(array_match.group(0))

        starts = [i for i, ch in enumerate(text) if ch in "{["]
        for start in starts:
            depth = 0
            opener = text[start]
            closer = "}" if opener == "{" else "]"
            in_string = False
            escaped = False
            for idx in range(start, len(text)):
                ch = text[idx]
                if in_string:
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == '"':
                        in_string = False
                    continue
                if ch == '"':
                    in_string = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        candidates.append(text[start : idx + 1])
                        break

        seen = set()
        for candidate in candidates:
            normalized = DecisionPolicy._normalize_json_like_text(candidate)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            try:
                parsed = json.loads(normalized)
                if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
                    return parsed[0]
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                try:
                    parsed = ast.literal_eval(normalized)
                    if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
                        return parsed[0]
                    if isinstance(parsed, dict):
                        return parsed
                except Exception:
                    continue
        return {}

    @staticmethod
    def _normalize_json_like_text(text: str) -> str:
        if not text:
            return ""
        normalized = str(text).strip().strip("`").strip()
        replacements = {
            "\u201c": '"',
            "\u201d": '"',
            "\u2018": "'",
            "\u2019": "'",
            "\u2013": "-",
            "\u2014": "-",
            "\ufeff": "",
        }
        for src, dst in replacements.items():
            normalized = normalized.replace(src, dst)
        normalized = re.sub(r",(\s*[}\]])", r"\1", normalized)
        normalized = re.sub(r"(?m)^\s*//.*$", "", normalized)
        return normalized

    @staticmethod
    def _extract_final_answer(text: str) -> str:
        if not text:
            return ""
        text = str(text).strip().strip("`")
        patterns = [
            r"Final Answer\s*:\s*(.+)",
            r"Final answer\s*:\s*(.+)",
            r"Answer\s*:\s*(.+)",
            r"Final\s*:\s*(.+)",
            r"Concise Talking Content\s*:\s*(.+)",
            r"Concise talking content\s*:\s*(.+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.DOTALL)
            if match:
                answer = " ".join(
                    line.strip()
                    for line in match.group(1).strip().splitlines()
                    if line.strip()
                )
                return answer.strip("'\"")
        lines = [line.strip().strip("'\"") for line in text.splitlines() if line.strip()]
        if not lines:
            return ""
        for line in reversed(lines):
            if line and not line.startswith("{") and not line.startswith("["):
                return line
        return lines[-1]

    @staticmethod
    def _has_turn_prefix(text: str) -> bool:
        return bool(re.match(r"^\(\d+-th\s+(daytime|night)\)\s*", text or "", re.IGNORECASE))

    @staticmethod
    def _to_log_json(data) -> str:
        return json.dumps(data, ensure_ascii=False, indent=2)

    @staticmethod
    def _to_log_block(content: str, language: str = "") -> str:
        if not content:
            return "None"
        fence = language or ""
        return f"```{fence}\n{content}\n```"

    @classmethod
    def _format_json_block_for_log(cls, data) -> str:
        return cls._to_log_block(cls._to_log_json(data), "json")

    @classmethod
    def _format_belief_summary_for_log(cls, summary: str) -> str:
        if not summary:
            return "None"
        lines = str(summary).splitlines()
        formatted = []
        idx = 0
        while idx < len(lines):
            line = lines[idx]
            stripped = line.strip()
            if stripped == "Public Event Summary:" and idx + 1 < len(lines):
                formatted.append(line)
                candidate = lines[idx + 1].strip()
                try:
                    payload = json.loads(candidate)
                    formatted.append(cls._to_log_block(json.dumps(payload, ensure_ascii=False, indent=2), "json"))
                    idx += 2
                    continue
                except Exception:
                    pass
            formatted.append(line)
            idx += 1
        return "\n".join(formatted)

    @staticmethod
    def _repair_text(text: str, backend=None) -> str:
        if not isinstance(text, str):
            return text
        if backend is not None:
            for attr in ("_repair_mojibake", "_maybe_fix_mojibake"):
                repair = getattr(backend, attr, None)
                if callable(repair):
                    return repair(text)
        return text

    @classmethod
    def _repair_structure(cls, value, backend=None):
        if isinstance(value, dict):
            return {key: cls._repair_structure(item, backend=backend) for key, item in value.items()}
        if isinstance(value, list):
            return [cls._repair_structure(item, backend=backend) for item in value]
        if isinstance(value, tuple):
            return tuple(cls._repair_structure(item, backend=backend) for item in value)
        if isinstance(value, str):
            return cls._repair_text(value, backend=backend)
        return value

    @staticmethod
    def _normalize_action_token(text: str) -> str:
        if not text:
            return ""
        text = str(text).strip().strip("'\"")
        text = re.sub(r"(?i)\bplayer[\s_-]*(\d+)\b", r"Player \1", text)
        text = re.sub(r"\s+", " ", text)
        return text

    @classmethod
    def _match_legal_action_from_text(cls, text: str, legal_actions: list, backend=None) -> str:
        text = cls._repair_text(text or "", backend=backend)
        if not text:
            return ""
        legal_actions = [cls._normalize_action_token(action) for action in (legal_actions or []) if action]
        if not legal_actions:
            return ""

        stripped = cls._normalize_action_token(text)
        for action in legal_actions:
            if stripped.lower() == action.lower():
                return action

        player_mentions = re.findall(r"\bPlayer\s+\d+\b", stripped, re.IGNORECASE)
        for mention in player_mentions:
            for action in legal_actions:
                if mention.lower() == action.lower():
                    return action

        keyword_map = {
            "yes": "Yes",
            "no": "No",
            "pass": "pass",
        }
        lowered = stripped.lower()
        for keyword, canonical in keyword_map.items():
            if re.search(rf"\b{keyword}\b", lowered):
                for action in legal_actions:
                    if action.lower() == canonical.lower():
                        return action

        for action in sorted(legal_actions, key=len, reverse=True):
            if re.search(rf"(?<!\w){re.escape(action)}(?!\w)", stripped, re.IGNORECASE):
                return action
        return ""

    @classmethod
    def _repair_json_with_model(cls, backend, arg, schema_hint: str, raw_response: str, max_tokens: int = 260):
        if not raw_response:
            return {}
        conn_method = getattr(arg, "use_api_server", 0) if arg else 0
        repair_request = [
            {
                "role": "system",
                "content": (
                    "You repair malformed structured outputs. "
                    "Convert the given content into exactly one valid JSON object and nothing else. "
                    "Do not use markdown or code fences. Preserve the original meaning when possible. "
                    "If some field is missing, fill it with an empty string, empty array, or a reasonable neutral value that matches the schema."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Target schema:\n"
                    f"{schema_hint}\n\n"
                    "Malformed content:\n"
                    f"{raw_response}"
                ),
            },
        ]
        try:
            repaired = backend._get_response(repair_request, conn_method, max_tokens=max_tokens, T=0.0)
        except Exception:
            return {}
        return cls._extract_json_block(repaired)

    @classmethod
    def _parse_structured_response(cls, backend, arg, raw_response: str, schema_hint: str):
        parsed = cls._extract_json_block(raw_response)
        if parsed:
            return parsed
        repaired = cls._repair_json_with_model(backend, arg, schema_hint, raw_response)
        if repaired:
            return repaired
        return {}

    @classmethod
    def _build_choice_fallback_candidates(cls, legal_actions: list, hinted_action: str = "") -> list:
        ordered = []
        if hinted_action:
            ordered.append(hinted_action)
        for action in legal_actions or []:
            if action not in ordered:
                ordered.append(action)
        return [
            {"action": action, "reason": "Fallback candidate from legal action space.", "belief_refs": []}
            for action in ordered[:4]
        ]

    @staticmethod
    def _probe_prompt_block(probe_intent: dict) -> str:
        if not probe_intent:
            return ""
        target_players = probe_intent.get("target_players", [])
        if isinstance(target_players, str):
            target_players = [target_players] if target_players else []
        target_text = ", ".join([str(player) for player in target_players if str(player)]) or "unknown"
        return (
            "\nCurrent probe strategy:\n"
            f"- Focus gap: {probe_intent.get('gap_information', '')}\n"
            f"- Target players: {target_text}\n"
            f"- Probe goal: {probe_intent.get('probe_goal', '')}\n"
            f"- Public utterance: {probe_intent.get('public_utterance', '')}\n"
            f"- Private rationale: {probe_intent.get('private_rationale', '')}\n"
            "Realize this strategy naturally in your actual in-game utterance.\n"
        )

    @staticmethod
    def _strategy_candidates_to_decision_sketch(probe_intent: dict) -> dict:
        candidates = []
        for item in list((probe_intent or {}).get("strategy_candidates", []) or []):
            if not isinstance(item, dict):
                continue
            target_players = list(item.get("target_players", []) or [])
            target_text = ", ".join([str(player) for player in target_players if str(player)]) or "current targets"
            strategy_type = str(item.get("strategy_type", "") or "")
            risk_level = str(item.get("risk_level", "") or "")
            probe_goal = str(item.get("probe_goal", "") or "")
            public_utterance = str(item.get("public_utterance", "") or "")
            if not public_utterance:
                continue
            reason = str(item.get("private_rationale", "") or "")
            if not reason:
                prefix = f"{strategy_type} " if strategy_type else ""
                reason = f"{prefix}{risk_level or 'unspecified'}-risk strategy targeting {target_text} to advance probe goal: {probe_goal}"
            candidates.append(
                {
                    "action": public_utterance,
                    "reason": reason,
                    "belief_refs": [probe_intent.get("gap_id", "")] if probe_intent.get("gap_id") else [],
                    "strategy_id": str(item.get("strategy_id", "")),
                    "strategy_type": strategy_type,
                    "risk_level": risk_level,
                    "target_players": target_players,
                    "probe_goal": probe_goal,
                    "public_utterance": public_utterance,
                    "private_rationale": str(item.get("private_rationale", "") or ""),
                }
            )
        if not candidates:
            return {}
        selected_strategy_id = str((probe_intent or {}).get("strategy_id", "") or "")
        selected = None
        if selected_strategy_id:
            selected = next(
                (item for item in candidates if str(item.get("strategy_id", "")) == selected_strategy_id),
                None,
            )
        if selected is None:
            selected = next(
                (item for item in candidates if str(item.get("risk_level", "")).strip().lower() == "medium"),
                None,
            )
        if selected is None:
            selected = candidates[0]
        return {
            "candidate_actions": candidates,
            "selected_action": selected.get("action", ""),
            "selected_plan": selected.get("action", ""),
            "belief_refs": selected.get("belief_refs", []),
            "strategy_id": selected.get("strategy_id", ""),
            "strategy_type": selected.get("strategy_type", ""),
            "risk_level": selected.get("risk_level", ""),
            "target_players": selected.get("target_players", []),
            "probe_goal": selected.get("probe_goal", ""),
        }

    @staticmethod
    def _canonicalize_target_player_name(value) -> str:
        text = str(value or "").strip()
        if not text:
            return ""
        text = re.sub(r"\s+", " ", text)
        match = re.fullmatch(r"(?i)player[\s_-]*(\d+)", text)
        if match:
            return f"Player {int(match.group(1))}"
        return text

    @classmethod
    def _extract_target_player_utterances(cls, observation, target_players: list, observation_start_idx: int = 0) -> list:
        if not observation or not target_players:
            return []
        targets = {
            cls._canonicalize_target_player_name(player)
            for player in target_players
            if cls._canonicalize_target_player_name(player)
        }
        if not targets:
            return []
        extracted = []
        for msg in list(observation or [])[max(int(observation_start_idx or 0), 0) :]:
            agent_name = cls._canonicalize_target_player_name(getattr(msg, "agent_name", "") or "")
            if not agent_name or agent_name == "Moderator" or agent_name not in targets:
                continue
            content = msg.content[0] if isinstance(msg.content, (list, tuple)) else msg.content
            extracted.append(
                {
                    "player": agent_name,
                    "utterance": str(content),
                    "turn": getattr(msg, "turn", None),
                    "visible_to": getattr(msg, "visible_to", "all"),
                }
            )
        return extracted

    @classmethod
    def _extract_target_player_true_roles(cls, arg, target_players: list) -> list:
        if not target_players:
            return []
        roles_assignment = getattr(arg, "roles_assignment", None) if arg is not None else None
        if not isinstance(roles_assignment, dict):
            return []
        extracted = []
        for player in target_players:
            canonical = cls._canonicalize_target_player_name(player)
            if not canonical:
                continue
            role = roles_assignment.get(canonical) or roles_assignment.get(canonical.replace(" ", ""))
            if role is None:
                continue
            extracted.append({"player": canonical, "true_role": str(role)})
        return extracted

    @staticmethod
    def _extract_all_player_true_roles(arg) -> list:
        roles_assignment = getattr(arg, "roles_assignment", None) if arg is not None else None
        if not isinstance(roles_assignment, dict):
            return []
        normalized = []
        seen = set()
        for player, role in roles_assignment.items():
            canonical = DecisionPolicy._canonicalize_target_player_name(player)
            if not canonical or canonical in seen:
                continue
            seen.add(canonical)
            normalized.append({"player": canonical, "true_role": str(role)})
        normalized.sort(key=lambda item: int("".join(ch for ch in item["player"] if ch.isdigit()) or 0))
        return normalized

    @staticmethod
    def _should_persist_policy_memory(task_content: str, choice_task: bool, probe_intent) -> bool:
        if not probe_intent:
            return False
        # Formal probe-memory collection is intended for public speech turns, not
        # follow-up choice / voting prompts that can happen later in the same day.
        if choice_task:
            return False
        return True

    @staticmethod
    def _finalize_pending_memory_snapshot(arg, belief_state, observation, include_graph: bool):
        if arg is None:
            return
        store = getattr(arg, "probe_memory_store", None)
        if store is None or not getattr(arg, "save_memory", False):
            return
        pending_item = store.get_latest_pending(belief_state.agent_name)
        snapshot = MemoryContextSnapshot(**belief_state.to_memory_snapshot(include_graph=include_graph))
        target_player_utterances = []
        target_player_true_roles = []
        all_player_true_roles = DecisionPolicy._extract_all_player_true_roles(arg)
        if pending_item is not None:
            observation_start_idx = int(pending_item.metadata.get("observation_count_before", 0) or 0)
            probe_intent = getattr(pending_item, "probe_intent", None)
            target_players = list(getattr(probe_intent, "target_players", []) or [])
            target_player_utterances = DecisionPolicy._extract_target_player_utterances(
                observation=observation,
                target_players=target_players,
                observation_start_idx=observation_start_idx,
            )
            target_player_true_roles = DecisionPolicy._extract_target_player_true_roles(
                arg=arg,
                target_players=target_players,
            )
        store.finalize_latest_pending(
            belief_state.agent_name,
            snapshot,
            target_player_utterances=target_player_utterances,
            target_player_true_roles=target_player_true_roles,
            all_player_true_roles=all_player_true_roles,
        )

    @staticmethod
    def _persist_policy_memory_pending(
        arg,
        belief_state,
        role: str,
        turns: int,
        day_night: str,
        alives,
        response: str,
        include_graph: bool,
        observation_count: int,
        task_content: str = "",
        choice_task: bool = False,
    ):
        if arg is None or not getattr(arg, "save_memory", False):
            return
        store = getattr(arg, "probe_memory_store", None)
        if store is None:
            return
        probe_intent = getattr(belief_state, "current_probe_intent", None)
        if not DecisionPolicy._should_persist_policy_memory(task_content, choice_task, probe_intent):
            return
        context_before = MemoryContextSnapshot(**belief_state.to_memory_snapshot(include_graph=include_graph))
        probe_intent_record = None
        metadata = {
            "agent_name": belief_state.agent_name,
            "turn": turns,
            "phase": day_night,
            "role": role,
            "observation_count_before": int(observation_count or 0),
        }
        if probe_intent:
            probe_intent_record = ProbeIntentRecord(
                gap_id=str(probe_intent.get("gap_id", "")),
                gap_information=str(probe_intent.get("gap_information", "")),
                target_players=[
                    DecisionPolicy._canonicalize_target_player_name(player)
                    for player in (probe_intent.get("target_players", []) or [])
                    if DecisionPolicy._canonicalize_target_player_name(player)
                ],
                strategy_type=str(probe_intent.get("strategy_type", "")),
                strategy_id=str(probe_intent.get("strategy_id", "")),
                probe_goal=str(probe_intent.get("probe_goal", "")),
                public_utterance=str(probe_intent.get("public_utterance", "")),
                private_rationale=str(probe_intent.get("private_rationale", "")),
            )
            metadata["retrieved_memory_ids"] = [
                hint.get("memory_id")
                for hint in probe_intent.get("memory_hints", []) or []
                if isinstance(hint, dict) and hint.get("memory_id")
            ]
        item = PolicyMemoryItem(
            memory_id=str(probe_intent.get("memory_id", "")) if probe_intent else f"policy_{belief_state.agent_name}_{turns}_{day_night}",
            game_id=getattr(arg, "current_game_number", 0),
            turn=turns,
            phase=day_night,
            self_role=role,
            alive_players=[p for p in (alives or []) if p != "pass"],
            context_before=context_before,
            utterance=response,
            probe_intent=probe_intent_record,
            metadata=metadata,
        )
        store.add_pending(item)

    def _build_system_prompt(self, global_prompt: str, role: str) -> dict:
        bs = self.belief_state
        return build_decision_system_prompt(global_prompt, bs.role_desc, bs.agent_name, role)

    @staticmethod
    def _parse_choice_options(task_content: str, alives: list) -> list:
        match = re.search(r"\[([^\]]+)\]", task_content or "")
        if match:
            options = [opt.strip() for opt in match.group(1).split(",") if opt.strip()]
            return options
        return [player for player in (alives or []) if player != "pass"]

    def build_action_space(self, task_content: str, choice_task: bool, alives: list) -> dict:
        if choice_task:
            options = self._parse_choice_options(task_content, alives)
            legal_actions = [opt for opt in options if opt]
            return {"task_type": "choice", "legal_actions": legal_actions}
        return {"task_type": "speech", "legal_actions": ["speak"]}

    def build_decision_sketch(
        self,
        backend,
        arg,
        global_prompt: str,
        role: str,
        turns: int,
        day_night: str,
        task_content: str,
        action_space: dict,
    ) -> dict:
        probe_intent = getattr(self.belief_state, "current_probe_intent", None) or {}
        merged_from_probe = self._strategy_candidates_to_decision_sketch(probe_intent)
        if merged_from_probe:
            return merged_from_probe

        choice_task = action_space.get("task_type") == "choice"
        conn_method = getattr(arg, "use_api_server", 0) if arg else 0
        prompt = build_candidate_action_prompt(turns, day_night, role, task_content, choice_task)
        payload = {
            "belief_state": self.belief_state.to_decision_payload(),
            "action_space": action_space,
        }
        request = [
            self._build_system_prompt(global_prompt, role),
            {"role": "user", "content": prompt + "\n\nInput:\n" + json.dumps(payload, ensure_ascii=False)},
        ]
        response = backend._get_response(request, conn_method, max_tokens=420, T=0.1)
        schema_hint = (
            '{"candidate_actions":[{"action":"...","reason":"...","belief_refs":["..."]}],'
            '"selected_action":"...","selected_plan":"...","belief_refs":["..."]}'
        )
        parsed = self._repair_structure(
            self._parse_structured_response(backend, arg, response, schema_hint),
            backend=backend,
        )
        candidate_actions = parsed.get("candidate_actions", []) if isinstance(parsed, dict) else []
        matched_action = ""
        if choice_task:
            legal_actions = action_space.get("legal_actions", [])
            matched_action = self._match_legal_action_from_text(
                response,
                legal_actions,
                backend=backend,
            )
            normalized_candidates = []
            seen = set()
            for item in candidate_actions:
                mapped_action = self._match_legal_action_from_text(
                    item.get("action", ""),
                    legal_actions,
                    backend=backend,
                )
                if not mapped_action or mapped_action.lower() in seen:
                    continue
                cloned = dict(item)
                cloned["action"] = mapped_action
                normalized_candidates.append(cloned)
                seen.add(mapped_action.lower())
            candidate_actions = normalized_candidates
        if not candidate_actions:
            if choice_task:
                candidate_actions = self._build_choice_fallback_candidates(
                    action_space.get("legal_actions", []),
                    hinted_action=matched_action,
                )
            else:
                candidate_actions = [
                    {"action": "speak", "reason": "Fallback speaking action.", "belief_refs": []},
                ]
        elif choice_task and matched_action:
            prefixed_candidates = []
            seen = {matched_action.lower()}
            prefixed_candidates.append(
                {"action": matched_action, "reason": "Matched from raw model text.", "belief_refs": []}
            )
            for item in candidate_actions:
                action = self._normalize_action_token(item.get("action", ""))
                if not action or action.lower() in seen:
                    continue
                cloned = dict(item)
                cloned["action"] = action
                prefixed_candidates.append(cloned)
                seen.add(action.lower())
            candidate_actions = prefixed_candidates
        selected_action = parsed.get("selected_action") if isinstance(parsed, dict) else None
        if choice_task:
            selected_action = self._match_legal_action_from_text(
                selected_action or parsed.get("selected_plan", "") or response,
                [item.get("action", "") for item in candidate_actions],
                backend=backend,
            ) or selected_action
        if not selected_action:
            selected_action = candidate_actions[0].get("action", "")
        return {
            "candidate_actions": candidate_actions,
            "selected_action": selected_action,
            "selected_plan": parsed.get("selected_plan", "") if isinstance(parsed, dict) else "",
            "belief_refs": parsed.get("belief_refs", []) if isinstance(parsed, dict) else [],
        }

    def select_action(
        self,
        backend,
        arg,
        global_prompt: str,
        role: str,
        turns: int,
        day_night: str,
        task_content: str,
        decision_sketch: dict,
        evaluations: list,
    ) -> dict:
        conn_method = getattr(arg, "use_api_server", 0) if arg else 0
        candidate_actions = decision_sketch.get("candidate_actions", [])
        fallback_action = decision_sketch.get("selected_action", candidate_actions[0].get("action", "") if candidate_actions else "")
        if not evaluations:
            return {
                "selected_action": fallback_action,
                "selection_reason": decision_sketch.get("selected_plan", "No world-model consequence cards available."),
                "rejected_actions": [],
                "prediction_refs": [],
            }

        role_goal = {
            "werewolf": "Preserve the wolf camp, remove high-threat good players, and avoid exposure.",
            "seer": "Reveal or protect high-value information that helps eliminate werewolves.",
            "witch": "Protect good-side tempo, use consumables carefully, and preserve your credibility.",
            "guard": "Protect likely good players while avoiding predictable patterns.",
            "villager": "Improve public reasoning quality and eliminate likely werewolves.",
        }.get(role, "Advance your camp's win condition while staying consistent with known facts.")

        payload = {
            "belief_state": self.belief_state.to_decision_payload(),
            "role_goal": role_goal,
            "candidate_actions": candidate_actions,
            "consequence_cards": evaluations,
            "decision_sketch": {
                "selected_action": decision_sketch.get("selected_action", ""),
                "selected_plan": decision_sketch.get("selected_plan", ""),
                "belief_refs": decision_sketch.get("belief_refs", []),
            },
        }
        request = [
            self._build_system_prompt(global_prompt, role),
            {
                "role": "user",
                "content": build_action_selector_prompt(turns, day_night, role, task_content)
                + "\n\nInput:\n"
                + json.dumps(payload, ensure_ascii=False),
            },
        ]
        response = backend._get_response(request, conn_method, max_tokens=420, T=0.1)
        schema_hint = (
            '{"selected_action":"...","selection_reason":"...",'
            '"rejected_actions":[{"action":"...","reason":"..."}],"prediction_refs":["..."]}'
        )
        parsed = self._repair_structure(
            self._parse_structured_response(backend, arg, response, schema_hint),
            backend=backend,
        )
        if not isinstance(parsed, dict):
            parsed = {}
        selected_action = parsed.get("selected_action", fallback_action)
        if candidate_actions:
            legal = {str(item.get("action", "")) for item in candidate_actions}
            if selected_action not in legal:
                matched_action = self._match_legal_action_from_text(
                    parsed.get("selected_action", "") or parsed.get("selection_reason", "") or response,
                    list(legal),
                    backend=backend,
                )
                selected_action = matched_action or fallback_action
        best_evaluation = next((item for item in evaluations if item.get("action") == selected_action), None)
        prediction_refs = parsed.get("prediction_refs", [])
        if not prediction_refs and selected_action:
            prediction_refs = [f"predict({selected_action})"]
        selection_reason = parsed.get("selection_reason", "")
        if not selection_reason:
            selection_reason = decision_sketch.get("selected_plan", "")
        return {
            "selected_action": selected_action,
            "selection_reason": selection_reason,
            "rejected_actions": parsed.get("rejected_actions", []),
            "prediction_refs": prediction_refs,
            "best_evaluation": best_evaluation,
        }

    def realize_action(
        self,
        backend,
        arg,
        global_prompt: str,
        role: str,
        turns: int,
        day_night: str,
        task_content: str,
        choice_task: bool,
        selected_action: str,
        selection_reason: str,
        qa_prompt: list,
    ) -> str:
        hidden_info_rule = build_hidden_info_rule(role)
        werewolf_coordination_rule = build_werewolf_coordination_rule(role, day_night)
        probe_intent = getattr(self.belief_state, "current_probe_intent", None) or {}

        if choice_task:
            response = selected_action
            if not re.search(r"\bvote\b|\bkill\b|\byes\b|\bno\b|Player\s+\d+", response, re.IGNORECASE):
                if re.match(r"^Player\s+\d+$", response):
                    response = f"I vote to kill {response}."
            return response

        conn_method = getattr(arg, "use_api_server", 0) if arg else 0
        system_prompt = self._build_system_prompt(global_prompt, role)
        probe_prompt = self._probe_prompt_block(probe_intent)
        realization_payload = {
            "selected_action": selected_action,
            "selection_reason": selection_reason,
            "belief_state": self.belief_state.to_decision_payload(),
            "moderator_request": task_content,
        }
        final_prompt = build_realization_prompt(
            turns=turns,
            day_night=day_night,
            role=role,
            choice_task=choice_task,
            hidden_info_rule=hidden_info_rule,
            werewolf_coordination_rule=werewolf_coordination_rule,
        )
        request = [
            system_prompt,
            {"role": "user", "content": json.dumps(realization_payload, ensure_ascii=False)},
        ] + qa_prompt + [{"role": "system", "content": final_prompt + probe_prompt}]

        response = backend._get_response(request, conn_method, T=getattr(arg, "temperature", 0.2) if arg else 0.2, max_tokens=320)
        response = self._clean_response(response)
        response = self._extract_final_answer(response)
        response = backend.extract_text(response) if hasattr(backend, "extract_text") else response
        response = self._repair_text(response, backend=backend)
        response = self._clean_response(response).replace("\n", " ").replace("'''.", "").strip("'\"")
        return normalize_text_for_log(response)

    def decide(self, backend, observation, msgs, ques, state, arg, global_prompt: str, role_desc: str, log_handle=None):
        bs = self.belief_state
        turns = state[0] if len(state) > 0 else 0
        day_night = state[1] if len(state) > 1 else "daytime"
        role = state[2] if len(state) > 2 else ""
        alives = list(state[3]) if len(state) > 3 else []
        conn_method = getattr(arg, "use_api_server", 0) if arg else 0

        print(
            f"agent={bs.agent_name}, role={role}, turn={turns}, phase={day_night}, "
            f"obs={len(observation or [])}, conn_method={conn_method}",
            file=sys.stderr,
        )

        conversations = bs.build_conversations(observation)
        if not conversations:
            print(f"no conversations for {bs.agent_name}", file=sys.stderr)
            if log_handle:
                log_handle.close()
            return ""

        capabilities = getattr(arg, "agent_preset_capabilities", {}) or {}
        graph_enabled = bool(capabilities.get("use_graph", False))
        qa_prompt = []
        self._finalize_pending_memory_snapshot(
            arg=arg,
            belief_state=bs,
            observation=observation,
            include_graph=graph_enabled,
        )

        task = conversations[-1]
        task["role"] = "user"
        task_content = str(task.get("content", ""))
        choice_task = is_choice_task(task_content)
        summary = bs.prompt_summary()
        skip_first_night = bs.should_skip_first_night_analysis(turns, day_night)

        if log_handle:
            if summary:
                log_handle.write(normalize_text_for_log("- **Belief Summary**:\n" + self._format_belief_summary_for_log(summary)) + "\n\n")
            elif skip_first_night:
                first_night_note = get_first_night_note()
                log_handle.write(normalize_text_for_log(f"- **Belief Summary**: {first_night_note}") + "  \n\n")
            log_handle.write(normalize_text_for_log("- **Belief Trace**:\n" + bs.format_trace_log()) + "\n\n")
            probe_gap_log = bs.format_probe_gap_log()
            if probe_gap_log == "None":
                log_handle.write(normalize_text_for_log("- **Probe Gaps**: None") + "  \n\n")
            else:
                log_handle.write(normalize_text_for_log("- **Probe Gaps**:\n" + self._to_log_block(probe_gap_log, "json")) + "\n\n")
            probe_intent_log = bs.format_probe_intent_log()
            if probe_intent_log == "None":
                log_handle.write(normalize_text_for_log("- **Probe Intent**: None") + "  \n\n")
            else:
                log_handle.write(normalize_text_for_log("- **Probe Intent**:\n" + self._to_log_block(probe_intent_log, "json")) + "\n\n")

        action_space = self.build_action_space(task_content, choice_task, alives)
        if log_handle:
            log_handle.write(normalize_text_for_log("- **Action Space**:\n" + self._format_json_block_for_log(action_space)) + "\n\n")

        decision_sketch = self.build_decision_sketch(
            backend=backend,
            arg=arg,
            global_prompt=global_prompt,
            role=role,
            turns=turns,
            day_night=day_night,
            task_content=task_content,
            action_space=action_space,
        )
        if log_handle:
            log_handle.write(normalize_text_for_log("- **Decision Sketch**:\n" + self._format_json_block_for_log(decision_sketch)) + "\n\n")

        evaluations = []
        if log_handle:
            log_handle.write(normalize_text_for_log("- **World Model Evaluations**:\n" + self._format_json_block_for_log(evaluations)) + "\n\n")

        selection = {
            "selected_action": decision_sketch.get(
                "selected_action",
                decision_sketch.get("candidate_actions", [{}])[0].get("action", ""),
            ),
            "selection_reason": decision_sketch.get("selected_plan", ""),
            "rejected_actions": [],
            "prediction_refs": decision_sketch.get("belief_refs", []),
            "best_evaluation": None,
        }
        if log_handle:
            log_handle.write(normalize_text_for_log("- **Selection**:\n" + self._format_json_block_for_log(selection)) + "\n\n")

        if choice_task:
            try:
                response = self.realize_action(
                    backend=backend,
                    arg=arg,
                    global_prompt=global_prompt,
                    role=role,
                    turns=turns,
                    day_night=day_night,
                    task_content=task_content,
                    choice_task=choice_task,
                    selected_action=selection.get("selected_action", decision_sketch.get("selected_action", "")),
                    selection_reason=selection.get("selection_reason", decision_sketch.get("selected_plan", "")),
                    qa_prompt=qa_prompt,
                )
            except Exception as e:
                print(f"realize_action failed for {bs.agent_name}: {type(e).__name__}: {e}", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                raise
        else:
            response = selection.get("selected_action", decision_sketch.get("selected_action", "")) or ""

        self._persist_policy_memory_pending(
            arg=arg,
            belief_state=bs,
            role=role,
            turns=turns,
            day_night=day_night,
            alives=alives,
            response=response,
            include_graph=graph_enabled,
            observation_count=len(observation or []),
            task_content=task_content,
            choice_task=choice_task,
        )

        if choice_task and not self._has_turn_prefix(response):
            response = f"({turns}-th {day_night}) " + response
        response = normalize_text_for_log(response)

        if log_handle:
            log_handle.write(normalize_text_for_log(f"- **Final**: {response}") + "  \n\n")
            log_handle.close()
        print(f"response: {response}", file=sys.stderr)
        return response
