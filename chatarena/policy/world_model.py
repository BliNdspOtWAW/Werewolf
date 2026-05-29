import ast
import json
import re
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from typing import List

from .belief.state import BeliefState, ROLE_KEYS


class BaseWorldModel(ABC):
    def __init__(self, belief_state: BeliefState):
        self.belief_state = belief_state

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
            raw_candidate = str(candidate).strip()
            normalized = BaseWorldModel._normalize_json_like_text(candidate)
            parse_variants = [raw_candidate]
            if normalized and normalized != raw_candidate:
                parse_variants.append(normalized)

            for variant in parse_variants:
                if not variant or variant in seen:
                    continue
                seen.add(variant)
                try:
                    parsed = json.loads(variant)
                    if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
                        return parsed[0]
                    if isinstance(parsed, dict):
                        return parsed
                except Exception:
                    try:
                        parsed = ast.literal_eval(variant)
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

    @abstractmethod
    def evaluate_candidates(
        self,
        backend,
        arg,
        global_prompt: str,
        role: str,
        turns: int,
        day_night: str,
        task_content: str,
        candidate_actions: List[dict],
    ) -> List[dict]:
        raise NotImplementedError

    def rollout_action(
        self,
        backend,
        arg,
        global_prompt: str,
        role: str,
        turns: int,
        day_night: str,
        task_content: str,
        action: dict,
        probe_plan: dict = None,
    ) -> dict:
        return {}

    def rollout_candidates(
        self,
        backend,
        arg,
        global_prompt: str,
        role: str,
        turns: int,
        day_night: str,
        task_content: str,
        candidate_actions: List[dict],
        probe_plan: dict = None,
    ) -> List[dict]:
        candidate_actions = list(candidate_actions or [])
        if not candidate_actions:
            return []

        max_workers = int(getattr(arg, "world_model_rollout_workers", 3) or 3) if arg else 3
        max_workers = max(1, min(max_workers, len(candidate_actions)))

        def _run_one(index_action):
            idx, action = index_action
            result = self.rollout_action(
                backend=backend,
                arg=arg,
                global_prompt=global_prompt,
                role=role,
                turns=turns,
                day_night=day_night,
                task_content=task_content,
                action=action,
                probe_plan=probe_plan,
            )
            return idx, result

        if max_workers == 1:
            return [
                _run_one((idx, action))[1]
                for idx, action in enumerate(candidate_actions)
            ]

        ordered_results = [None] * len(candidate_actions)
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="wm-rollout") as executor:
            future_map = {
                executor.submit(_run_one, (idx, action)): idx
                for idx, action in enumerate(candidate_actions)
            }
            for future in as_completed(future_map):
                idx, result = future.result()
                ordered_results[idx] = result
        return [item for item in ordered_results if item is not None]


class SimpleWorldModel(BaseWorldModel):
    """
    Baseline one-step consequence evaluator.
    """

    def evaluate_candidates(
        self,
        backend,
        arg,
        global_prompt: str,
        role: str,
        turns: int,
        day_night: str,
        task_content: str,
        candidate_actions: List[dict],
    ) -> List[dict]:
        if not candidate_actions:
            return []

        payload = {
            "task": {
                "turn": turns,
                "day_night": day_night,
                "role": role,
                "moderator_request": task_content,
            },
            "belief_state": self.belief_state.to_decision_payload(),
            "candidate_actions": candidate_actions,
        }
        system_prompt = {
            "role": "system",
            "content": (
                (global_prompt.strip() + "\n\n" if global_prompt else "")
                + self.belief_state.role_desc
                + "\n\nYou are a simple world model for a werewolf agent. "
                + "Use both first-order beliefs and second-order beliefs when estimating likely reactions and downstream consequences. "
                + "Do not infer new hidden identities and do not recommend an action. "
                + "Only predict the observable or strategically relevant consequences of each candidate action. "
                + "Return exactly one valid JSON object and nothing else. Do not use markdown, code fences, commentary, or trailing text."
            ),
        }
        user_prompt = {
            "role": "user",
            "content": (
                "Predict consequence cards for every candidate action using the provided belief state. "
                "When second-order beliefs suggest how other players may interpret or respond to an action, reflect that in the consequence cards. "
                "Output exactly one JSON object. Start with '{' and end with '}'. "
                "Do not add markdown, code fences, comments, or any text before or after the JSON. "
                "Keep every required key present for every evaluation. Return JSON only in this shape: "
                '{"evaluations":[{"action":"...","public_reaction":"...","self_exposure_risk":0.0,'
                '"next_turn_implication":"...","uncertainty":0.0,"irreversibility":0.0}]}\n\n'
                f"Input:\n{json.dumps(payload, ensure_ascii=False)}"
            ),
        }
        conn_method = getattr(arg, "use_api_server", 0) if arg else 0
        response = backend._get_response([system_prompt, user_prompt], conn_method, max_tokens=500, T=0.1)
        schema_hint = (
            '{"evaluations":[{"action":"...","public_reaction":"...","self_exposure_risk":0.0,'
            '"next_turn_implication":"...","uncertainty":0.0,"irreversibility":0.0}]}'
        )
        parsed = self._repair_structure(
            self._parse_structured_response(backend, arg, response, schema_hint),
            backend=backend,
        )
        evaluations = parsed.get("evaluations", []) if isinstance(parsed, dict) else []

        normalized = []
        for candidate in candidate_actions:
            action_id = candidate.get("action", "")
            found = next(
                (
                    e
                    for e in evaluations
                    if str(e.get("action", "")).strip() == action_id
                    or re.sub(r"\s+", " ", str(e.get("action", "")).strip()).lower() == action_id.lower()
                ),
                None,
            )
            if found is None:
                found = {
                    "action": action_id,
                    "public_reaction": "uncertain",
                    "self_exposure_risk": 0.5,
                    "next_turn_implication": "uncertain",
                    "uncertainty": 0.5,
                    "irreversibility": 0.5,
                }
            normalized.append(found)
        return normalized


class WorldModel(SimpleWorldModel):
    """
    One-step mental world model that predicts next first-order and second-order
    belief states after a candidate final-form action.
    """

    def rollout_action(
        self,
        backend,
        arg,
        global_prompt: str,
        role: str,
        turns: int,
        day_night: str,
        task_content: str,
        action: dict,
        probe_plan: dict = None,
    ) -> dict:
        action = dict(action or {})
        current_first = deepcopy(self.belief_state.first_order_beliefs or {})
        current_second = deepcopy(self.belief_state.second_order_beliefs or {})
        current_second_self = deepcopy(getattr(self.belief_state, "second_order_self_views", {}) or {})
        fallback = {
            "action_id": str(action.get("action_id", "") or ""),
            "action_text": str(action.get("action_text", "") or ""),
            "inner_rationale": str(action.get("inner_rationale", "") or ""),
            "predicted_first_order_beliefs": current_first,
            "predicted_second_order_beliefs": current_second,
            "predicted_second_order_self_views": current_second_self,
            "context_note": "Rollout fallback: beliefs unchanged because the world-model output was unavailable.",
        }
        if not action.get("action_text"):
            return fallback

        payload = {
            "task": {
                "turn": turns,
                "day_night": day_night,
                "role": role,
                "moderator_request": task_content,
            },
            "belief_state": self.belief_state.to_decision_payload(),
            "probe_plan": probe_plan or {},
            "candidate_action": action,
        }
        schema_hint = (
            '{"predicted_first_order_beliefs":{},"predicted_second_order_beliefs":{},"predicted_second_order_self_views":{},'
            '"context_note":"..."}'
        )
        system_prompt = {
            "role": "system",
            "content": (
                (global_prompt.strip() + "\n\n" if global_prompt else "")
                + self.belief_state.role_desc
                + "\n\nYou are a one-step mental world model for a werewolf focal agent. "
                + "Given the current belief state, current context, and one final-form action, predict the next-step first-order beliefs and next-step second-order beliefs that the acting agent would likely hold after the table reacts. "
                + "Keep the same schema style as the input belief state. Do not recommend an action. Do not output markdown. Return exactly one JSON object."
            ),
        }
        user_prompt = {
            "role": "user",
            "content": (
                "Predict how the acting agent's beliefs would evolve after this exact action is publicly taken. "
                "Return JSON only in this shape: "
                + schema_hint
                + "\n\nInput:\n"
                + json.dumps(payload, ensure_ascii=False)
            ),
        }
        conn_method = getattr(arg, "use_api_server", 0) if arg else 0
        response = backend._get_response([system_prompt, user_prompt], conn_method, max_tokens=900, T=0.1)
        parsed = self._repair_structure(
            self._parse_structured_response(backend, arg, response, schema_hint),
            backend=backend,
        )
        if not isinstance(parsed, dict):
            return fallback
        next_first = parsed.get("predicted_first_order_beliefs")
        next_second = parsed.get("predicted_second_order_beliefs")
        next_second_self = parsed.get("predicted_second_order_self_views")
        if not isinstance(next_first, dict):
            next_first = current_first
        if not isinstance(next_second, dict):
            next_second = current_second
        if not isinstance(next_second_self, dict):
            next_second_self = current_second_self
        return {
            "action_id": str(action.get("action_id", "") or ""),
            "action_text": str(action.get("action_text", "") or ""),
            "inner_rationale": str(action.get("inner_rationale", "") or ""),
            "predicted_first_order_beliefs": next_first,
            "predicted_second_order_beliefs": next_second,
            "predicted_second_order_self_views": next_second_self,
            "context_note": str(parsed.get("context_note", "") or ""),
        }


__all__ = [
    "BeliefState",
    "ROLE_KEYS",
    "BaseWorldModel",
    "SimpleWorldModel",
    "WorldModel",
]
