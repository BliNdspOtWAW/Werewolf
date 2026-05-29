import json
import re

from ...prompts import build_event_extraction_system_prompt, build_event_extraction_user_prompt


class BeliefEventExtractor:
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

    def extract(self, backend, global_prompt: str, turn, day_night: str, role: str) -> dict:
        bs = self.belief_state
        chat_history = bs.build_chat_history()
        if chat_history == "(No messages yet.)":
            return {"important_events": [], "claims": [], "accusations": [], "votes": [], "notes": "no public history"}

        conn_method = getattr(bs.arg, "use_api_server", 0) if bs.arg else 0
        system_msg = build_event_extraction_system_prompt(global_prompt, bs.role_desc)
        user_msg = build_event_extraction_user_prompt(chat_history, turn, day_night, role)
        response = backend._get_response([system_msg, user_msg], conn_method, max_tokens=450, T=0.1)
        parsed = self._extract_json_block(response)
        if not isinstance(parsed, dict):
            parsed = {}
        return {
            "important_events": parsed.get("important_events", []),
            "claims": parsed.get("claims", []),
            "accusations": parsed.get("accusations", []),
            "votes": parsed.get("votes", []),
            "night_result_interpretations": parsed.get("night_result_interpretations", []),
            "contradiction_candidates": parsed.get("contradiction_candidates", []),
            "notes": parsed.get("notes", ""),
        }
