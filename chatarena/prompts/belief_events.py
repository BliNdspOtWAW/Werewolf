def build_event_extraction_system_prompt(global_prompt: str, role_desc: str) -> dict:
    return {
        "role": "system",
        "content": (
            f"{global_prompt.strip()}\n\n{role_desc}\n\n"
            "You are extracting high-value public events in a werewolf game for a belief system. "
            "Do not decide who is right. Focus on explicit claims, accusations, vote intentions, vote outcomes, "
            "public role reveals, moderator announcements, and contradiction candidates. "
            "Return exactly one valid JSON object and nothing else. Do not use markdown, code fences, or any explanatory text outside the JSON."
        ).strip(),
    }


def build_event_extraction_user_prompt(chat_history: str, turn, day_night: str, role: str) -> dict:
    return {
        "role": "user",
        "content": (
            f"Observed chat history:\n{chat_history}\n\n"
            f"This is turn {turn} during the {day_night}. The observing agent's role is {role}.\n"
            "Extract only salient public events. Output exactly one JSON object. Start with '{' and end with '}'. "
            "Do not add markdown, code fences, comments, or any text before or after the JSON. "
            "If a field has no items, return an empty array. Return JSON only in this shape:\n"
            "{"
            "\"important_events\":[{\"type\":\"...\",\"actor\":\"...\",\"target\":\"...\",\"content\":\"...\",\"turn\":0}],"
            "\"claims\":[{\"claimer\":\"...\",\"claimed_role\":\"...\",\"content\":\"...\",\"turn\":0}],"
            "\"accusations\":[{\"actor\":\"...\",\"target\":\"...\",\"label\":\"...\",\"content\":\"...\",\"turn\":0}],"
            "\"votes\":[{\"actor\":\"...\",\"target\":\"...\",\"content\":\"...\",\"turn\":0}],"
            "\"night_result_interpretations\":[{\"actor\":\"...\",\"content\":\"...\",\"turn\":0}],"
            "\"contradiction_candidates\":[{\"actor\":\"...\",\"content\":\"...\",\"turn\":0}],"
            "\"notes\":\"...\""
            "}"
        ),
    }
