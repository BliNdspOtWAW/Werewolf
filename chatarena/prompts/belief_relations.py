def build_relation_summary_system_prompt(global_prompt: str, role_desc: str) -> dict:
    return {
        "role": "system",
        "content": (
            f"{global_prompt.strip()}\n\n{role_desc}\n\n"
            "You are summarizing public player-to-player relations in a werewolf game for a belief system. "
            "Focus on support, opposition, suspicion, defense, following, and soft coordination signals. "
            "Do not infer hidden roles directly. Return exactly one valid JSON object and nothing else. "
            "Do not use markdown, code fences, or any explanatory text outside the JSON."
        ).strip(),
    }


def build_relation_summary_user_prompt(chat_history: str, turn, day_night: str, role: str) -> dict:
    return {
        "role": "user",
        "content": (
            f"Observed chat history:\n{chat_history}\n\n"
            f"This is turn {turn} during the {day_night}. The observing agent's role is {role}.\n"
            "Output exactly one JSON object. Start with '{' and end with '}'. "
            "Do not add markdown, code fences, comments, or any text before or after the JSON. "
            "If a field has no items, return an empty array. Return JSON only in this shape:\n"
            "{"
            "\"supports\":[{\"source\":\"...\",\"target\":\"...\",\"content\":\"...\",\"turn\":0}],"
            "\"opposes\":[{\"source\":\"...\",\"target\":\"...\",\"content\":\"...\",\"turn\":0}],"
            "\"suspects\":[{\"source\":\"...\",\"target\":\"...\",\"content\":\"...\",\"turn\":0}],"
            "\"defends\":[{\"source\":\"...\",\"target\":\"...\",\"content\":\"...\",\"turn\":0}],"
            "\"follows\":[{\"source\":\"...\",\"target\":\"...\",\"content\":\"...\",\"turn\":0}],"
            "\"coordination_signals\":[{\"source\":\"...\",\"target\":\"...\",\"content\":\"...\",\"turn\":0}],"
            "\"notes\":\"...\""
            "}"
        ),
    }
