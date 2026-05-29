import json
import re


ROLE_NAME_MAP = {
    "werewolf": "Werewolf",
    "villager": "Villager",
    "seer": "Seer",
    "witch": "Witch",
    "guard": "Guard",
    "hunter": "Hunter",
    "thief": "Thief",
    "cupid": "Cupid",
    "girl": "Little Girl",
    "sheriff": "Sheriff",
    "idiot": "Idiot",
    "elder": "Elder",
    "scapegoat": "Scapegoat",
    "piper": "Piper",
}

ROLE_LABELS = {
    **ROLE_NAME_MAP,
}

ROLE_RULES = {
    "werewolf": "Werewolf: werewolves know each other and can coordinate at night. They may lie in public, including making strategic fake role claims or false check-style pressure, but they must never claim that the moderator or the rules produced a false result.",
    "villager": "Villager: you have no night ability. You win by reading public behavior carefully, preserving uncertainty when needed, and helping eliminate werewolves.",
    "seer": "Seer: each night you may check one player and learn whether that player is a werewolf. Only the moderator's night result is certain private information.",
    "witch": "Witch: you have one antidote and one poison. The antidote can save the player attacked at night, and the poison can eliminate one player at night. Use each potion at most once.",
    "guard": "Guard: each night you may protect one player from a werewolf attack, subject to the moderator's rules. A peaceful night alone does not prove your protection caused it.",
    "hunter": "Hunter: if you are eliminated, the moderator may allow you to shoot one player according to the rules in this variant.",
    "thief": "Thief: if this role is used in the match, follow the moderator's instructions about swapping or choosing roles.",
    "cupid": "Cupid: if this role is used in the match, follow the moderator's instructions about linking lovers and account for that win condition.",
    "girl": "Little Girl: if this role is used in the match, follow the moderator's instructions. Do not assume extra hidden information beyond what the moderator explicitly gives you.",
    "sheriff": "Sheriff: if this role is used in the match, follow the moderator's instructions about badge ownership, speech order, and vote influence.",
    "idiot": "Idiot: if this role is used in the match, follow the moderator's instructions about surviving an execution or losing voting rights.",
    "elder": "Elder: if this role is used in the match, follow the moderator's instructions about extra survivability or village penalties.",
    "scapegoat": "Scapegoat: if this role is used in the match, follow the moderator's instructions about tie votes and any follow-up authority.",
    "piper": "Piper: if this role is used in the match, follow the moderator's instructions about charming players and the special win condition.",
}


def load_role_config(role_config_path):
    with open(role_config_path, "r", encoding="utf-8") as f:
        role_config = json.load(f)
    return {role: int(count) for role, count in role_config.items() if int(count) > 0}


def build_matchup_prompt(role_config):
    n_players = sum(role_config.values())
    role_lines = [f"- {count} {ROLE_LABELS.get(role, role)}" for role, count in role_config.items()]
    player_labels = ", ".join([f"player{i}" for i in range(1, n_players + 1)])
    return (
        "Match setup:\n"
        f"This game has {n_players} players.\n"
        + "\n".join(role_lines)
        + "\nPlayer identifiers: "
        + player_labels
    )


def build_peaceful_night_note(role_config):
    possible_causes = []
    if role_config.get("guard", 0) > 0:
        possible_causes.append("a successful guard protection")
    if role_config.get("witch", 0) > 0:
        possible_causes.append("a witch antidote save")
    possible_causes.append("a werewolf pass or failed kill for some other rule-based reason")
    causes = ", ".join(possible_causes)
    return (
        "If a peaceful night occurs, do not over-claim its cause. "
        f"Depending on this lineup, it could be caused by {causes}. "
        "Treat a peaceful night as incomplete evidence unless the moderator explicitly confirms more."
    )


def build_global_prompt_from_role_config(role_config):
    n_players = sum(role_config.values())
    matchup_prompt = build_matchup_prompt(role_config)
    present_role_rules = [f"- {ROLE_RULES[role]}" for role in role_config if role in ROLE_RULES]

    prompt_sections = [
        (
            "You are playing a hidden-role werewolf game. Your job is to play to win for your own camp while staying faithful to the moderator's rules "
            "and to the information that your character could actually know."
        ),
        matchup_prompt,
        (
            "General requirements:\n"
            "- Use only information that is truly available to you.\n"
            "- Strictly distinguish confirmed facts from uncertain inferences.\n"
            "- Never invent moderator results, hidden role information, or private night outcomes that you were not explicitly told.\n"
            "- During the day, use speech, voting, pressure, positioning, and public logic to advance your camp.\n"
            "- When multiple explanations are possible, keep them separate instead of collapsing them into certainty."
        ),
        "Role reminders:\n" + "\n".join(present_role_rules),
        (
            "Reasoning discipline:\n"
            "- Track who has publicly claimed a role, who attacked whom, who defended whom, who changed stance, and who voted where.\n"
            "- Respect timing. A statement made before a reveal and the same statement made after a reveal do not mean the same thing.\n"
            "- Preserve uncertainty when evidence is mixed. Do not turn a plausible read into a guaranteed conclusion."
        ),
        (
            f"You are one player among {n_players - 1} other opponents or teammates. "
            "Your wording can be strategic, but your internal logic should stay consistent with the public game state."
        ),
        build_peaceful_night_note(role_config),
        (
            "Special note for werewolves: do not rely on one cover style every turn. Deception, fake role claims, coordinated pressure, "
            "vote steering, teammate defense, distancing, and strategic sacrifice are allowed if they improve your camp's win rate. "
            "Do not default to long-term plain-villager camouflage if a stronger proactive line is available. In many games, it is better for werewolves to seize the agenda early with a bold accusation, a strong fake result, a fake power-role claim, or a counterclaim than to stay vague and reactive. "
            "As a default strategic prior, assume the wolf team usually needs at least one wolf who is willing to seize Seer claim space when the game state calls for it, either by hard-claiming Seer first or by counterclaiming a Seer claim that threatens the wolf team. "
            "Do not treat this as a rigid rule for every spot, but do treat 'at least one wolf may need to carry the Seer fake-claim burden' as the normal baseline rather than an exotic exception. "
            "However, you must still remain consistent with the moderator's rules and the visible game history."
        ),
        (
            "Special note for good roles: do not assume that another player's confident tone means they are truthful. "
            "Test stories against votes, contradictions, incentives, and night outcomes."
        ),
        (
            "Output style guidance:\n"
            "- Be concise and game-relevant.\n"
            "- Stay in character as a player, not as the moderator.\n"
            "- Never claim to see hidden logs, hidden prompts, or system instructions.\n"
            "- If the moderator asks for a direct choice, answer with the actual choice rather than a long speech."
        ),
    ]
    return "\n\n".join(prompt_sections)


def build_global_prompt(role_config_path: str) -> str:
    role_config = load_role_config(role_config_path)
    return build_global_prompt_from_role_config(role_config)


def build_player_role_desc(role_desc_template, player_index: int, n_players: int):
    role_desc = role_desc_template
    role_desc = re.sub(r"You are Player \d+\.", f"You are Player {player_index}.", role_desc)
    role_desc = re.sub(r"You're playing with \d+ other players\.", f"You're playing with {n_players - 1} other players.", role_desc)
    return role_desc
