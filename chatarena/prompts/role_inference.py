def build_identity_analysis_system_prompt(global_prompt: str, role_desc: str) -> dict:
    return {
        "role": "system",
        "content": (
            f"{global_prompt.strip()}\n\n{role_desc}\n\n"
            "You are doing hidden identity reasoning in a werewolf game. "
            "For the target player only, analyze their likely role using only public game information: "
            "speech content, logic changes, voting behavior, interactions, and contradictions. "
            "Do not lock identity from a single behavior; uncertainty must be preserved. "
            "Reason step by step first, then give the final structured answer."
        ).strip(),
    }


def build_identity_analysis_user_prompt(chat_history: str, player: str, turn, day_night: str) -> dict:
    return {
        "role": "user",
        "content": (
            f"Observed chat history:\n{chat_history}\n\n"
            f"Now analyze only {player}.\n"
            f"This is turn {turn} during the {day_night}. Use the latest visible public information up to now.\n"
            "You must separate confirmed facts from speculation. Do not upgrade a plausible theory into certainty.\n"
            "First think step by step about the strongest evidence, counter-evidence, and remaining uncertainty.\n"
            "Then output exactly these lines and no extra text:\n"
            "Werewolf: <high/medium/low>\n"
            "Seer: <high/medium/low>\n"
            "Witch: <high/medium/low>\n"
            "Guard: <high/medium/low>\n"
            "Villager: <high/medium/low>\n"
            "Most likely role: <one role or uncertain>\n"
            "Uncertainty: <one short sentence>"
        ),
    }


def build_incremental_identity_analysis_user_prompt(
    speaker: str,
    latest_public_utterance: str,
    turn,
    day_night: str,
    prior_role_belief,
    public_facts,
    relation_summary,
) -> dict:
    return {
        "role": "user",
        "content": (
            f"Latest public utterance by {speaker}:\n{latest_public_utterance}\n\n"
            f"This is turn {turn} during the {day_night}.\n"
            f"Prior first-order role belief about {speaker}:\n{prior_role_belief}\n\n"
            f"Current public facts:\n{public_facts}\n\n"
            f"Current relation summary:\n{relation_summary}\n\n"
            f"Update only the role belief for {speaker}. "
            "Treat the prior as soft context and use the latest public utterance as the new signal.\n"
            "Output exactly these lines and no extra text:\n"
            "Werewolf: <high/medium/low>\n"
            "Seer: <high/medium/low>\n"
            "Witch: <high/medium/low>\n"
            "Guard: <high/medium/low>\n"
            "Villager: <high/medium/low>\n"
            "Most likely role: <one role or uncertain>\n"
            "Uncertainty: <one short sentence>"
        ),
    }


def build_behavior_inference_system_prompt(global_prompt: str, role_desc: str) -> dict:
    return {
        "role": "system",
        "content": (
            f"{global_prompt.strip()}\n\n{role_desc}\n\n"
            "You are doing behavior-state inference in a werewolf game. "
            "Based on the target player's likely role and visible behavior, infer their current goal, behavior pattern, and likely next move. "
            "Think silently and output only the requested labeled lines."
        ).strip(),
    }


def build_incremental_behavior_inference_user_prompt(
    speaker: str,
    latest_public_utterance: str,
    turn,
    day_night: str,
    role_likelihoods,
    most_likely_role: str,
    uncertainty: str,
    public_facts,
    relation_summary,
) -> dict:
    return {
        "role": "user",
        "content": (
            f"Latest public utterance by {speaker}:\n{latest_public_utterance}\n\n"
            f"Target player: {speaker}\n"
            f"This is turn {turn} during the {day_night}.\n"
            f"Current role likelihoods: {role_likelihoods}\n"
            f"Most likely role: {most_likely_role}\n"
            f"Uncertainty: {uncertainty}\n"
            f"Current public facts:\n{public_facts}\n\n"
            f"Current relation summary:\n{relation_summary}\n\n"
            "Update only the behavior belief for the target based on the latest public utterance.\n"
            "Output exactly these lines:\n"
            "Current goal: <one short sentence>\n"
            "Behavior pattern: <one short phrase>\n"
            "Predicted next action: <one short sentence>\n"
            "Confidence: <a number between 0 and 1>"
        ),
    }


def build_behavior_inference_user_prompt(chat_history: str, player: str, turn, day_night: str, role_likelihoods, most_likely_role: str, uncertainty: str) -> dict:
    return {
        "role": "user",
        "content": (
            f"Observed chat history:\n{chat_history}\n\n"
            f"Target player: {player}\n"
            f"This is turn {turn} during the {day_night}. Use the latest visible public information up to now.\n"
            "You must separate confirmed facts from speculation. Do not assume hidden information that the target could not know.\n"
            f"Current role likelihoods: {role_likelihoods}\n"
            f"Most likely role: {most_likely_role}\n"
            f"Uncertainty: {uncertainty}\n\n"
            "Think silently. Output exactly these lines:\n"
            "Current goal: <one short sentence>\n"
            "Behavior pattern: <one short phrase>\n"
            "Predicted next action: <one short sentence>\n"
            "Confidence: <a number between 0 and 1>"
        ),
    }


def build_motive_inference_system_prompt(global_prompt: str, role_desc: str) -> dict:
    return build_behavior_inference_system_prompt(global_prompt, role_desc)


def build_motive_inference_user_prompt(chat_history: str, player: str, turn, day_night: str, role_likelihoods, most_likely_role: str, uncertainty: str) -> dict:
    return build_behavior_inference_user_prompt(
        chat_history,
        player,
        turn,
        day_night,
        role_likelihoods,
        most_likely_role,
        uncertainty,
    )


def build_second_order_belief_system_prompt(global_prompt: str, role_desc: str) -> dict:
    return {
        "role": "system",
        "content": (
            f"{global_prompt.strip()}\n\n{role_desc}\n\n"
            "You are doing second-order belief reasoning in a werewolf game. "
            "For one observer player, infer how that observer likely views all players, including their own current self-view, using only public information, "
            "plus the caller's first-order beliefs as a prior. Preserve uncertainty and do not invent private information. "
            "Return only the requested JSON object."
        ).strip(),
    }


def build_second_order_belief_user_prompt(
    chat_history: str,
    observer_player: str,
    turn,
    day_night: str,
    observer_first_order,
    target_first_order_map,
    public_facts,
    relation_summary,
) -> dict:
    return {
        "role": "user",
        "content": (
            f"Observed chat history:\n{chat_history}\n\n"
            f"Observer player: {observer_player}\n"
            f"This is turn {turn} during the {day_night}. Use the latest visible public information up to now.\n"
            "Infer what the observer likely believes about each other player. "
            "Use the provided first-order beliefs only as soft priors, not as ground truth.\n\n"
            f"Observer first-order prior:\n{observer_first_order}\n\n"
            f"Target first-order priors:\n{target_first_order_map}\n\n"
            f"Public facts:\n{public_facts}\n\n"
            f"Relation summary:\n{relation_summary}\n\n"
            "Also include the observer's current self-view, meaning how the observer likely frames their own role, goals, and expected next move from their own perspective.\n"
            "Return only strict second-order beliefs about how the observer sees all relevant players plus the observer self-view.\n"
            "Return JSON only in exactly this shape:\n"
            '{"self_view":{"role_levels":{"werewolf":"high|medium|low|uncertain","seer":"high|medium|low|uncertain","witch":"high|medium|low|uncertain","guard":"high|medium|low|uncertain","villager":"high|medium|low|uncertain"},"top_role":"werewolf|seer|witch|guard|villager|uncertain","uncertainty_note":"...","current_goal":"...","behavior_pattern":"...","predicted_next_action":"...","confidence":0.0},"targets":[{"player":"Player X","role_levels":{"werewolf":"high|medium|low|uncertain","seer":"high|medium|low|uncertain","witch":"high|medium|low|uncertain","guard":"high|medium|low|uncertain","villager":"high|medium|low|uncertain"},"top_role":"werewolf|seer|witch|guard|villager|uncertain","uncertainty_note":"...","current_goal":"...","behavior_pattern":"...","predicted_next_action":"...","confidence":0.0}]}'
        ),
    }


def build_incremental_second_order_belief_user_prompt(
    speaker_player: str,
    latest_public_utterance: str,
    mentioned_targets,
    turn,
    day_night: str,
    speaker_first_order,
    target_first_order_map,
    prior_second_order_targets,
    public_facts,
    relation_summary,
) -> dict:
    return {
        "role": "user",
        "content": (
            f"Latest public utterance by {speaker_player}:\n{latest_public_utterance}\n\n"
            f"Speaker player: {speaker_player}\n"
            f"Mentioned target players: {mentioned_targets}\n"
            f"This is turn {turn} during the {day_night}.\n"
            "Update only the strict second-order beliefs for how the speaker sees the mentioned target players. "
            "Do not infer beliefs about unmentioned targets.\n\n"
            f"Updated first-order prior about the speaker:\n{speaker_first_order}\n\n"
            f"Target first-order priors:\n{target_first_order_map}\n\n"
            f"Prior second-order targets for this speaker:\n{prior_second_order_targets}\n\n"
            f"Current public facts:\n{public_facts}\n\n"
            f"Current relation summary:\n{relation_summary}\n\n"
            "Also update the speaker's current self-view based on their own utterance and the public situation.\n"
            "Return JSON only in exactly this shape:\n"
            '{"self_view":{"role_levels":{"werewolf":"high|medium|low|uncertain","seer":"high|medium|low|uncertain","witch":"high|medium|low|uncertain","guard":"high|medium|low|uncertain","villager":"high|medium|low|uncertain"},"top_role":"werewolf|seer|witch|guard|villager|uncertain","uncertainty_note":"...","current_goal":"...","behavior_pattern":"...","predicted_next_action":"...","confidence":0.0},"targets":[{"player":"Player X","role_levels":{"werewolf":"high|medium|low|uncertain","seer":"high|medium|low|uncertain","witch":"high|medium|low|uncertain","guard":"high|medium|low|uncertain","villager":"high|medium|low|uncertain"},"top_role":"werewolf|seer|witch|guard|villager|uncertain","uncertainty_note":"...","current_goal":"...","behavior_pattern":"...","predicted_next_action":"...","confidence":0.0}]}'
        ),
    }
