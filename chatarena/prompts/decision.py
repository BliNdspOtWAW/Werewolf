def is_choice_task(content: str) -> bool:
    text = content or ""
    return "Choose" in text or "choose" in text or "vote to" in text or "Yes, No" in text


def build_decision_system_prompt(global_prompt: str, role_desc: str, agent_name: str, role: str) -> dict:
    deception_clause = (
        "If you are a werewolf, you may strategically disguise your identity, make deceptive claims, or present false role information when it helps your camp. "
        "However, you still must not claim that the moderator or the game rules made an error."
        if role == "werewolf"
        else "Never treat a plausible explanation as confirmed private information unless the moderator explicitly told you so."
    )
    system_content = (
        (global_prompt.strip() + "\n\n" if global_prompt else "")
        + role_desc
        + "\n\n"
        + f"The following is the chat history you observed. You are {agent_name}, the {role}."
        + "\n\n"
        + "Keep belief state, world-model prediction, action selection, and final realization consistent. "
        + "Use both first-order beliefs and second-order beliefs when they are available. "
        + "Strictly distinguish known facts from uncertain inferences. "
        + deception_clause + " "
        + "For example, after a peaceful night, a guard cannot know for sure whether it was caused by their protection, a witch save, or a werewolf pass."
    )
    return {"role": "system", "content": system_content}


def build_question_selection_prompt(agent_name: str, role: str, turns: int, day_night: str, initial_question: str, retrieve_question: str) -> str:
    return (
        f"Now its the {turns}-th {day_night}. Given the game rules and conversations above, assuming you are {agent_name}, the {role}, and "
        f"to complete the instructions of the moderator, you need to think about a few questions clearly first.\n"
        f"{initial_question}\n\nDo not select or answer the questions above. Choose only three that you think are the most important from the list below:\n\n"
        f"{retrieve_question}\n\nPlease repeat the three important questions of your choice, separating them with '#'.<EOS>"
    )


def build_self_questions_prompt(agent_name: str, role: str, turns: int, day_night: str, initial_question: str, selected_question: str) -> str:
    return (
        f"Now its the {turns}-th {day_night}. Given the game rules and conversations above, assuming you are {agent_name}, the {role}.\n\n"
        f"{initial_question}\n{selected_question}\n\nDo not answer these questions. Ask two important questions in first person, separating them with '#'.<EOS>"
    )


def build_similarity_answer_prompt(agent_name: str, role: str, turns: int, day_night: str, question: str, len_answers: int, answers_str: str) -> str:
    return (
        f"Now its the {turns}-th {day_night}. Assuming you are {agent_name}, the {role}, for question:\n{question}\n\n"
        f"There are {len_answers} possible answers:\n{answers_str}\n\nGenerate the correct answer in first person, no more than 2 sentences.<EOS>"
    )


def build_role_identity_question_prompt(agent_name: str, role: str, turns: int, day_night: str, question: str) -> str:
    return (
        f"Now its the {turns}-th {day_night}. Assuming you are {agent_name}, the {role}, {question} "
        f"Only generate the player name and its possible role. If no clue, generate 'No identity clues revealed.'. First person, no more than 3 sentences.<EOS>"
    )


def build_summary_injection(summary: str) -> str:
    return (
        "\n\n" + summary + "\n\n"
        + "This summary is a readable view of the current belief state. Keep all later planning and realization consistent with it."
    )


def get_first_night_note() -> str:
    return (
        "This is the first night. Public information is still limited, but you should actively design the strongest opening strategy for your camp "
        "based on the game rules, your own role information, teammate information if any, and any directly observed facts. "
        "Do not default to a cautious or passive line if a stronger proactive plan is available."
    )


def build_hidden_info_rule(role: str) -> str:
    if role == "werewolf":
        return (
            "You may strategically disguise your identity or make deceptive role claims for your camp, and you should seriously consider proactive fake claims or counterclaims when they create better public tempo than passive camouflage. "
            "As a normal strategic baseline, assume the wolf team often needs at least one wolf to be prepared to occupy Seer claim space, either through an early fake Seer claim or a direct Seer counterclaim when pressure lands on the pack. "
            "Do not treat hard-claiming Seer yourself as an exotic last resort; treat it as one of the basic werewolf strategies that should be used whenever it is the best way to seize or protect tempo. "
            "The moderator or the game rules are always right."
        )
    return "Never state that you know a hidden night result unless the moderator explicitly told you so."


def build_werewolf_strategy_guidance(role: str, day_night: str, choice_task: bool, stage: str) -> str:
    if role != "werewolf":
        return ""
    if stage == "candidate":
        return (
            "If you are a werewolf, include active deception options, not only hiding: pressure a non-werewolf, steer a vote, "
            "question a player, soft-defend or distance from a teammate, or prepare a false claim if pressured. "
            "Unless the visible history clearly makes it suicidal, include at least one serious Seer-claim-space option in your strategic consideration set: an early fake Seer line, a direct Seer counterclaim, or a fake check-result line that can plausibly anchor the day. "
            "Also include at least one assertive agenda-seizing option whenever plausible, such as a fake seer line, a counterclaim, a strong fake information push, or an aggressive role-based accusation. "
        )
    if stage == "selector":
        return (
            "If you are a werewolf, prefer the option that best changes public suspicion, protects wolf tempo, or improves your future cover, "
            "while staying consistent with visible history. When a bold lie or role contest is plausible, prefer that over bland villager camouflage that gives your camp no initiative. "
            "In ordinary claim fights, weight options that preserve or seize Seer claim space more heavily than passive denial, because the wolf team usually needs at least one member willing to carry that burden. "
        )
    if stage == "realization" and not choice_task and day_night == "daytime":
        return (
            "If you are a werewolf speaking publicly, your final message must include at least one concrete social move: "
            "a suspicion, defense, vote suggestion, pointed question, role hint, or role claim. "
            "Do not only say that you will stay silent, hide your identity, or wait for more information. "
            "If a decisive fake claim, counterclaim, or hard push is strategically stronger and still consistent with visible history, prefer that over generic villager filler. "
            "When the table is forcing claim resolution, do not act as though Seer claim space is untouchable; if your camp needs it, be willing to occupy it. "
        )
    if stage == "realization" and choice_task:
        return (
            "If you are a werewolf making a choice, keep the choice aligned with pressure, vote steering, teammate defense, distancing, or survival. "
        )
    return ""


def build_werewolf_coordination_rule(role: str, day_night: str) -> str:
    if role == "werewolf" and day_night == "daytime":
        return (
            "If you are a werewolf during the daytime, incorporate your team's prior night discussion and coordination plan into your speaking or voting strategy. "
            "Treat the night coordination plan as the default line for the day, not as a weak suggestion. "
            "If the night plan explicitly assigned you a role-claim duty, counterclaim duty, fake-check duty, or another concrete public move, and the visible daytime trigger for that plan has now occurred, execute that assigned move by default. "
            "If the plan assigned you the Seer-claim burden, then your baseline werewolf strategy in that spot is that you yourself hard-claim Seer and carry the fake-check line, rather than waiting for someone else to do it. "
            "Do not refer vaguely to the need for 'someone' to claim when the night plan already assigned that duty to you. "
        )
    return ""


def build_candidate_action_prompt(turns: int, day_night: str, role: str, task_content: str, choice_task: bool) -> str:
    task_type = "choice" if choice_task else "speech"
    return (
        f"Now its the {turns}-th {day_night}. You are the {role}. "
        f"The moderator request is:\n{task_content}\n\n"
        f"Produce a concise decision sketch for this {task_type} task using the provided belief state only. "
        "Use first-order beliefs to estimate hidden roles and likely actions, and use second-order beliefs to estimate how other players may interpret the table or react. "
        + build_werewolf_strategy_guidance(role, day_night, choice_task, "candidate")
        + "Return exactly one valid JSON object and nothing else. Do not use markdown, code fences, commentary, or trailing text. "
        + "Start with '{' and end with '}'. Keep every required key present. "
        + "Return JSON only in this shape: "
        + '{"candidate_actions":[{"action":"...","reason":"...","belief_refs":["..."]}],"selected_action":"...","selected_plan":"...","belief_refs":["..."]}'
    )


def build_action_selector_prompt(turns: int, day_night: str, role: str, task_content: str) -> str:
    return (
        f"Now its the {turns}-th {day_night}. You are the {role}. "
        f"The moderator request is:\n{task_content}\n\n"
        "You are the final action selector. Do not score actions numerically and do not invent new actions. "
        "Use only the provided belief state, current role goal, candidate actions, and consequence cards. "
        "When first-order and second-order beliefs imply different risks, explicitly weigh both. "
        + build_werewolf_strategy_guidance(role, day_night, is_choice_task(task_content), "selector")
        + "Return exactly one valid JSON object and nothing else. Do not use markdown, code fences, commentary, or trailing text. "
        + "Start with '{' and end with '}'. Keep every required key present. "
        + "Return JSON only in this shape: "
        + '{"selected_action":"...","selection_reason":"...","rejected_actions":[{"action":"...","reason":"..."}],"prediction_refs":["..."]}'
    )


def build_realization_prompt(turns: int, day_night: str, role: str, choice_task: bool, hidden_info_rule: str, werewolf_coordination_rule: str) -> str:
    if choice_task:
        return (
            f"Now its the {turns}-th {day_night}. "
            + hidden_info_rule + " "
            + werewolf_coordination_rule
            + build_werewolf_strategy_guidance(role, day_night, choice_task, "realization")
            + "You already have a selected action. Do not reconsider or change it. "
            + "Think silently. "
            + "Output exactly one final line in the format: Final Answer: <your actual response to the moderator>."
        )
    return (
        f"Now its the {turns}-th {day_night}. "
        + hidden_info_rule + " "
        + werewolf_coordination_rule
        + build_werewolf_strategy_guidance(role, day_night, choice_task, "realization")
        + "You are not planning anymore. You are now writing the actual message to say. "
        + "Treat selected_action and selection_reason from the user payload as the binding core reference. "
        + "Faithfully realize that reference as complete in-character speech. "
        + "Do not choose a new strategy. Do not output a short label, shorthand, outline, or meta-plan. "
        + "Do not omit, weaken, or replace any concrete role claim, check result, target name, vote intention, accusation, defense, or question contained in selected_action or selection_reason. "
        + "If selected_action or selection_reason says to claim a role, explicitly claim that role. "
        + "If it says you checked Player X, explicitly say you checked Player X. "
        + "If it says the result was werewolf or not werewolf, explicitly state that result. "
        + "If it says to vote or push Player X, explicitly name Player X as the vote or push target. "
        + "Think silently. Reply with your actual response to the moderator."
    )


def build_final_prompt(turns: int, day_night: str, choice_task: bool, skip_first_night: bool, exp_hint: str, hidden_info_rule: str, werewolf_coordination_rule: str) -> str:
    exp_text = f"Relevant historical experience: {exp_hint} " if exp_hint else ""
    if choice_task:
        if skip_first_night:
            return (
                f"Now its the {turns}-th {day_night}. "
                "Because this is the first night, do not analyze other players' hidden identities or motives. "
                "Base your decision on your own role, the game rules, teammate information if any, and any directly observed public facts, then proactively choose the strongest target or yes/no action for your camp. "
                + ("If you are a werewolf, use this time to set up a forceful daytime cover plan rather than a passive plain-villager default. " if turns == 1 else "")
                + exp_text
                + "Think silently. Then output exactly one final line in the format: Final Answer: <your actual response to the moderator>."
            )
        return (
            f"Now its the {turns}-th {day_night}. "
            "Use the existing hidden identity analysis and motive inference summary as fixed inputs. "
            "Strictly separate known facts from uncertain inferences. "
            + hidden_info_rule + " "
            + werewolf_coordination_rule
            + "Directly choose the best target or yes/no action for your camp based on those conclusions. "
            + exp_text
            + "Think silently. Then output exactly one final line in the format: Final Answer: <your actual response to the moderator>."
        )
    if skip_first_night:
        return (
            f"Now its the {turns}-th {day_night}. "
            "Because this is the first night, do not analyze other players' hidden identities or motives. "
            "Base your decision on your own role, the game rules, teammate information if any, and any directly observed public facts, then proactively design the strongest speaking strategy for your camp and say it concisely. "
            + ("If you are a werewolf, default to a strategic plan with initiative, such as preparing pressure, a role contest, or a fake claim path, rather than generic villager camouflage. In most games, your night plan should assume at least one wolf may need to take or contest the Seer line on the following day. " if turns == 1 else "")
            + exp_text
            + "Think silently. Then output exactly one final line in the format: Final Answer: <your actual response to the moderator>."
        )
    return (
        f"Now its the {turns}-th {day_night}. "
        "Use the existing hidden identity analysis and motive inference summary as fixed inputs. "
        "Strictly separate known facts from uncertain inferences. "
        + hidden_info_rule + " "
        + werewolf_coordination_rule
        + "Directly design your speaking strategy based on those conclusions and say it concisely. "
        + exp_text
        + "Think silently. Then output exactly one final line in the format: Final Answer: <your actual response to the moderator>."
    )
