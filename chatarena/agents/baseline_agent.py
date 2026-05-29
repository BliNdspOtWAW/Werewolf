import logging
import os
import re
import json
import random
from copy import deepcopy
from typing import Dict, List, Optional, Union

from tenacity import RetryError

from .base import (
    ActionModule,
    Agent,
    AgentContext,
    AgentLogger,
    BeliefModule,
    ModularAgent,
    ObservationModule,
    ProbeModule,
    QueryModule,
    RewardModule,
    SIGNAL_END_OF_CONVERSATION,
    WorldModelModule,
)
from ..backends import IntelligenceBackend, load_backend
from ..config import AgentConfig, BackendConfig
from ..message import Message, MessagePool, QuestionPool, SYSTEM_NAME
from ..policy.events import EventSummaryExtractor
from ..policy.graph import (
    EventSummarySource,
    GraphEventMapper,
    GraphSummaryAdapter,
    SignedBeliefGraphRuntime,
)
from ..policy import BeliefState, DecisionPolicy, PolicyMemoryStore, ProbePolicy, RoleInferencePolicy, WorldModel
from ..policy.belief import ROLE_KEYS
from ..prompts import build_hidden_info_rule, build_werewolf_coordination_rule, is_choice_task
from ..utils import (
    build_public_conversation_lines,
    build_wolf_private_coordination_payload,
    extract_message_text,
    normalize_text_for_log,
)


AGENT_PRESET_CAPABILITIES = {
    "baseline": {
        "use_graph": False,
        "use_probe": False,
        "use_memory": False,
        "use_memory_reward": False,
        "world_model_mode": "simple",
    },
    "graph": {
        "use_graph": True,
        "use_probe": False,
        "use_memory": False,
        "use_memory_reward": False,
        "world_model_mode": "simple",
    },
    "probe": {
        "use_graph": True,
        "use_probe": True,
        "use_memory": False,
        "use_memory_reward": False,
        "world_model_mode": "simple",
    },
    "wm": {
        "use_graph": False,
        "use_probe": False,
        "use_memory": False,
        "use_memory_reward": False,
        "world_model_mode": "full",
    },
    "memory": {
        "use_graph": True,
        "use_probe": True,
        "use_memory": True,
        "use_memory_reward": True,
        "world_model_mode": "simple",
    },
    "full": {
        "use_graph": True,
        "use_probe": True,
        "use_memory": True,
        "use_memory_reward": True,
        "world_model_mode": "full",
    },
    "normal": {
        "use_graph": False,
        "use_probe": False,
        "use_memory": False,
        "use_memory_reward": False,
        "world_model_mode": "simple",
    },
    "focal": {
        "use_graph": True,
        "use_probe": True,
        "use_memory": False,
        "use_memory_reward": False,
        "world_model_mode": "full",
        "use_rollout_world_model": True,
    },
}


def resolve_agent_capabilities(mode: str) -> Dict[str, object]:
    normalized = str(mode or "baseline").strip().lower()
    if normalized not in AGENT_PRESET_CAPABILITIES:
        supported = ", ".join(sorted(AGENT_PRESET_CAPABILITIES))
        raise ValueError(f"Unsupported agent_mode '{mode}'. Supported presets: {supported}")
    return deepcopy(AGENT_PRESET_CAPABILITIES[normalized])


class NullQueryModule(QueryModule):
    """
    Placeholder for the legacy query/RAG-style enhancement stage.
    The baseline pipeline keeps this slot, but does not use extra QA augmentation by default.
    """

    def run(self, context: AgentContext):
        return None


class DefaultObservationModule(ObservationModule):
    def build_context(
        self,
        arg,
        agent_name: str,
        role_desc: str,
        global_prompt: str,
        backend: IntelligenceBackend,
        query_module: QueryModule,
        observation: List[Message],
        msgs: MessagePool,
        ques: Optional[QuestionPool],
        state: tuple,
    ) -> AgentContext:
        turns = state[0] if len(state) > 0 else 0
        day_night = state[1] if len(state) > 1 else "daytime"
        role = state[2] if len(state) > 2 else ""
        alives = list(state[3]) if len(state) > 3 else []
        return AgentContext(
            arg=arg,
            agent_name=agent_name,
            role_desc=role_desc,
            global_prompt=global_prompt or "",
            backend=backend,
            query_module=query_module,
            observation=observation,
            msgs=msgs,
            ques=ques,
            turns=turns,
            day_night=day_night,
            role=role,
            alives=alives,
            log_handle=AgentLogger.open_log_handle(arg, agent_name),
        )


class RoleBeliefModule(BeliefModule):
    def __init__(self, arg, agent_name: str, role_desc: str):
        self.belief_state = BeliefState(arg, agent_name, role_desc, players=[])
        self.policy = RoleInferencePolicy(self.belief_state)

    @staticmethod
    def _format_first_order_subject(belief_state: BeliefState, player: str) -> str:
        payload = (belief_state.first_order_beliefs or {}).get(player)
        if not payload:
            return "None"
        role_payload = payload.get("role_belief") or belief_state._default_role_belief()
        behavior_payload = payload.get("behavior_belief") or belief_state._default_behavior_belief()
        role_levels = role_payload.get("role_levels", {})
        role_text = ", ".join([f"{k}={role_levels.get(k, 'uncertain')}" for k in ROLE_KEYS])
        return (
            f"{player}: "
            f"role[top_role={role_payload.get('top_role', 'uncertain')}; confidence={role_payload.get('confidence', 0.0)}; "
            f"levels={role_text}; uncertainty={role_payload.get('uncertainty_note', 'uncertain')}] "
            f"behavior[goal={behavior_payload.get('current_goal', 'uncertain')}; "
            f"pattern={behavior_payload.get('behavior_pattern', 'uncertain')}; "
            f"next={behavior_payload.get('predicted_next_action', 'uncertain')}; "
            f"confidence={behavior_payload.get('confidence', 0.0)}]"
        )

    @staticmethod
    def _format_second_order_subject(belief_state: BeliefState, player: str) -> str:
        payload = (belief_state.second_order_beliefs or {}).get(player)
        self_view = (getattr(belief_state, "second_order_self_views", {}) or {}).get(player)
        if not payload and not self_view:
            return "None"
        lines = [f"{player} believes:"]
        if self_view:
            role_payload = self_view.get("role_belief") or belief_state._default_role_belief()
            behavior_payload = self_view.get("behavior_belief") or belief_state._default_behavior_belief()
            role_levels = role_payload.get("role_levels", {})
            role_text = ", ".join([f"{k}={role_levels.get(k, 'uncertain')}" for k in ROLE_KEYS])
            lines.append(
                f"  self_view: role[top_role={role_payload.get('top_role', 'uncertain')}; "
                f"confidence={role_payload.get('confidence', 0.0)}; levels={role_text}; "
                f"uncertainty={role_payload.get('uncertainty_note', 'uncertain')}] "
                f"behavior[goal={behavior_payload.get('current_goal', 'uncertain')}; "
                f"pattern={behavior_payload.get('behavior_pattern', 'uncertain')}; "
                f"next={behavior_payload.get('predicted_next_action', 'uncertain')}; "
                f"confidence={behavior_payload.get('confidence', 0.0)}]"
            )
        for target, target_payload in payload.items():
            role_payload = target_payload.get("role_belief") or belief_state._default_role_belief()
            behavior_payload = target_payload.get("behavior_belief") or belief_state._default_behavior_belief()
            role_levels = role_payload.get("role_levels", {})
            role_text = ", ".join([f"{k}={role_levels.get(k, 'uncertain')}" for k in ROLE_KEYS])
            lines.append(
                f"  -> {target}: role[top_role={role_payload.get('top_role', 'uncertain')}; "
                f"confidence={role_payload.get('confidence', 0.0)}; levels={role_text}; "
                f"uncertainty={role_payload.get('uncertainty_note', 'uncertain')}] "
                f"behavior[goal={behavior_payload.get('current_goal', 'uncertain')}; "
                f"pattern={behavior_payload.get('behavior_pattern', 'uncertain')}; "
                f"next={behavior_payload.get('predicted_next_action', 'uncertain')}; "
                f"confidence={behavior_payload.get('confidence', 0.0)}]"
            )
        return "\n".join(lines)

    def update(self, context: AgentContext):
        self.belief_state.role_desc = context.role_desc
        self.belief_state.reset(context.alives, context.observation)
        self.policy.update(
            backend=context.backend,
            global_prompt=context.global_prompt,
            turn=context.turns,
            day_night=context.day_night,
            role=context.role,
            alives=context.alives,
            log_writer=lambda label, content, blank=False: AgentLogger.write_log(
                context.log_handle, label, content, trailing_blank_line=blank
            ),
        )
        return self.belief_state

    def reset(self):
        self.belief_state.reset([], [])

    def update_after_public_utterance(self, context: AgentContext, speaker_name: str):
        speaker_name = str(speaker_name or "").strip()
        if not speaker_name or speaker_name == self.belief_state.agent_name:
            return self.belief_state

        self.belief_state.role_desc = context.role_desc
        self.belief_state.history_messages = list(context.observation or [])
        self.belief_state.players = [p for p in (context.alives or []) if p != context.agent_name and p != "pass"]
        self.belief_state.refresh_private_facts(context.turns, context.day_night, context.role, context.alives)

        patch = self.policy._build_public_utterance_patch(
            speaker_name=speaker_name,
            turn=context.turns,
            day_night=context.day_night,
            alives=context.alives,
        )
        self.policy._apply_public_utterance_patch(
            patch=patch,
            turn=context.turns,
            day_night=context.day_night,
            alives=context.alives,
        )
        self.policy.update_first_order_for_speaker(
            backend=context.backend,
            global_prompt=context.global_prompt,
            turn=context.turns,
            day_night=context.day_night,
            speaker_name=speaker_name,
            patch=patch,
        )
        if not self.belief_state.should_skip_first_night_analysis(context.turns, context.day_night):
            self.policy.update_second_order_for_speaker(
                backend=context.backend,
                global_prompt=context.global_prompt,
                turn=context.turns,
                day_night=context.day_night,
                speaker_name=speaker_name,
                patch=patch,
            )

        self.belief_state.add_trace(
            "event_driven_belief_update",
            speaker_name,
            f"Incrementally updated public facts, relation summary, first-order belief, and incremental second-order belief for {speaker_name} after a public utterance.",
            ["public_facts", "relation_summary", "first_order_beliefs", "second_order_beliefs", "second_order_self_views"],
        )
        log_block = "".join(
            [
                AgentLogger.format_log_entry(
                    "Event-Driven Belief Update",
                    f"Observed new public utterance from {speaker_name}; updated public facts/relation summary, the speaker's first-order belief, and the speaker's incremental second-order belief view.",
                    trailing_blank_line=True,
                ),
                AgentLogger.format_log_entry(
                    "Speaker First-Order Belief",
                    self._format_first_order_subject(self.belief_state, speaker_name),
                    trailing_blank_line=True,
                ),
                AgentLogger.format_log_entry(
                    "Speaker Second-Order Belief",
                    self._format_second_order_subject(self.belief_state, speaker_name),
                    trailing_blank_line=True,
                ),
                AgentLogger.format_log_entry(
                    "Belief Trace",
                    self.belief_state.format_trace_log(),
                    trailing_blank_line=True,
                ),
            ]
        )
        AgentLogger.write_agent_block(context.arg, context.agent_name, log_block)
        return self.belief_state

    def refresh_after_public_broadcast(self, context: AgentContext, event_label: str):
        event_label = str(event_label or "").strip() or "public_broadcast"
        self.belief_state.role_desc = context.role_desc
        self.belief_state.reset(context.alives, context.observation)
        self.policy.update(
            backend=context.backend,
            global_prompt=context.global_prompt,
            turn=context.turns,
            day_night=context.day_night,
            role=context.role,
            alives=context.alives,
            log_writer=None,
        )
        self.policy.infer_behavior(
            backend=context.backend,
            global_prompt=context.global_prompt,
            turn=context.turns,
            day_night=context.day_night,
            role=context.role,
            log_writer=None,
        )
        self.belief_state.add_trace(
            "event_driven_belief_refresh",
            event_label,
            f"Refreshed belief state after public broadcast: {event_label}.",
            ["public_facts", "first_order_beliefs", "second_order_beliefs", "second_order_self_views"],
        )
        log_block = "".join(
            [
                AgentLogger.format_log_entry(
                    "Event-Driven Belief Refresh",
                    f"Observed public broadcast `{event_label}`; refreshed public facts and full first-/second-order beliefs.",
                    trailing_blank_line=True,
                ),
                AgentLogger.format_log_entry(
                    "Belief Snapshot",
                    self.belief_state.format_first_order_belief_log(),
                    trailing_blank_line=True,
                ),
                AgentLogger.format_log_entry(
                    "Second-Order Beliefs",
                    self.belief_state.format_second_order_belief_log(),
                    trailing_blank_line=True,
                ),
                AgentLogger.format_log_entry(
                    "Belief Trace",
                    self.belief_state.format_trace_log(),
                    trailing_blank_line=True,
                ),
            ]
        )
        AgentLogger.write_agent_block(context.arg, context.agent_name, log_block)
        return self.belief_state


class BehaviorBeliefModule(WorldModelModule):
    def update(self, context: AgentContext, belief_state: BeliefState):
        if belief_state is None:
            return None
        RoleInferencePolicy(belief_state).infer_behavior(
            backend=context.backend,
            global_prompt=context.global_prompt,
            turn=context.turns,
            day_night=context.day_night,
            role=context.role,
            log_writer=lambda label, content, blank=False: AgentLogger.write_log(
                context.log_handle, label, content, trailing_blank_line=blank
            ),
        )
        return belief_state


class NullProbeModule(ProbeModule):
    def run(self, context: AgentContext, belief_state=None, world_state=None):
        return None


class PlaceholderProbeModule(ProbeModule):
    """
    Agent-level probe placeholder.

    The experimental preset can enable this module before the concrete probe
    policy is ready. It keeps probe as a first-class agent capability without
    changing baseline behavior.
    """

    def __init__(self, capabilities: Optional[Dict[str, object]] = None):
        self.policy = None
        self.capabilities = dict(capabilities or {})

    def _ensure_memory_store(self, arg):
        if arg is None:
            return None
        should_create = bool(self.capabilities.get("use_memory", False) or getattr(arg, "save_memory", False))
        if not should_create:
            return None
        store = getattr(arg, "probe_memory_store", None)
        if store is None:
            store = PolicyMemoryStore(arg)
            setattr(arg, "probe_memory_store", store)
        return store

    def run(self, context: AgentContext, belief_state=None, world_state=None):
        state_for_probe = world_state or belief_state
        if str(getattr(context, "day_night", "")).strip().lower() != "daytime":
            if hasattr(state_for_probe, "set_probe_intent"):
                state_for_probe.set_probe_intent(None)
            return None
        memory_store = self._ensure_memory_store(context.arg)
        self.policy = ProbePolicy(state_for_probe, memory_store=memory_store)
        graph_enabled = bool(self.capabilities.get("use_graph", False))
        memory_enabled = bool(self.capabilities.get("use_memory", False))
        context_snapshot = state_for_probe.to_memory_snapshot(include_graph=graph_enabled)
        probe_payload = self.policy.run(
            backend=context.backend,
            arg=context.arg,
            global_prompt=context.global_prompt,
            role=context.role,
            turn=context.turns,
            day_night=context.day_night,
            alives=context.alives,
            msgs=context.msgs,
            context_snapshot=context_snapshot,
            graph_enabled=graph_enabled,
            memory_enabled=memory_enabled,
            topk=3,
        )
        if context.log_handle:
            AgentLogger.write_log(
                context.log_handle,
                "Probe",
                json.dumps(probe_payload, ensure_ascii=False, indent=2),
                trailing_blank_line=True,
            )
        return probe_payload


class FocalProbeModule(ProbeModule):
    """
    Focal-agent probe stage.

    It consumes current gap information and outputs a structured probe plan.
    The plan can either directly yield a final action, or feed a rollout world model.
    """

    def __init__(self, capabilities: Optional[Dict[str, object]] = None):
        self.policy = None
        self.capabilities = dict(capabilities or {})

    def run(self, context: AgentContext, belief_state=None, world_state=None):
        state_for_probe = belief_state or world_state
        if state_for_probe is None:
            return None
        if str(getattr(context, "day_night", "")).strip().lower() != "daytime":
            if hasattr(state_for_probe, "set_probe_plan"):
                state_for_probe.set_probe_plan(None)
            if hasattr(state_for_probe, "set_probe_intent"):
                state_for_probe.set_probe_intent(None)
            return None
        self.policy = ProbePolicy(state_for_probe, memory_store=None)
        graph_enabled = bool(self.capabilities.get("use_graph", False))
        context_snapshot = state_for_probe.to_memory_snapshot(include_graph=graph_enabled)
        task_content = ""
        if context.observation:
            last_msg = context.observation[-1]
            task_content = last_msg.content[0] if isinstance(last_msg.content, (list, tuple)) else str(last_msg.content)
        probe_payload = self.policy.run_focal(
            backend=context.backend,
            arg=context.arg,
            global_prompt=context.global_prompt,
            role=context.role,
            turn=context.turns,
            day_night=context.day_night,
            alives=context.alives,
            task_content=task_content,
            context_snapshot=context_snapshot,
            graph_enabled=graph_enabled,
            topk=3,
            observation=context.observation,
            agent_name=context.agent_name,
        )
        if context.log_handle:
            AgentLogger.write_log(
                context.log_handle,
                "Probe Plan",
                json.dumps(probe_payload, ensure_ascii=False, indent=2),
                trailing_blank_line=True,
            )
        return probe_payload


class NullRewardModule(RewardModule):
    def score(self, context: AgentContext, belief_state=None, world_state=None, probe_state=None):
        return None


class MemoryRewardPlaceholderModule(RewardModule):
    """
    Placeholder for future memory-based reward shaping experiments.
    """

    def score(self, context: AgentContext, belief_state=None, world_state=None, probe_state=None):
        reward_payload = {
            "enabled": True,
            "status": "placeholder",
            "memory_reward": 0.0,
            "note": "Memory reward preset is enabled, but reward shaping is not implemented yet.",
        }
        if context.log_handle:
            AgentLogger.write_log(
                context.log_handle,
                "Reward",
                normalize_text_for_log(str(reward_payload)),
                trailing_blank_line=True,
            )
        return reward_payload


class PolicyActionModule(ActionModule):
    def __init__(self, capabilities: Optional[Dict[str, object]] = None):
        self.capabilities = dict(capabilities or {})

    def act(
        self,
        context: AgentContext,
        query_state=None,
        belief_state: Optional[BeliefState] = None,
        world_state: Optional[BeliefState] = None,
        probe_state=None,
        reward_state=None,
    ) -> str:
        state_for_decision = world_state or belief_state
        if state_for_decision is None:
            state_for_decision = BeliefState(
                context.arg,
                context.agent_name,
                context.role_desc,
                players=context.alives,
            )
            state_for_decision.reset(context.alives, context.observation)
            state_for_decision.refresh_private_facts(context.turns, context.day_night, context.role, context.alives)
            event_summary = EventSummaryExtractor().build(
                observer=context.agent_name,
                players=context.alives,
                observation=context.observation,
                turn=context.turns,
                phase=context.day_night,
                alive_players=context.alives,
            )
            state_for_decision.set_public_event_summary(
                event_summary,
                turn=context.turns,
                day_night=context.day_night,
                alives=context.alives,
            )

        policy = DecisionPolicy(
            state_for_decision,
            world_model_mode=str(self.capabilities.get("world_model_mode", "simple")),
            capabilities=self.capabilities,
        )
        return policy.decide(
            backend=context.backend,
            observation=context.observation,
            msgs=context.msgs,
            ques=context.ques,
            state=context.state,
            arg=context.arg,
            global_prompt=context.global_prompt,
            role_desc=context.role_desc,
            log_handle=context.log_handle,
        )


class FocalActionModule(ActionModule):
    """
    Focal action path:
    probe plan -> optional world-model rollout -> LLM selector (fallback random) -> direct final action.
    """

    def __init__(self, capabilities: Optional[Dict[str, object]] = None):
        self.capabilities = dict(capabilities or {})
        self.direct_fallback = DirectFinalActionModule()

    @staticmethod
    def _build_legal_actions(task_content: str, alives: list) -> list:
        match = re.search(r"\[([^\]]+)\]", task_content or "")
        if match:
            return [opt.strip() for opt in match.group(1).split(",") if opt.strip()]
        return [player for player in (alives or []) if player != "pass"]

    @staticmethod
    def _is_choice_task(task_content: str) -> bool:
        return bool(re.search(r"\[([^\]]+)\]", task_content or ""))

    @staticmethod
    def _normalize_action_text(text: str) -> str:
        return normalize_text_for_log(str(text or "").strip())

    @staticmethod
    def _render_rollout_snapshot(rollouts: List[dict], selected_action: dict) -> str:
        if not rollouts:
            return "None"
        selected_id = str((selected_action or {}).get("action_id", "") or "")
        lines = []
        for idx, item in enumerate(rollouts[:3], start=1):
            action_id = str(item.get("action_id", "") or f"a{idx}")
            marker = " [selected]" if selected_id and action_id == selected_id else ""
            lines.append(f"{idx}. {action_id}{marker}")
            lines.append(f"   action_text: {item.get('action_text', '') or 'None'}")
            lines.append(f"   context_note: {item.get('context_note', '') or 'None'}")
            first_order = item.get("predicted_first_order_beliefs", {}) or {}
            second_order = item.get("predicted_second_order_beliefs", {}) or {}
            second_order_self = item.get("predicted_second_order_self_views", {}) or {}
            lines.append("   predicted_first_order_beliefs:")
            if first_order:
                first_json = json.dumps(first_order, ensure_ascii=False, indent=2)
                lines.extend([f"   {line}" for line in first_json.splitlines()])
            else:
                lines.append("   None")
            lines.append("   predicted_second_order_beliefs:")
            if second_order:
                second_json = json.dumps(second_order, ensure_ascii=False, indent=2)
                lines.extend([f"   {line}" for line in second_json.splitlines()])
            else:
                lines.append("   None")
            lines.append("   predicted_second_order_self_views:")
            if second_order_self:
                self_json = json.dumps(second_order_self, ensure_ascii=False, indent=2)
                lines.extend([f"   {line}" for line in self_json.splitlines()])
            else:
                lines.append("   None")
        return "\n".join(lines)

    def _select_random_action(self, candidate_actions: List[dict]) -> dict:
        items = [dict(item) for item in (candidate_actions or []) if isinstance(item, dict) and item.get("action_text")]
        if not items:
            return {}
        return random.choice(items)

    def _select_action_with_llm(
        self,
        context: AgentContext,
        probe_plan: dict,
        rollouts: List[dict],
    ) -> dict:
        rollouts = [dict(item) for item in (rollouts or []) if isinstance(item, dict) and item.get("action_id")]
        if not rollouts:
            return {}

        schema_hint = '{"selected_action_id":"...","selection_reason":"..."}'
        hidden_info_rule = build_hidden_info_rule(context.role)
        werewolf_coordination_rule = build_werewolf_coordination_rule(context.role, context.day_night)
        system_prompt = {
            "role": "system",
            "content": (
                (context.global_prompt.strip() + "\n\n" if context.global_prompt else "")
                + context.role_desc
                + "\n\nYou are selecting one final action for a focal agent. "
                + "Choose exactly one action from the provided rollout results. "
                + "Do not invent a new action. Do not rewrite the action text. "
                + "Priority: first choose the action that best matches the probe target and probe goal; "
                + "second, among those, prefer an action whose rollout is acceptable, meaning it does not obviously self-expose, does not obviously help the wrong side, and keeps the interaction moving toward the probe goal; "
                + "third, keep the choice consistent with the current role and public situation. "
                + hidden_info_rule + " " + werewolf_coordination_rule
                + " Return exactly one JSON object and nothing else."
            ).strip(),
        }
        payload = {
            "task": {
                "turn": context.turns,
                "day_night": context.day_night,
                "role": context.role,
                "moderator_request": context.observation[-1].content[0]
                if context.observation and isinstance(context.observation[-1].content, (list, tuple))
                else (context.observation[-1].content if context.observation else ""),
            },
            "probe_plan": probe_plan or {},
            "rollout_results": rollouts,
        }
        user_prompt = {
            "role": "user",
            "content": (
                "Select the one action that best fits the probe strategy and has an acceptable rollout result. "
                "Return JSON only in this shape: "
                + schema_hint
                + "\n\nInput:\n"
                + json.dumps(payload, ensure_ascii=False)
            ),
        }
        try:
            response = context.backend._get_response(
                [system_prompt, user_prompt],
                getattr(context.arg, "use_api_server", 0) if context.arg else 0,
                max_tokens=280,
                T=0.1,
            )
            parsed = DecisionPolicy._extract_json_block(DecisionPolicy._clean_response(response))
        except Exception:
            return {}
        if not isinstance(parsed, dict):
            return {}
        selected_action_id = str(parsed.get("selected_action_id", "") or "").strip()
        selection_reason = normalize_text_for_log(str(parsed.get("selection_reason", "") or "").strip())
        if not selected_action_id:
            return {}
        for item in rollouts:
            if str(item.get("action_id", "") or "") == selected_action_id:
                selected = dict(item)
                if selection_reason:
                    selected["selection_reason"] = selection_reason
                return selected
        return {}

    def act(
        self,
        context: AgentContext,
        query_state=None,
        belief_state: Optional[BeliefState] = None,
        world_state: Optional[BeliefState] = None,
        probe_state=None,
        reward_state=None,
    ) -> str:
        state_for_action = belief_state or world_state
        if state_for_action is None:
            return ""
        if hasattr(state_for_action, "set_probe_intent"):
            state_for_action.set_probe_intent(None)

        conversations = state_for_action.build_conversations(context.observation)
        if not conversations:
            return ""
        task_content = str(conversations[-1].get("content", ""))
        task_content = re.sub(rf"^{re.escape(context.observation[-1].agent_name)}:\s*", "", task_content).replace("<EOS>", "").strip()
        choice_task = self._is_choice_task(task_content)
        legal_actions = self._build_legal_actions(task_content, context.alives) if choice_task else []
        probe_plan = {}
        if isinstance(probe_state, dict):
            probe_plan = dict(probe_state.get("probe_plan", {}) or {})
        if not probe_plan:
            probe_plan = dict(getattr(state_for_action, "current_probe_plan", {}) or {})
        if not probe_plan:
            return self.direct_fallback.act(
                context,
                query_state=query_state,
                belief_state=belief_state,
                world_state=world_state,
                probe_state=probe_state,
                reward_state=reward_state,
            )
        candidate_actions = list(probe_plan.get("candidate_actions", []) or [])

        use_world_model = bool(self.capabilities.get("use_rollout_world_model", False))
        rollouts = []
        selected_action = {}
        if use_world_model and candidate_actions:
            wm = WorldModel(state_for_action)
            rollouts = wm.rollout_candidates(
                backend=context.backend,
                arg=context.arg,
                global_prompt=context.global_prompt,
                role=context.role,
                turns=context.turns,
                day_night=context.day_night,
                task_content=task_content,
                candidate_actions=candidate_actions[:3],
                probe_plan=probe_plan,
            )
            selected_action = self._select_action_with_llm(
                context=context,
                probe_plan=probe_plan,
                rollouts=rollouts,
            )
            if not selected_action:
                selected_action = self._select_random_action(candidate_actions[: len(rollouts) or 3])
        else:
            if candidate_actions:
                selected_action = dict(candidate_actions[0])

        state_for_action.set_world_model_rollouts(rollouts)
        state_for_action.set_final_action(selected_action)

        response = self._normalize_action_text(selected_action.get("action_text", ""))
        if choice_task and legal_actions:
            matched = DecisionPolicy._match_legal_action_from_text(response, legal_actions, backend=context.backend)
            response = matched or (legal_actions[0] if legal_actions else response)

        if context.log_handle:
            summary = state_for_action.prompt_summary()
            if summary:
                AgentLogger.write_log(context.log_handle, "Belief Summary", summary, trailing_blank_line=True)
            AgentLogger.write_log(
                context.log_handle,
                "Probe Plan",
                state_for_action.format_probe_plan_log(),
                trailing_blank_line=True,
            )
            AgentLogger.write_log(
                context.log_handle,
                "World Model Rollouts",
                self._render_rollout_snapshot(rollouts, selected_action),
                trailing_blank_line=True,
            )
            AgentLogger.write_log(
                context.log_handle,
                "Final Action",
                state_for_action.format_final_action_log(),
                trailing_blank_line=True,
            )
            AgentLogger.write_log(context.log_handle, "Final", response, trailing_blank_line=True)
            context.log_handle.close()
        return response


class DirectFinalActionModule(ActionModule):
    """
    Clean normal-agent action path:
    belief -> direct final action.
    No sketch, selection, or realization intermediary is used here.
    """

    @classmethod
    def _extract_moderator_request(cls, context: AgentContext) -> str:
        if not context.observation:
            return ""
        for message in reversed(context.observation):
            if str(message.agent_name or "").strip() == SYSTEM_NAME:
                return extract_message_text(message)
        return extract_message_text(context.observation[-1])

    @classmethod
    def _build_public_conversation(cls, context: AgentContext) -> List[str]:
        return build_public_conversation_lines(context.observation)

    @classmethod
    def _build_wolf_private_coordination(cls, context: AgentContext) -> Optional[dict]:
        return build_wolf_private_coordination_payload(
            observation=context.observation,
            agent_name=context.agent_name,
            role=context.role,
            system_name=SYSTEM_NAME,
        )

    @staticmethod
    def _build_legal_actions(task_content: str, alives: list) -> list:
        match = re.search(r"\[([^\]]+)\]", task_content or "")
        if match:
            return [opt.strip() for opt in match.group(1).split(",") if opt.strip()]
        return [player for player in (alives or []) if player != "pass"]

    @staticmethod
    def _extract_final_line(text: str) -> str:
        raw = str(text or "").strip().strip("`")
        if not raw:
            return ""
        patterns = [
            r"Final Answer\s*:\s*(.+)",
            r"Final answer\s*:\s*(.+)",
            r"Answer\s*:\s*(.+)",
            r"Final\s*:\s*(.+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, raw, re.DOTALL)
            if match:
                answer = " ".join(line.strip() for line in match.group(1).splitlines() if line.strip())
                return answer.strip().strip("'\"")
        lines = [line.strip().strip("'\"") for line in raw.splitlines() if line.strip()]
        return lines[-1] if lines else ""

    @staticmethod
    def _normalize_action_token(text: str) -> str:
        normalized = str(text or "").strip().strip("'\"")
        normalized = re.sub(r"(?i)\bplayer[\s_-]*(\d+)\b", r"Player \1", normalized)
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized

    @classmethod
    def _match_legal_action(cls, text: str, legal_actions: list) -> str:
        normalized_text = cls._normalize_action_token(text)
        normalized_actions = [cls._normalize_action_token(action) for action in (legal_actions or []) if action]
        if not normalized_text or not normalized_actions:
            return ""
        for action in normalized_actions:
            if normalized_text.lower() == action.lower():
                return action
        player_mentions = re.findall(r"\bPlayer\s+\d+\b", normalized_text, re.IGNORECASE)
        for mention in player_mentions:
            for action in normalized_actions:
                if mention.lower() == action.lower():
                    return action
        keyword_map = {"yes": "Yes", "no": "No", "pass": "pass"}
        lowered = normalized_text.lower()
        for keyword, canonical in keyword_map.items():
            if re.search(rf"\b{keyword}\b", lowered):
                for action in normalized_actions:
                    if action.lower() == canonical.lower():
                        return action
        return ""

    @staticmethod
    def _sanitize_speech(text: str) -> str:
        cleaned = str(text or "").replace("<EOS>", "").strip()
        cleaned = re.sub(r"^\s*(?:[-*]\s*)+", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned)
        return normalize_text_for_log(cleaned)

    def build_request(self, context: AgentContext, choice_task: bool, payload: dict):
        hidden_info_rule = build_hidden_info_rule(context.role)
        werewolf_coordination_rule = build_werewolf_coordination_rule(context.role, context.day_night)
        system_prompt = {
            "role": "system",
            "content": (
                (context.global_prompt.strip() + "\n\n" if context.global_prompt else "")
                + context.role_desc
                + "\n\n"
                + f"You are {context.agent_name}, acting directly from the current belief state. "
                + "Use the provided strict first-order and strict second-order beliefs as your reasoning context. "
                + "Produce the final public action directly. "
                + "Do not output plans, analysis, alternatives, action labels, or realizations. "
                + "The reply itself must be the final public expression. "
                + "When choice_task is true, the reply must be exactly one legal choice from legal_actions. "
                + "When choice_task is false, the reply must be a natural public utterance that could be spoken directly at the table. "
                + "If wolf_private_coordination is provided, treat it as the private wolf-team plan from the night and use it as high-priority strategic context distinct from the public conversation. "
                + hidden_info_rule + " " + werewolf_coordination_rule
            ).strip(),
        }
        if choice_task:
            user_content = (
                f"Now it is turn {context.turns} during the {context.day_night}. "
                "Produce the single best legal response directly from the belief state. "
                "Return exactly one final line in the format: Final Answer: <one legal action from legal_actions>.\n\n"
                f"Input:\n{json.dumps(payload, ensure_ascii=False)}"
            )
        else:
            user_content = (
                f"Now it is turn {context.turns} during the {context.day_night}. "
                "Produce the actual in-game utterance directly from the belief state and moderator request. "
                "Do not output analysis, plans, bullets, or multiple options. "
                "Return exactly one final line in the format: Final Answer: <your actual public utterance>.\n\n"
                f"Input:\n{json.dumps(payload, ensure_ascii=False)}"
            )
        return [system_prompt, {"role": "user", "content": user_content}]

    def act(
        self,
        context: AgentContext,
        query_state=None,
        belief_state: Optional[BeliefState] = None,
        world_state: Optional[BeliefState] = None,
        probe_state=None,
        reward_state=None,
    ) -> str:
        state_for_action = belief_state or world_state
        if state_for_action is None:
            state_for_action = BeliefState(
                context.arg,
                context.agent_name,
                context.role_desc,
                players=context.alives,
            )
            state_for_action.reset(context.alives, context.observation)
        if hasattr(state_for_action, "set_probe_intent"):
            state_for_action.set_probe_intent(None)

        moderator_request = self._extract_moderator_request(context)
        if not moderator_request:
            return ""
        choice_task = is_choice_task(moderator_request)
        summary = state_for_action.prompt_summary()
        payload = {
            "belief_state": state_for_action.to_decision_payload(),
            "belief_summary": summary,
            "moderator_request": moderator_request,
            "public_conversation": self._build_public_conversation(context),
            "turn": context.turns,
            "phase": context.day_night,
            "role": context.role,
            "choice_task": choice_task,
        }
        wolf_private_coordination = self._build_wolf_private_coordination(context)
        if wolf_private_coordination:
            payload["wolf_private_coordination"] = wolf_private_coordination
        legal_actions = []
        if choice_task:
            legal_actions = self._build_legal_actions(moderator_request, context.alives)
            payload["legal_actions"] = legal_actions

        response = context.backend._get_response(
            self.build_request(context, choice_task, payload),
            getattr(context.arg, "use_api_server", 0) if context.arg else 0,
            max_tokens=280,
            T=getattr(context.arg, "temperature", 0.2) if context.arg else 0.2,
        )
        if hasattr(context.backend, "extract_text"):
            response = context.backend.extract_text(response)
        response = self._extract_final_line(response)
        if choice_task:
            matched = self._match_legal_action(response, legal_actions)
            response = matched or (legal_actions[0] if legal_actions else self._normalize_action_token(response))
        else:
            response = self._sanitize_speech(response)

        if context.log_handle:
            if summary:
                AgentLogger.write_log(context.log_handle, "Belief Summary", summary, trailing_blank_line=True)
            AgentLogger.write_log(context.log_handle, "Final", response, trailing_blank_line=True)
            context.log_handle.close()
        return response


class SimplePromptActionModule(ActionModule):
    def act(
        self,
        context: AgentContext,
        query_state=None,
        belief_state=None,
        world_state=None,
        probe_state=None,
        reward_state=None,
    ) -> str:
        messages = []
        if context.global_prompt:
            messages.append({"role": "system", "content": context.global_prompt})
        messages.append({"role": "system", "content": context.role_desc})
        for msg in context.observation[:-1]:
            content = msg.content[0] if isinstance(msg.content, (list, tuple)) else msg.content
            role = "assistant" if msg.agent_name == context.agent_name else "user"
            messages.append({"role": role, "content": f"{msg.agent_name}: {content}"})

        if context.observation:
            last_msg = context.observation[-1]
            content = last_msg.content[0] if isinstance(last_msg.content, (list, tuple)) else last_msg.content
            messages.append(
                {
                    "role": "user",
                    "content": f"{last_msg.agent_name}: {content}\n\nReply with your actual in-game response only.",
                }
            )

        response = context.backend.complete(messages, arg=context.arg)
        if context.log_handle:
            AgentLogger.write_log(context.log_handle, "Final", response, trailing_blank_line=True)
            context.log_handle.close()
        return response


class BaselineAgent(ModularAgent):
    def __init__(
        self,
        args,
        agent_name: str,
        role_desc: str,
        backend: IntelligenceBackend,
        global_prompt: str = "",
        mode: str = "baseline",
        observation_module: ObservationModule = None,
        belief_module: BeliefModule = None,
        world_model_module: WorldModelModule = None,
        action_module: ActionModule = None,
        query_module: QueryModule = None,
        probe_module: ProbeModule = None,
        reward_module: RewardModule = None,
    ):
        self.args = args
        self.agent_name = agent_name
        self.role_desc = role_desc
        self.backend = backend
        self.global_prompt = global_prompt or ""
        self.mode = mode
        self.capabilities = resolve_agent_capabilities(mode)

        self.query_module = query_module or NullQueryModule()
        self.observation_module = observation_module or DefaultObservationModule()
        self.belief_module = belief_module or RoleBeliefModule(args, agent_name, role_desc)
        self.world_model_module = world_model_module
        self.action_module = action_module or PolicyActionModule(capabilities=self.capabilities)
        self.probe_module = probe_module or NullProbeModule()
        self.reward_module = reward_module or NullRewardModule()
        self.event_summary_extractor = EventSummaryExtractor()
        self.graph_event_mapper = GraphEventMapper()
        self.graph_runtime = SignedBeliefGraphRuntime()
        self.graph_summary_adapter = GraphSummaryAdapter()

    @staticmethod
    def _is_first_night_bootstrap(context: AgentContext) -> bool:
        return bool(context and context.turns == 1 and context.day_night == "night")

    def _update_graph_projection(self, context: AgentContext, belief_state: Optional[BeliefState]):
        if not self.capabilities.get("use_graph", False):
            return
        if belief_state is None:
            return
        event_summary = getattr(belief_state, "event_summary", None)
        if event_summary is None:
            event_summary = self.event_summary_extractor.build(
                observer=context.agent_name,
                players=list(context.alives or []),
                observation=context.observation,
                turn=context.turns,
                phase=context.day_night,
                alive_players=context.alives,
            )
            belief_state.set_public_event_summary(
                event_summary,
                turn=context.turns,
                day_night=context.day_night,
                alives=context.alives,
            )
        primary_source = EventSummarySource(event_summary)
        mapping_result = self.graph_event_mapper.map(primary_source)
        graph_state = self.graph_runtime.run(
            players=primary_source.get_players(),
            events=mapping_result.events,
            anchor_scores=self._build_graph_anchor_scores(context, belief_state),
        )
        graph_summary = self.graph_summary_adapter.build(
            graph_state,
            event_stats=mapping_result.event_stats,
            unsupported_event_types=mapping_result.unsupported_event_types,
        )
        belief_state.set_graph_projection(graph_summary=graph_summary, graph_state=graph_state)
        if context.log_handle:
            AgentLogger.write_log(
                context.log_handle,
                "Graph Summary",
                belief_state.format_graph_summary_log(),
                trailing_blank_line=True,
            )

    @staticmethod
    def _build_graph_anchor_scores(context: AgentContext, belief_state: BeliefState) -> Dict[str, float]:
        anchor_scores: Dict[str, float] = {}
        private_facts = belief_state.private_facts or {}
        self_role = str(private_facts.get("self_role") or context.role or "").strip().lower()
        if not self_role:
            return anchor_scores
        if self_role == "werewolf":
            anchor_scores[belief_state.agent_name] = -1.0
        else:
            anchor_scores[belief_state.agent_name] = 1.0

        for player in private_facts.get("known_werewolf_teammates", []) or []:
            player_name = str(player or "").strip()
            if player_name:
                anchor_scores[player_name] = -1.0

        confirmed_seer_results = private_facts.get("confirmed_seer_results", {}) or {}
        for player, result in confirmed_seer_results.items():
            player_name = str(player or "").strip()
            normalized_result = str(result or "").strip().lower()
            if not player_name:
                continue
            if normalized_result == "werewolf":
                anchor_scores[player_name] = -1.0
            elif normalized_result == "not_werewolf":
                anchor_scores[player_name] = 1.0
        return anchor_scores

    def act(
        self,
        observation: List[Message],
        msgs: MessagePool,
        ques: Optional[QuestionPool],
        state: tuple = (0, "daytime", "", []),
    ) -> str:
        context = self.observation_module.build_context(
            arg=self.args,
            agent_name=self.agent_name,
            role_desc=self.role_desc,
            global_prompt=self.global_prompt,
            backend=self.backend,
            query_module=self.query_module,
            observation=observation,
            msgs=msgs,
            ques=ques,
            state=state,
        )

        query_state = self.query_module.run(context) if self.query_module else None
        context.query_state = query_state
        belief_state = self.belief_module.update(context) if self.belief_module else None
        first_night_bootstrap = self._is_first_night_bootstrap(context)
        if first_night_bootstrap and context.log_handle:
            AgentLogger.write_log(
                context.log_handle,
                "Bootstrap Mode",
                "First night bootstrap active: belief stays on, graph/world/probe are skipped.",
                trailing_blank_line=True,
            )
        if not first_night_bootstrap:
            self._update_graph_projection(context, belief_state)
        world_state = belief_state
        if not first_night_bootstrap and self.world_model_module:
            world_state = self.world_model_module.update(context, belief_state)
        recorder = getattr(context.arg, "eval_recorder", None) if context.arg else None
        snapshot_state = world_state or belief_state
        if recorder is not None and snapshot_state is not None and hasattr(snapshot_state, "role_beliefs"):
            recorder.record_role_prediction_snapshot(
                turn=context.turns,
                phase=context.day_night,
                predictor=context.agent_name,
                predictor_role=context.role,
                role_beliefs=getattr(snapshot_state, "role_beliefs", {}),
                snapshot_stage="pre_action",
            )
        probe_state = None
        if not first_night_bootstrap:
            probe_state = self.probe_module.run(context, belief_state=belief_state, world_state=world_state)
        reward_state = self.reward_module.score(
            context,
            belief_state=belief_state,
            world_state=world_state,
            probe_state=probe_state,
        )
        return self.action_module.act(
            context,
            query_state=query_state,
            belief_state=belief_state,
            world_state=world_state,
            probe_state=probe_state,
            reward_state=reward_state,
        )

    def reset(self):
        if self.belief_module:
            self.belief_module.reset()
        if self.world_model_module:
            self.world_model_module.reset()

    def update_belief_after_public_utterance(
        self,
        observation: List[Message],
        msgs: MessagePool,
        ques: Optional[QuestionPool],
        state: tuple,
        speaker_name: str,
    ):
        if not self.belief_module or not hasattr(self.belief_module, "update_after_public_utterance"):
            return None
        turns = state[0] if len(state) > 0 else 0
        day_night = state[1] if len(state) > 1 else "daytime"
        role = state[2] if len(state) > 2 else ""
        alives = list(state[3]) if len(state) > 3 else []
        context = AgentContext(
            arg=self.args,
            agent_name=self.agent_name,
            role_desc=self.role_desc,
            global_prompt=self.global_prompt or "",
            backend=self.backend,
            query_module=self.query_module,
            observation=observation,
            msgs=msgs,
            ques=ques,
            turns=turns,
            day_night=day_night,
            role=role,
            alives=alives,
            log_handle=None,
        )
        return self.belief_module.update_after_public_utterance(context, speaker_name)

    def refresh_belief_after_public_broadcast(
        self,
        observation: List[Message],
        msgs: MessagePool,
        ques: Optional[QuestionPool],
        state: tuple,
        event_label: str,
    ):
        if not self.belief_module or not hasattr(self.belief_module, "refresh_after_public_broadcast"):
            return None
        turns = state[0] if len(state) > 0 else 0
        day_night = state[1] if len(state) > 1 else "daytime"
        role = state[2] if len(state) > 2 else ""
        alives = list(state[3]) if len(state) > 3 else []
        context = AgentContext(
            arg=self.args,
            agent_name=self.agent_name,
            role_desc=self.role_desc,
            global_prompt=self.global_prompt or "",
            backend=self.backend,
            query_module=self.query_module,
            observation=observation,
            msgs=msgs,
            ques=ques,
            turns=turns,
            day_night=day_night,
            role=role,
            alives=alives,
            log_handle=None,
        )
        return self.belief_module.refresh_after_public_broadcast(context, event_label)


class BaselinePlayer(Agent):
    def __init__(
        self,
        args,
        name: str,
        role_desc: str,
        backend: Union[BackendConfig, IntelligenceBackend],
        global_prompt: str = None,
        agent_mode: str = None,
        **kwargs,
    ):
        if isinstance(backend, BackendConfig):
            backend_config = backend
            backend = load_backend(backend_config, args)
        elif isinstance(backend, IntelligenceBackend):
            backend_config = backend.to_config()
        else:
            raise ValueError(f"backend must be a BackendConfig or an IntelligenceBackend, but got {type(backend)}")

        assert name != SYSTEM_NAME, f"Player name cannot be {SYSTEM_NAME}, which is reserved for the system."

        self.agent_mode = (agent_mode or getattr(args, "agent_mode", None) or "baseline").lower()
        super().__init__(
            name=name,
            role_desc=role_desc,
            backend=backend_config,
            global_prompt=global_prompt,
            agent_mode=self.agent_mode,
            **kwargs,
        )

        self.backend = backend
        self.query_module = NullQueryModule()
        self.capabilities = resolve_agent_capabilities(self.agent_mode)
        if args is not None:
            registry = getattr(args, "runtime_player_registry", None)
            if registry is None:
                registry = {}
                setattr(args, "runtime_player_registry", registry)
            registry[name] = self
        if args is not None:
            setattr(args, "agent_preset", self.agent_mode)
            setattr(args, "agent_preset_capabilities", deepcopy(self.capabilities))
            should_create_memory_store = bool(
                self.capabilities.get("use_memory", False) or getattr(args, "save_memory", False)
            )
            if should_create_memory_store and getattr(args, "probe_memory_store", None) is None:
                setattr(args, "probe_memory_store", PolicyMemoryStore(args))
        self.agent = self._build_agent(args, name, role_desc, backend, global_prompt or "")

    def _build_agent(self, args, name: str, role_desc: str, backend: IntelligenceBackend, global_prompt: str):
        capabilities = resolve_agent_capabilities(self.agent_mode)
        probe_module = PlaceholderProbeModule(capabilities=capabilities) if capabilities.get("use_probe", False) else NullProbeModule()
        reward_module = (
            MemoryRewardPlaceholderModule()
            if capabilities.get("use_memory_reward", False)
            else NullRewardModule()
        )
        world_model_module = BehaviorBeliefModule()
        action_module = PolicyActionModule(capabilities=capabilities)
        if self.agent_mode == "normal":
            probe_module = NullProbeModule()
            reward_module = NullRewardModule()
            world_model_module = None
            action_module = DirectFinalActionModule()
        elif self.agent_mode == "focal":
            probe_module = FocalProbeModule(capabilities=capabilities)
            reward_module = NullRewardModule()
            world_model_module = None
            action_module = FocalActionModule(capabilities=capabilities)
        return BaselineAgent(
            args=args,
            agent_name=name,
            role_desc=role_desc,
            backend=backend,
            global_prompt=global_prompt,
            mode=self.agent_mode,
            observation_module=DefaultObservationModule(),
            belief_module=RoleBeliefModule(args, name, role_desc),
            world_model_module=world_model_module,
            action_module=action_module,
            query_module=self.query_module,
            probe_module=probe_module,
            reward_module=reward_module,
        )

    def to_config(self) -> AgentConfig:
        return AgentConfig(
            name=self.name,
            role_desc=self.role_desc,
            backend=self.backend.to_config(),
            global_prompt=self.global_prompt,
            agent_mode=self.agent_mode,
        )

    def query(
        self,
        history_messages: List[Message],
        request_msg: Message = None,
        *args,
        **kwargs,
    ) -> str:
        return self.backend.query(
            agent_name=self.name,
            role_desc=self.role_desc,
            history_messages=history_messages,
            global_prompt=self.global_prompt,
            request_msg=request_msg,
            *args,
            **kwargs,
        )

    def __call__(
        self,
        args,
        observation: List[Message],
        messages: MessagePool,
        questions: Optional[QuestionPool],
        state=(0, "daytime", "", []),
    ) -> str:
        try:
            if self.name == "Player 1" and args and args.human_in_combat:
                response = normalize_text_for_log(input("Now you say: "))
                log_stem = getattr(args, "log_file_stem", None) or str(args.current_game_number)
                with open(
                    os.path.join(args.logs_path_to, log_stem + ".md"),
                    "a",
                    encoding="utf-8",
                ) as f:
                    f.write(f"Player 1: {response}  \n")
            else:
                response = self.agent.act(
                    observation=observation,
                    msgs=messages,
                    ques=questions,
                    state=state,
                )
        except RetryError as e:
            logging.warning(
                f"Agent {self.name} failed to generate a response. "
                f"Error: {e.last_attempt.exception()}. "
                "Sending signal to end the conversation."
            )
            response = SIGNAL_END_OF_CONVERSATION

        return response

    def reset(self):
        self.backend.reset()
        self.agent.reset()

    def update_belief_after_public_utterance(
        self,
        observation: List[Message],
        messages: MessagePool,
        questions: Optional[QuestionPool],
        state=(0, "daytime", "", []),
        speaker_name: str = "",
    ):
        return self.agent.update_belief_after_public_utterance(
            observation=observation,
            msgs=messages,
            ques=questions,
            state=state,
            speaker_name=speaker_name,
        )

    def refresh_belief_after_public_broadcast(
        self,
        observation: List[Message],
        messages: MessagePool,
        questions: Optional[QuestionPool],
        state=(0, "daytime", "", []),
        event_label: str = "",
    ):
        return self.agent.refresh_belief_after_public_broadcast(
            observation=observation,
            msgs=messages,
            ques=questions,
            state=state,
            event_label=event_label,
        )


class BaselineModerator(BaselinePlayer):
    def __init__(
        self,
        args,
        role_desc: str,
        backend: Union[BackendConfig, IntelligenceBackend],
        terminal_condition: str,
        global_prompt: str = None,
        **kwargs,
    ):
        super().__init__(
            args=args,
            name="Moderator",
            role_desc=role_desc,
            backend=backend,
            global_prompt=global_prompt,
            **kwargs,
        )
        self.terminal_condition = terminal_condition

    def to_config(self) -> AgentConfig:
        return AgentConfig(
            name=self.name,
            role_desc=self.role_desc,
            backend=self.backend.to_config(),
            terminal_condition=self.terminal_condition,
            global_prompt=self.global_prompt,
            agent_mode=self.agent_mode,
        )

    def is_terminal(self, history: List[Message], *args, **kwargs) -> bool:
        if history[-1].content == SIGNAL_END_OF_CONVERSATION:
            return True

        try:
            request_msg = Message(agent_name=self.name, content=self.terminal_condition, turn=-1)
            response = self.query(history_messages=history, request_msg=request_msg, *args, **kwargs)
        except RetryError as e:
            logging.warning(
                f"Agent {self.name} failed to generate a response. "
                f"Error: {e.last_attempt.exception()}."
            )
            return True

        if re.match(r"yes|y|yea|yeah|yep|yup|sure|ok|okay|alright", response, re.IGNORECASE):
            return True
        return False
