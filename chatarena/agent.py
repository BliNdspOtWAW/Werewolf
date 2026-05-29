from .agents import (
    AGENT_PRESET_CAPABILITIES,
    ActionModule,
    Agent,
    AgentContext,
    AgentLogger,
    BaselineModerator,
    BaselinePlayer,
    BeliefModule,
    ModularAgent,
    NullQueryModule,
    ObservationModule,
    ProbeModule,
    QueryModule,
    RewardModule,
    SIGNAL_END_OF_CONVERSATION,
    WorldModelModule,
)


def _resolve_agent_mode(config=None, args=None) -> str:
    mode = getattr(config, "agent_mode", None) if config is not None else None
    mode = str(mode or getattr(args, "agent_mode", None) or "baseline").lower()
    if mode not in AGENT_PRESET_CAPABILITIES:
        supported = ", ".join(sorted(AGENT_PRESET_CAPABILITIES))
        raise ValueError(f"Unsupported agent_mode '{mode}'. Supported presets: {supported}.")
    return mode


class Player(BaselinePlayer):
    @classmethod
    def from_config(cls, config, args=None):
        _resolve_agent_mode(config=config, args=args)
        return BaselinePlayer.from_config(config, args)


class Moderator(BaselineModerator):
    @classmethod
    def from_config(cls, config, args=None):
        _resolve_agent_mode(config=config, args=args)
        return BaselineModerator.from_config(config, args)


__all__ = [
    "ActionModule",
    "Agent",
    "AgentContext",
    "AgentLogger",
    "BeliefModule",
    "ModularAgent",
    "ObservationModule",
    "Player",
    "Moderator",
    "NullQueryModule",
    "ProbeModule",
    "QueryModule",
    "RewardModule",
    "SIGNAL_END_OF_CONVERSATION",
    "WorldModelModule",
]
