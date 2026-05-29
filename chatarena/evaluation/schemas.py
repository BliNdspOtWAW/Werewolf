from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Dict, List, Optional


def to_serializable(value: Any) -> Any:
    if is_dataclass(value):
        return {k: to_serializable(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_serializable(item) for item in value]
    if isinstance(value, tuple):
        return [to_serializable(item) for item in value]
    return value


@dataclass
class RunManifest:
    experiment_id: str
    run_id: str
    game_id: int
    agent_mode: str
    environment_config_path: str
    role_config_path: str
    player_assignment_path: Optional[str]
    model_config_path: Optional[str]
    roles_assignment_path: Optional[str]
    role_template_path: Optional[str]
    player_assignment_mode: str
    play_mode: str
    assignment_seed: Optional[int]
    suite_name: Optional[str] = None
    suite_type: Optional[str] = None
    variant_name: Optional[str] = None
    matchup_id: Optional[str] = None
    expected_play_mode: Optional[str] = None
    camp_assignment: Optional[str] = None
    unique_models: List[str] = field(default_factory=list)
    resolved_players: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    raw_player_assignment: Any = None
    raw_roles_assignment: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GameTrace:
    manifest: Dict[str, Any]
    game: Dict[str, Any]
    appearances: List[Dict[str, Any]] = field(default_factory=list)
    votes: List[Dict[str, Any]] = field(default_factory=list)
    night_actions: List[Dict[str, Any]] = field(default_factory=list)
    role_predictions: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class MetricRow:
    metric_name: str
    group: Dict[str, Any]
    numerator: float
    denominator: float
    value: Optional[float]
    run_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GameMetrics:
    run_id: str
    rows: List[MetricRow] = field(default_factory=list)


@dataclass
class RunArtifact:
    manifest: RunManifest
    trace: GameTrace
    metrics: GameMetrics


@dataclass
class AggregateReport:
    experiment_id: str
    run_count: int
    games: List[Dict[str, Any]] = field(default_factory=list)
    appearances: List[Dict[str, Any]] = field(default_factory=list)
    votes: List[Dict[str, Any]] = field(default_factory=list)
    night_actions: List[Dict[str, Any]] = field(default_factory=list)
    role_predictions: List[Dict[str, Any]] = field(default_factory=list)
    aggregate_metrics: List[MetricRow] = field(default_factory=list)
