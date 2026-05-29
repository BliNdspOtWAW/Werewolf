import json
import os
import re
from copy import deepcopy
from typing import Any, Dict, Optional

from .schemas import GameTrace, RunManifest


def _safe_relpath(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    return os.path.normpath(path)


def _slugify(value: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", str(value or "").strip())
    return text.strip("_") or "default"


def infer_side(role_name: Optional[str]) -> str:
    normalized = str(role_name or "").strip().lower()
    if normalized in {"", "pass", "none", "unknown"}:
        return "none"
    return "evil" if normalized == "werewolf" else "good"


def winner_label_for_side(side_name: Optional[str]) -> Optional[str]:
    normalized = str(side_name or "").strip().lower()
    if normalized == "evil":
        return "werewolf"
    if normalized == "good":
        return "villager"
    return None


def _extract_role_template_path(args) -> Optional[str]:
    player_assignment_raw = getattr(args, "player_assignment_raw", None)
    if isinstance(player_assignment_raw, dict):
        template_path = player_assignment_raw.get("role_assignment") or player_assignment_raw.get("roles_assignment")
        if isinstance(template_path, str):
            base_path = getattr(args, "player_assignment_path", None)
            if base_path and not os.path.isabs(template_path):
                return _safe_relpath(os.path.join(os.path.dirname(base_path), template_path))
            return _safe_relpath(template_path)
    return getattr(args, "roles_assignment_path", None)


def _resolve_player_model_fields(player_name: str, player_entry: Dict[str, Any], arena_player_cfg: Dict[str, Any]) -> Dict[str, Any]:
    backend = dict(arena_player_cfg.get("backend", {}))
    role_name = str(player_entry.get("role", "")).strip().lower()
    preset_name = player_entry.get("model_preset") or player_entry.get("model_profile")
    model_key = preset_name or player_entry.get("model") or backend.get("model") or "unknown"
    return {
        "player_name": player_name,
        "seat": int(re.search(r"(\d+)$", player_name).group(1)) if re.search(r"(\d+)$", player_name) else None,
        "role": role_name,
        "side": infer_side(role_name),
        "model_key": str(model_key),
        "model_preset": preset_name,
        "resolved_model_name": backend.get("model"),
        "backend_type": backend.get("backend_type"),
        "backend": backend,
        "assignment_entry": deepcopy(player_entry),
    }


def _nonempty_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _distinct_backend_values(resolved_players: Dict[str, Dict[str, Any]], field_name: str):
    values = []
    for player_info in resolved_players.values():
        backend = player_info.get("backend") or {}
        value = backend.get(field_name)
        if value is not None and value not in values:
            values.append(value)
    return values


def build_run_manifest(args, arena_config) -> RunManifest:
    experiment_id = str(getattr(args, "experiment_id", None) or "default")
    game_id = int(getattr(args, "current_game_number", 0))
    run_id = f"{_slugify(experiment_id)}_{game_id}"
    player_assignment = getattr(args, "player_assignment", None) or {}
    player_assignment_raw = deepcopy(getattr(args, "player_assignment_raw", None))
    player_assignment_mode = "legacy_flat"
    assignment_seed = None
    if isinstance(player_assignment_raw, dict):
        player_assignment_mode = str(player_assignment_raw.get("mode", "")).strip().lower() or "legacy_flat"
        assignment_seed = player_assignment_raw.get("seed")

    resolved_players = {}
    for player_cfg in arena_config.players:
        player_name = str(player_cfg["name"])
        player_entry = player_assignment.get(player_name, {})
        resolved_players[player_name] = _resolve_player_model_fields(player_name, player_entry, player_cfg)

    unique_models = sorted({str(player_info.get("model_key", "unknown")) for player_info in resolved_players.values()})
    play_mode = "mirror_self_play" if len(unique_models) <= 1 else "cross_play"

    resolved_temperatures = _distinct_backend_values(resolved_players, "temperature")
    resolved_max_tokens = _distinct_backend_values(resolved_players, "max_tokens")
    metadata = {
        "message_window": getattr(args, "message_window", None),
        "requested_temperature": getattr(args, "temperature", None),
        "requested_max_tokens": getattr(args, "max_tokens", None),
        "use_api_server": getattr(args, "use_api_server", None),
        "table_model_roster": unique_models,
    }
    if len(resolved_temperatures) == 1:
        metadata["temperature"] = resolved_temperatures[0]
    elif resolved_temperatures:
        metadata["temperature_values"] = resolved_temperatures
    else:
        metadata["temperature"] = getattr(args, "temperature", None)

    if len(resolved_max_tokens) == 1:
        metadata["max_tokens"] = resolved_max_tokens[0]
    elif resolved_max_tokens:
        metadata["max_token_values"] = resolved_max_tokens
    else:
        metadata["max_tokens"] = getattr(args, "max_tokens", None)
    suite_name = _nonempty_str(getattr(args, "suite_name", None))
    suite_type = _nonempty_str(getattr(args, "suite_type", None))
    variant_name = _nonempty_str(getattr(args, "variant_name", None))
    matchup_id = _nonempty_str(getattr(args, "matchup_id", None))
    expected_play_mode = _nonempty_str(getattr(args, "expected_play_mode", None))
    camp_assignment = _nonempty_str(getattr(args, "camp_assignment", None))
    if suite_name:
        metadata["suite_name"] = suite_name
    if suite_type:
        metadata["suite_type"] = suite_type
    if variant_name:
        metadata["variant_name"] = variant_name
    if matchup_id:
        metadata["matchup_id"] = matchup_id
    if expected_play_mode:
        metadata["expected_play_mode"] = expected_play_mode
    if camp_assignment:
        metadata["camp_assignment"] = camp_assignment
    if isinstance(player_assignment_raw, dict) and player_assignment_mode in {"camp_models", "fixed_roles_camp_models", "role_assignment_by_camp"}:
        metadata["camp_model_pools"] = deepcopy(player_assignment_raw.get("camp_model_pools") or player_assignment_raw.get("camp_models") or {})
    if isinstance(player_assignment_raw, dict) and player_assignment_mode in {"random_models", "fixed_roles_random_models", "role_assignment_random_models"}:
        metadata["model_pool"] = deepcopy(player_assignment_raw.get("model_pool") or player_assignment_raw.get("models") or [])

    return RunManifest(
        experiment_id=experiment_id,
        run_id=run_id,
        game_id=game_id,
        agent_mode=str(getattr(args, "agent_mode", "")),
        environment_config_path=_safe_relpath(getattr(args, "environment_config", None)),
        role_config_path=_safe_relpath(getattr(args, "role_config", None)),
        player_assignment_path=_safe_relpath(getattr(args, "player_assignment_path", None)),
        model_config_path=_safe_relpath(getattr(args, "model_config_path", None)),
        roles_assignment_path=_safe_relpath(getattr(args, "roles_assignment_path", None)),
        role_template_path=_extract_role_template_path(args),
        player_assignment_mode=player_assignment_mode,
        play_mode=play_mode,
        assignment_seed=assignment_seed,
        suite_name=suite_name,
        suite_type=suite_type,
        variant_name=variant_name,
        matchup_id=matchup_id,
        expected_play_mode=expected_play_mode,
        camp_assignment=camp_assignment,
        unique_models=unique_models,
        resolved_players=resolved_players,
        raw_player_assignment=player_assignment_raw,
        raw_roles_assignment=deepcopy(getattr(args, "roles_assignment_raw", None)),
        metadata=metadata,
    )


class EvaluationRecorder:
    def __init__(self, manifest: RunManifest):
        self.manifest = manifest
        self.votes = []
        self.night_actions = []
        self.role_predictions = []
        self._prediction_index = 0

    def _player_info(self, player_name: str) -> Dict[str, Any]:
        return self.manifest.resolved_players.get(player_name, {})

    def _common_row_fields(self) -> Dict[str, Any]:
        return {
            "suite_name": self.manifest.suite_name,
            "suite_type": self.manifest.suite_type,
            "variant_name": self.manifest.variant_name,
            "matchup_id": self.manifest.matchup_id,
            "expected_play_mode": self.manifest.expected_play_mode,
            "camp_assignment": self.manifest.camp_assignment,
        }

    def record_day_vote(self, turn: int, voter: str, target: str, true_roles: Dict[str, str]):
        voter_info = self._player_info(voter)
        target_role = true_roles.get(target, "pass")
        record = {
            "run_id": self.manifest.run_id,
            "experiment_id": self.manifest.experiment_id,
            "turn": turn,
            "phase": "daytime",
            "voter": voter,
            "voter_role": voter_info.get("role"),
            "voter_side": voter_info.get("side"),
            "voter_model": voter_info.get("model_key"),
            "target": target,
            "target_role": target_role,
            "target_side": infer_side(target_role) if target != "pass" else "none",
            "is_pass": target == "pass",
            "is_good_vote_correct_strict": int(voter_info.get("side") == "good" and target_role == "werewolf"),
            "is_good_vote_nonpass": int(voter_info.get("side") == "good" and target != "pass"),
            "is_good_vote_correct_nonpass": int(voter_info.get("side") == "good" and target != "pass" and target_role == "werewolf"),
            **self._common_row_fields(),
        }
        self.votes.append(record)

    def record_night_action(
        self,
        turn: int,
        phase: str,
        actor: str,
        action_type: str,
        target: Optional[str],
        true_roles: Dict[str, str],
        extra: Optional[Dict[str, Any]] = None,
    ):
        actor_info = self._player_info(actor) if actor else {}
        target_role = true_roles.get(target, "pass") if target else None
        record = {
            "run_id": self.manifest.run_id,
            "experiment_id": self.manifest.experiment_id,
            "turn": turn,
            "phase": phase,
            "actor": actor,
            "actor_role": actor_info.get("role"),
            "actor_side": actor_info.get("side"),
            "actor_model": actor_info.get("model_key"),
            "action_type": action_type,
            "target": target,
            "target_role": target_role,
            "target_side": infer_side(target_role) if target_role is not None else None,
            **self._common_row_fields(),
        }
        if extra:
            record.update(deepcopy(extra))
        self.night_actions.append(record)

    def record_role_prediction_snapshot(
        self,
        turn: int,
        phase: str,
        predictor: str,
        predictor_role: str,
        role_beliefs: Dict[str, Dict[str, Any]],
        snapshot_stage: str = "pre_action",
    ):
        predictor_info = self._player_info(predictor)
        for target, belief in (role_beliefs or {}).items():
            self._prediction_index += 1
            true_role = self.manifest.resolved_players.get(target, {}).get("role")
            top_role = str((belief or {}).get("top_role", "uncertain"))
            self.role_predictions.append(
                {
                    "run_id": self.manifest.run_id,
                    "experiment_id": self.manifest.experiment_id,
                    "snapshot_index": self._prediction_index,
                    "turn": turn,
                    "phase": phase,
                    "snapshot_stage": snapshot_stage,
                    "predictor": predictor,
                    "predictor_role": predictor_role,
                    "predictor_side": predictor_info.get("side"),
                    "predictor_model": predictor_info.get("model_key"),
                    "target": target,
                    "pred_top_role": top_role,
                    "pred_confidence": float((belief or {}).get("confidence", 0.0) or 0.0),
                    "true_role": true_role,
                    "is_correct": int(top_role == true_role),
                    "status": (belief or {}).get("status"),
                    **self._common_row_fields(),
                }
            )

    def build_trace(self, env) -> GameTrace:
        true_roles = {
            player_name: str(role_name).strip().lower()
            for player_name, role_name in zip(env.player_names, env._characters)
        }
        alive_players = [
            player_name
            for player_name, is_alive in zip(env.player_names, env._is_alive)
            if is_alive
        ]

        manifest_dict = deepcopy(self.manifest.__dict__)
        manifest_dict["resolved_players"] = deepcopy(self.manifest.resolved_players)

        game_row = {
            "experiment_id": self.manifest.experiment_id,
            "run_id": self.manifest.run_id,
            "game_id": self.manifest.game_id,
            "agent_mode": self.manifest.agent_mode,
            "play_mode": self.manifest.play_mode,
            "player_assignment_mode": self.manifest.player_assignment_mode,
            "role_template_id": os.path.splitext(os.path.basename(self.manifest.role_template_path))[0] if self.manifest.role_template_path else None,
            "suite_name": self.manifest.suite_name,
            "suite_type": self.manifest.suite_type,
            "variant_name": self.manifest.variant_name,
            "matchup_id": self.manifest.matchup_id,
            "expected_play_mode": self.manifest.expected_play_mode,
            "camp_assignment": self.manifest.camp_assignment,
            "winner_camp": getattr(env, "_winner_camp", None),
            "last_turn": env.message_pool.last_turn,
            "alive_players": alive_players,
            "num_players": len(env.player_names),
            "num_votes": len(self.votes),
            "num_night_actions": len(self.night_actions),
            "num_role_predictions": len(self.role_predictions),
        }

        appearances = []
        for player_name in env.player_names:
            player_info = deepcopy(self.manifest.resolved_players.get(player_name, {}))
            player_role = true_roles.get(player_name, player_info.get("role"))
            model_key = player_info.get("model_key", "unknown")
            table_roster = self.manifest.unique_models
            opponent_roster = sorted(model for model in table_roster if model != model_key)
            appearances.append(
                {
                    "experiment_id": self.manifest.experiment_id,
                    "run_id": self.manifest.run_id,
                    "game_id": self.manifest.game_id,
                    "play_mode": self.manifest.play_mode,
                    "player_assignment_mode": self.manifest.player_assignment_mode,
                    "role_template_id": game_row["role_template_id"],
                    "suite_name": self.manifest.suite_name,
                    "suite_type": self.manifest.suite_type,
                    "variant_name": self.manifest.variant_name,
                    "matchup_id": self.manifest.matchup_id,
                    "expected_play_mode": self.manifest.expected_play_mode,
                    "camp_assignment": self.manifest.camp_assignment,
                    "player_name": player_name,
                    "seat": player_info.get("seat"),
                    "role": player_role,
                    "side": infer_side(player_role),
                    "model": model_key,
                    "model_preset": player_info.get("model_preset"),
                    "resolved_model_name": player_info.get("resolved_model_name"),
                    "won": int(getattr(env, "_winner_camp", None) == winner_label_for_side(infer_side(player_role))),
                    "survived_to_end": int(player_name in alive_players),
                    "table_model_roster": "|".join(table_roster),
                    "opponent_model_roster": "|".join(opponent_roster),
                }
            )

        return GameTrace(
            manifest=manifest_dict,
            game=game_row,
            appearances=appearances,
            votes=deepcopy(self.votes),
            night_actions=deepcopy(self.night_actions),
            role_predictions=deepcopy(self.role_predictions),
        )
