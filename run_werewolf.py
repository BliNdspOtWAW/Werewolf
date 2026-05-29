"""
Automatic Running Script of Werewolf Game
Developed by Yuzhuang Xu, Tsinghua University
v1.0 2023-05-04
Base Platform: ChatArena(https://github.com/chatarena/chatarena)
"""

import argparse
import json
import os
import random
import re
import sys
from copy import deepcopy

from chatarena.arena import Arena, TooManyInvalidActions
from chatarena.config import ArenaConfig
from chatarena.evaluation import (
    EvaluationRecorder,
    RunArtifact,
    build_run_manifest,
    evaluate_trace,
    save_run_artifacts,
)
from chatarena.message import Message
from chatarena.prompts import (
    build_global_prompt,
    build_player_role_desc,
    load_role_config,
)
from chatarena.policy.decision_policy import DecisionPolicy
from chatarena.utils import configure_utf8_stdio, normalize_text_for_log


def _normalize_player_list(raw, prefix="Player"):
    """Convert ['Player', '1'] style argv fragments into ['Player 1'] names."""
    if not raw:
        return []
    out = []
    i = 0
    while i < len(raw):
        if raw[i] == prefix and i + 1 < len(raw) and str(raw[i + 1]).isdigit():
            out.append(f"{prefix} {raw[i + 1]}")
            i += 2
        else:
            out.append(raw[i])
            i += 1
    return out


def _configure_stdio():
    """Force UTF-8 console/file redirection on Windows so logs and .con stay readable."""
    configure_utf8_stdio()


def _build_parser():
    """Keep CLI definition centralized so the top-level flow stays readable."""
    parser = argparse.ArgumentParser(description="The command-line parameter of werewolf game.")

    parser.add_argument("--current-game-number", type=int, default=0, help="this is the serial number of current game, must a integer")
    parser.add_argument("--message-window", type=int, default=10, help="number of the newest message for driving game reasoning")
    parser.add_argument("--max-tokens", type=int, default=100, help="maximum tokens of each generation")
    parser.add_argument("--temperature", type=float, default=0.2, help="temperature hyper-parameter of generation model")
    parser.add_argument("--use-api-server", type=int, default=0, help="use the self-developed api server for anytime calling")
    parser.add_argument("--environment-config", type=str, default="./examples/werewolf.json", help="json file that define the rule and players")
    parser.add_argument("--logs-path-to", type=str, default="./logs", help="path of saving log files of competitive talking")
    parser.add_argument(
        "--agent-mode",
        type=str,
        default="baseline",
        help="agent preset to use: baseline, graph, probe, wm, memory, or full",
    )
    parser.add_argument("--use-llm-event-summary", type=int, default=1, help="enable validated LLM semantic candidates in public EventSummary")
    parser.add_argument("--experiment-id", type=str, default="default", help="experiment namespace for structured evaluation outputs")
    parser.add_argument("--eval-output-dir", type=str, default="./artifacts/eval", help="root directory for structured evaluation outputs")
    parser.add_argument("--run-label", type=str, default=None, help="human-readable stem used for markdown/console/experience file names")
    parser.add_argument("--suite-name", type=str, default=None, help="optional suite label propagated from run_experiments.py")
    parser.add_argument("--suite-type", type=str, default=None, help="optional suite type propagated from run_experiments.py")
    parser.add_argument("--variant-name", type=str, default=None, help="optional variant label propagated from run_experiments.py")
    parser.add_argument("--matchup-id", type=str, default=None, help="optional matchup identifier propagated from run_experiments.py")
    parser.add_argument("--expected-play-mode", type=str, default=None, help="optional orchestrator-side play mode label")
    parser.add_argument("--camp-assignment", type=str, default=None, help="optional camp assignment label, e.g. evil:modelA|good:modelB")

    parser.add_argument("--role-config", type=str, default="./config/1.json", help="json file that define the number of roles")
    parser.add_argument("--roles-assignment", type=str, default=None, help="optional JSON file to fix each player's role: list by order [\"werewolf\",\"seer\",...] or dict {\"Player 1\":\"werewolf\",\"Player 2\":\"seer\",...}; must match role-config counts")
    parser.add_argument("--player-assignment", type=str, default=None, help="optional JSON file to configure players. Supports manual per-player entries, fixed-role random-model mode, and fixed-role camp-model mode")
    parser.add_argument("--model-config", type=str, default=None, help="optional JSON file defining reusable backend/model presets, e.g. {\"default\": {\"backend_type\": \"openai-chat\", \"model\": \"gpt-5.1-mini\"}}")
    parser.add_argument("--human-in-combat", action="store_true", default=False, help="enable Player 1 with human")
    parser.add_argument("--save-memory", action="store_true", default=False, help="save unified policy memory snapshots for the current run")
    parser.add_argument("--policy-memory-dir", type=str, default=None, help="optional di_save_experiences(arena, args)rectory for unified policy memory storage")
    parser.add_argument("--probe-enabled-roles", type=str, default="", help="comma-separated roles allowed to use probe strategy rollout, e.g. villager")
    parser.add_argument("--probe-risk-low", type=float, default=0.25, help="sampling weight for low-risk probe strategy selection")
    parser.add_argument("--probe-risk-medium", type=float, default=0.5, help="sampling weight for medium-risk probe strategy selection")
    parser.add_argument("--probe-risk-high", type=float, default=0.25, help="sampling weight for high-risk probe strategy selection")

    return parser


def _normalize_cli_args(args):
    """Normalize arguments that may be split by argparse because of spaces."""
    return args


def _resolve_config_path(path, base_path=None):
    if path is None:
        return None
    if os.path.isabs(path):
        return path

    candidates = []
    if base_path:
        candidates.append(os.path.join(os.path.dirname(base_path), path))
    candidates.append(path)

    for candidate in candidates:
        normalized = os.path.normpath(candidate)
        if os.path.exists(normalized):
            return normalized
    return os.path.normpath(candidates[0])


def _load_json_file(path, base_path=None):
    resolved_path = _resolve_config_path(path, base_path=base_path)
    with open(resolved_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_roles_assignment(args):
    """Load optional fixed role assignment for deterministic experiments."""
    if getattr(args, "roles_assignment", None):
        args.roles_assignment_path = _resolve_config_path(args.roles_assignment)
        args.roles_assignment = _load_json_file(args.roles_assignment_path)
    else:
        args.roles_assignment_path = None
        args.roles_assignment = None
    args.roles_assignment_raw = deepcopy(args.roles_assignment)
    return args


def _load_player_assignment(args):
    """Load optional per-player unified assignment without changing defaults."""
    if getattr(args, "player_assignment", None):
        args.player_assignment_path = _resolve_config_path(args.player_assignment)
        args.player_assignment = _load_json_file(args.player_assignment_path)
    else:
        args.player_assignment_path = None
        args.player_assignment = None
    args.player_assignment_raw = deepcopy(args.player_assignment)
    return args


def _load_model_config(args):
    """Load optional reusable backend/model presets from config/."""
    if getattr(args, "model_config", None):
        args.model_config_path = _resolve_config_path(args.model_config)
        args.model_config = _load_json_file(args.model_config_path)
    else:
        args.model_config_path = None
        args.model_config = None
    return args


_configure_stdio()


def _prepare_output_dirs(args):
    """Create output directories before any log / experience writes happen."""
    os.makedirs(args.logs_path_to, exist_ok=True)
    if getattr(args, "save_memory", False) and getattr(args, "policy_memory_dir", None):
        os.makedirs(args.policy_memory_dir, exist_ok=True)
    if getattr(args, "eval_output_dir", None):
        os.makedirs(os.path.join(args.eval_output_dir, "runs"), exist_ok=True)
        os.makedirs(os.path.join(args.eval_output_dir, "reports"), exist_ok=True)


def _safe_slug(value):
    text = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(value or "").strip())
    text = re.sub(r"_+", "_", text)
    return text.strip("._-") or "run"


def _prepare_run_naming(args):
    run_label = getattr(args, "run_label", None)
    if not run_label:
        run_label = f"game_{args.current_game_number}"
    args.run_label = _safe_slug(run_label)
    args.log_file_stem = args.run_label
    args.exp_file_stem = args.run_label
    args.ques_file_stem = args.run_label
    return args


def _prepare_policy_memory_dir(args):
    """Isolate per-run policy memory so parallel batches do not share one pickle file."""
    if not getattr(args, "save_memory", False):
        return args
    base_dir = getattr(args, "policy_memory_dir", None) or "./memory/policy"
    args.policy_memory_root = os.path.normpath(base_dir)
    args.policy_memory_dir = os.path.join(args.policy_memory_root, args.run_label)
    return args


def _build_log_header_snapshot(args):
    snapshot = {}
    for key, value in vars(args).items():
        if key in {"eval_recorder"}:
            continue
        snapshot[key] = value
    return snapshot


def _write_run_header(args, run_manifest):
    """Store resolved runtime configuration for later debugging and experiment replay."""
    with open(os.path.join(args.logs_path_to, args.log_file_stem + ".md"), "w", encoding="utf-8") as f:
        for arg, value in _build_log_header_snapshot(args).items():
            f.write(normalize_text_for_log(f"{arg} : {value}  ") + "\n")
        f.write("\n")
        f.write("resolved_run_manifest :  \n")
        f.write(normalize_text_for_log(json.dumps(run_manifest, ensure_ascii=False, indent=2)) + "\n")
        f.write("\n")


def _load_environment_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _align_players_with_role_config(config, role_config_path):
    """Resize player templates to match the table size implied by role_config."""
    role_config = load_role_config(role_config_path)
    target_players = sum(role_config.values())
    players = list(config.get("players", []))
    if not players:
        raise ValueError("environment_config must define at least one player template")

    base_player = players[0]
    aligned_players = []
    for i in range(target_players):
        template = players[i] if i < len(players) else base_player
        player_cfg = json.loads(json.dumps(template, ensure_ascii=False))
        player_cfg["name"] = f"Player{i + 1}"
        aligned_players.append(player_cfg)

    config["players"] = aligned_players
    return config


def _get_player_assignment_entry(player_assignment, player_name):
    if not player_assignment:
        return {}

    def _candidate_names(name):
        compact = str(name).replace(" ", "")
        match = re.match(r"^([A-Za-z]+)(\d+)$", compact)
        spaced = f"{match.group(1)} {match.group(2)}" if match else str(name)
        return [str(name), compact, spaced]

    for candidate in _candidate_names(player_name):
        if candidate in player_assignment:
            return player_assignment[candidate]
    return {}


def _canonical_lookup_key(value):
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def _normalize_model_preset_name(preset_name, model_config):
    if preset_name is None or not model_config:
        return preset_name
    if preset_name in model_config:
        return preset_name

    target = _canonical_lookup_key(preset_name)
    for candidate in model_config:
        if _canonical_lookup_key(candidate) == target:
            return candidate
    return preset_name


def _normalize_roles_assignment(raw_roles_assignment, player_names):
    if not raw_roles_assignment:
        return {}

    if isinstance(raw_roles_assignment, list):
        if len(raw_roles_assignment) != len(player_names):
            raise ValueError(
                f"roles_assignment list length {len(raw_roles_assignment)} != players {len(player_names)}"
            )
        return {
            player_name: str(raw_roles_assignment[idx]).strip().lower()
            for idx, player_name in enumerate(player_names)
        }

    if isinstance(raw_roles_assignment, dict):
        normalized = {}
        for player_name in player_names:
            role = None
            compact = str(player_name).replace(" ", "")
            match = re.match(r"^([A-Za-z]+)(\d+)$", compact)
            spaced = f"{match.group(1)} {match.group(2)}" if match else str(player_name)
            for candidate in (player_name, compact, spaced):
                role = raw_roles_assignment.get(candidate)
                if role is not None:
                    break
            if role is not None:
                normalized[player_name] = str(role).strip().lower()
        return normalized

    raise ValueError("roles_assignment must be either a list or a dict")


def _load_fixed_roles_assignment(player_assignment, player_names, fallback_roles_assignment=None, base_path=None):
    role_source = None
    if isinstance(player_assignment, dict):
        role_source = player_assignment.get("role_assignment")
        if role_source is None:
            role_source = player_assignment.get("roles_assignment")

    if role_source is None:
        role_source = fallback_roles_assignment
    elif isinstance(role_source, str):
        role_source = _load_json_file(role_source, base_path=base_path)

    normalized_roles = _normalize_roles_assignment(role_source, player_names)
    if len(normalized_roles) != len(player_names):
        raise ValueError("player_assignment fixed-role mode requires a complete role assignment for every player")
    return normalized_roles


def _normalize_model_pool_entry(entry):
    if isinstance(entry, str):
        return {"model_preset": entry}
    if isinstance(entry, dict):
        normalized = deepcopy(entry)
        normalized.pop("role", None)
        return normalized
    raise ValueError("model pool entries must be strings or dicts")


def _normalize_model_pool(pool_value, field_name):
    if pool_value is None:
        raise ValueError(f"player_assignment missing '{field_name}'")
    if isinstance(pool_value, (str, dict)):
        pool_value = [pool_value]
    if not isinstance(pool_value, list) or not pool_value:
        raise ValueError(f"player_assignment field '{field_name}' must be a non-empty list, string, or object")
    return [_normalize_model_pool_entry(entry) for entry in pool_value]


def _pick_model_entries(player_names, model_pool, rng, allow_duplicates=None):
    if not player_names:
        return {}

    if allow_duplicates is None:
        allow_duplicates = len(model_pool) < len(player_names)

    if allow_duplicates:
        return {
            player_name: deepcopy(rng.choice(model_pool))
            for player_name in player_names
        }

    if len(model_pool) < len(player_names):
        raise ValueError("model pool is smaller than player count; enable duplicates or provide more models")

    shuffled_pool = [deepcopy(entry) for entry in model_pool]
    rng.shuffle(shuffled_pool)
    return {
        player_name: shuffled_pool[idx]
        for idx, player_name in enumerate(player_names)
    }


def _get_role_camp(role_name):
    return "evil" if str(role_name).strip().lower() == "werewolf" else "good"


def _resolve_player_assignment(player_assignment, player_names, fallback_roles_assignment=None, base_path=None):
    if not player_assignment:
        return None
    if not isinstance(player_assignment, dict):
        raise ValueError("player_assignment must be a dict")

    mode = str(player_assignment.get("mode", "")).strip().lower()
    if not mode:
        return player_assignment

    if mode in {"manual", "per_player", "custom"}:
        players = player_assignment.get("players")
        if not isinstance(players, dict):
            raise ValueError("manual player_assignment mode requires a 'players' object")
        return players

    if mode in {"random_models", "fixed_roles_random_models", "role_assignment_random_models"}:
        fixed_roles = _load_fixed_roles_assignment(
            player_assignment,
            player_names,
            fallback_roles_assignment=fallback_roles_assignment,
            base_path=base_path,
        )
        model_pool = _normalize_model_pool(
            player_assignment.get("model_pool", player_assignment.get("models")),
            "model_pool",
        )
        rng = random.Random(player_assignment.get("seed"))
        model_entries = _pick_model_entries(
            player_names,
            model_pool,
            rng,
            allow_duplicates=player_assignment.get("allow_duplicate_models"),
        )
        return {
            player_name: {
                "role": fixed_roles[player_name],
                **model_entries[player_name],
            }
            for player_name in player_names
        }

    if mode in {"camp_models", "fixed_roles_camp_models", "role_assignment_by_camp"}:
        fixed_roles = _load_fixed_roles_assignment(
            player_assignment,
            player_names,
            fallback_roles_assignment=fallback_roles_assignment,
            base_path=base_path,
        )
        raw_camp_pools = player_assignment.get("camp_model_pools") or player_assignment.get("camp_models")
        if not isinstance(raw_camp_pools, dict):
            raise ValueError("camp player_assignment mode requires 'camp_model_pools'")

        rng = random.Random(player_assignment.get("seed"))
        camp_to_players = {"good": [], "evil": []}
        for player_name in player_names:
            camp_to_players[_get_role_camp(fixed_roles[player_name])].append(player_name)

        resolved_players = {}
        for camp_name, camp_players in camp_to_players.items():
            if not camp_players:
                continue
            model_pool = _normalize_model_pool(raw_camp_pools.get(camp_name), f"camp_model_pools.{camp_name}")
            model_entries = _pick_model_entries(
                camp_players,
                model_pool,
                rng,
                allow_duplicates=player_assignment.get("allow_duplicate_models"),
            )
            for player_name in camp_players:
                resolved_players[player_name] = {
                    "role": fixed_roles[player_name],
                    **model_entries[player_name],
                }
        return resolved_players

    raise ValueError(f"unsupported player_assignment mode '{mode}'")


def _merge_unified_player_roles(player_names, roles_assignment, player_assignment):
    """Treat per-player role config as the canonical unified interface when provided."""
    merged_roles = _normalize_roles_assignment(roles_assignment, player_names)
    for player_name in player_names:
        entry = _get_player_assignment_entry(player_assignment, player_name)
        if isinstance(entry, dict) and entry.get("role"):
            merged_roles[player_name] = str(entry["role"]).strip().lower()
    return merged_roles or None


def _resolve_player_backend(base_backend, player_assignment_entry, model_config):
    """Resolve backend settings from base env config + model preset + per-player overrides."""
    backend = deepcopy(base_backend)
    entry = player_assignment_entry if isinstance(player_assignment_entry, dict) else {}
    presets = model_config or {}

    preset_name = entry.get("model_preset") or entry.get("model_profile")
    preset_name = _normalize_model_preset_name(preset_name, presets)
    if preset_name:
        preset_backend = presets.get(preset_name)
        if not isinstance(preset_backend, dict):
            raise ValueError(f"model preset '{preset_name}' is missing or invalid")
        backend.update(deepcopy(preset_backend))

    if isinstance(entry.get("backend"), dict):
        backend.update(deepcopy(entry["backend"]))

    for key in ("backend_type", "model", "temperature", "max_tokens"):
        if entry.get(key) is not None:
            backend[key] = entry[key]

    return backend


def _build_arena_config(config):
    """Translate the environment JSON into the ArenaConfig shape used by ChatArena."""
    n_players = len(config["players"])
    moderator_config = {
        "role_desc": "",
        "global_prompt": config["global_prompt"],
        "terminal_condition": "",
        "backend": {
            "backend_type": "openai-chat",
            "temperature": 0.2,
            "max_tokens": 100,
        },
    }
    env_config = {
        "env_type": "werewolf",
        "parallel": False,
        "moderator": moderator_config,
        "moderator_visibility": "all",
        "moderator_period": "turn",
    }

    player_configs = []
    player_assignment = config.get("player_assignment") or {}
    model_config = config.get("model_config") or {}
    for i, player in enumerate(config["players"]):
        player_name = f"Player {i + 1}"
        player_assignment_entry = _get_player_assignment_entry(player_assignment, player_name)
        backend = _resolve_player_backend(player["backend"], player_assignment_entry, model_config)
        player_name = f"Player {i + 1}"
        player_configs.append(
            {
                "name": player_name,
                "role_desc": build_player_role_desc(
                    player["role_desc"],
                    i + 1,
                    n_players,
                ),
                "global_prompt": config["global_prompt"],
                "backend": backend,
                "agent_mode": str(player_assignment_entry.get("agent_mode")).strip().lower()
                if isinstance(player_assignment_entry, dict) and player_assignment_entry.get("agent_mode")
                else None,
            }
        )

    return ArenaConfig(players=player_configs, environment=env_config)


def _run_game_loop(arena, args):
    """Drive the environment until it reports a terminal timestep."""
    while True:
        try:
            timestep = arena.step(args)
        except TooManyInvalidActions:
            timestep = arena.current_timestep
            timestep.observation.append(
                Message("System", "Too many invalid actions. Game over.", turn=-1, visible_to="all")
            )
            timestep.terminal = True

        if timestep.terminal:
            break


def _build_game_result(arena):
    """Collect metadata that is saved together with experience trajectories."""
    env = arena.environment
    if getattr(env, "_winner_camp", None) is None:
        return {}

    return {
        "winner_camp": env._winner_camp,
        "last_turn": env.message_pool.last_turn,
        "true_roles": dict(zip(env.player_names, env._characters)) if hasattr(env, "player_names") and hasattr(env, "_characters") else {},
    }


def _sync_runtime_roles_assignment(arena, args):
    """Backfill resolved true roles after env initialization for random-role runs."""
    env = getattr(arena, "environment", None)
    player_names = getattr(env, "player_names", None)
    characters = getattr(env, "_characters", None)
    if not player_names or not characters or len(player_names) != len(characters):
        return

    runtime_roles = {
        str(player_name): str(role_name).strip().lower()
        for player_name, role_name in zip(player_names, characters)
    }
    args.roles_assignment = _merge_unified_player_roles(
        list(player_names),
        runtime_roles,
        getattr(args, "player_assignment", None),
    )


def _save_memory_snapshot(arena, args):
    """Persist the unified policy memory snapshot for the current run."""
    if not args.save_memory:
        return
    if not args.policy_memory_dir:
        raise ValueError("policy_memory_dir must be provided when save_memory=True")
    
    os.makedirs(args.policy_memory_dir, exist_ok=True)
    store = getattr(args, "probe_memory_store", None) or getattr(arena.args, "probe_memory_store", None)
    if store is None:
        print("No probe_memory_store found; skip final memory snapshot.", file=sys.stderr)
        return
    _finalize_pending_memory_end_of_run(arena, args, store)
    if hasattr(store, "save"):
        store.save()
    memory_path = os.path.join(args.policy_memory_dir, f"{args.run_label}_memory.pkl")
    
    # arena.args.memory 是你统一 memory 对象，或者从 arena 获取
    memory_obj = store.items if hasattr(store, "items") else store
    if memory_obj is None:
        print("Resolved policy memory payload is empty; skip final memory snapshot.", file=sys.stderr)
        return
    
    import pickle
    with open(memory_path, "wb") as f:
        pickle.dump(memory_obj, f)
    
    print(f"Saved memory snapshot to {memory_path}")


def _finalize_pending_memory_end_of_run(arena, args, store):
    """Sweep any still-pending policy memory items before the final pickle dump."""
    players = getattr(arena, "players", None) or []
    for player in players:
        runtime_agent = getattr(player, "agent", None)
        belief_module = getattr(runtime_agent, "belief_module", None)
        belief_state = getattr(belief_module, "belief_state", None)
        if belief_state is None:
            continue
        if store.get_latest_pending(getattr(belief_state, "agent_name", "")) is None:
            continue
        capabilities = getattr(runtime_agent, "capabilities", {}) or {}
        include_graph = bool(capabilities.get("use_graph", False))
        observation = getattr(belief_state, "history_messages", None) or []
        DecisionPolicy._finalize_pending_memory_snapshot(
            arg=args,
            belief_state=belief_state,
            observation=observation,
            include_graph=include_graph,
        )


def _save_evaluation_outputs(args, recorder, arena):
    if recorder is None:
        return
    trace = recorder.build_trace(arena.environment)
    metrics = evaluate_trace(trace)
    save_run_artifacts(
        args.eval_output_dir,
        RunArtifact(
            manifest=recorder.manifest,
            trace=trace,
            metrics=metrics,
        ),
    )


def main():
    parser = _build_parser()
    args = parser.parse_args()
    args = _normalize_cli_args(args)
    args = _load_roles_assignment(args)
    args = _load_player_assignment(args)
    args = _load_model_config(args)
    args = _prepare_run_naming(args)
    args = _prepare_policy_memory_dir(args)

    _prepare_output_dirs(args)
    config = _load_environment_config(args.environment_config)
    config = _align_players_with_role_config(config, args.role_config)
    player_names = [player["name"] for player in config["players"]]
    args.player_assignment = _resolve_player_assignment(
        args.player_assignment,
        player_names,
        fallback_roles_assignment=args.roles_assignment,
        base_path=getattr(args, "player_assignment_path", None),
    )
    args.roles_assignment = _merge_unified_player_roles(
        player_names,
        args.roles_assignment,
        args.player_assignment,
    )
    config["global_prompt"] = build_global_prompt(args.role_config)
    config["player_assignment"] = args.player_assignment
    config["model_config"] = args.model_config
    arena_config = _build_arena_config(config)
    run_manifest = build_run_manifest(args, arena_config)
    _write_run_header(args, deepcopy(run_manifest.__dict__))
    args.eval_recorder = EvaluationRecorder(run_manifest)
    arena = Arena.from_config(arena_config, args)
    _sync_runtime_roles_assignment(arena, args)
    arena.args = args

    _run_game_loop(arena, args)
    _save_memory_snapshot(arena, args)
    _save_evaluation_outputs(args, getattr(args, "eval_recorder", None), arena)


if __name__ == "__main__":
    main()
