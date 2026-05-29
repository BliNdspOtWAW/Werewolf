import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
from threading import Lock

from chatarena.evaluation import (
    aggregate_run_artifacts,
    load_run_artifacts,
    save_aggregate_report,
)


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _slugify(value):
    text = "".join(ch if ch.isalnum() else "_" for ch in str(value or "").strip())
    while "__" in text:
        text = text.replace("__", "_")
    return text.strip("_") or "default"


def _resolve_path(path, config_path=None):
    if path is None:
        return None
    if os.path.isabs(path):
        return path

    candidates = []
    if config_path:
        candidates.append(os.path.normpath(os.path.join(os.path.dirname(config_path), path)))
    candidates.append(os.path.normpath(os.path.join(PROJECT_ROOT, path)))
    candidates.append(os.path.normpath(path))

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return candidates[0]


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def _normalize_roles_assignment(raw_roles_assignment):
    if isinstance(raw_roles_assignment, list):
        return {f"Player {idx + 1}": str(role).strip().lower() for idx, role in enumerate(raw_roles_assignment)}
    if isinstance(raw_roles_assignment, dict):
        normalized = {}
        for key, value in raw_roles_assignment.items():
            normalized[str(key).replace("Player", "Player ").replace("  ", " ").strip()] = str(value).strip().lower()
        return normalized
    raise ValueError("role assignment must be a list or dict")


def _load_role_template(path):
    return _normalize_roles_assignment(_load_json(path))


def _model_identifier(model_entry):
    if isinstance(model_entry, dict):
        return str(model_entry.get("model_preset") or model_entry.get("model") or "unknown")
    return str(model_entry)


def _rotate_list(values, offset):
    if not values:
        return []
    offset = offset % len(values)
    return list(values[offset:]) + list(values[:offset])


def _expand_rotation_variants(seat_models, rotation_mode=None, rotation_offsets=None):
    base = list(seat_models)
    if rotation_offsets:
        return [(_rotate_list(base, int(offset)), int(offset)) for offset in rotation_offsets]
    if str(rotation_mode or "").strip().lower() == "all":
        return [(_rotate_list(base, offset), offset) for offset in range(len(base))]
    return [(base, 0)]


def _normalize_suite_repeats(suite, default_repeats):
    return int(suite.get("repeats", default_repeats))


def _write_generated_player_assignment(path, payload):
    _ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _build_manual_assignment(role_map, seat_models):
    players = {}
    ordered_players = sorted(role_map.keys(), key=lambda name: int("".join(ch for ch in name if ch.isdigit()) or 0))
    if len(seat_models) != len(ordered_players):
        raise ValueError(f"seat_models length {len(seat_models)} != player count {len(ordered_players)}")
    for idx, player_name in enumerate(ordered_players):
        model_entry = seat_models[idx]
        if isinstance(model_entry, str):
            model_entry = {"model_preset": model_entry}
        elif not isinstance(model_entry, dict):
            raise ValueError("seat model entries must be strings or dicts")
        players[player_name] = {
            "role": role_map[player_name],
            **deepcopy(model_entry),
        }
    return {"mode": "manual", "players": players}


def _build_camp_assignment(template_path, evil_model, good_model, seed_value=None):
    payload = {
        "mode": "camp_models",
        "role_assignment": template_path,
        "camp_model_pools": {
            "evil": [deepcopy(evil_model)],
            "good": [deepcopy(good_model)],
        },
    }
    if seed_value is not None:
        payload["seed"] = seed_value
    return payload


def _pairwise_matchup_id(model_a, model_b):
    ordered = sorted([str(model_a), str(model_b)])
    return f"{_slugify(ordered[0])}__vs__{_slugify(ordered[1])}"


def _override_seed(payload, seed_value):
    cloned = deepcopy(payload)
    cloned["seed"] = seed_value
    return cloned


def _json_arg_pairs(arg_dict):
    args = []
    for key, value in arg_dict.items():
        if value is None:
            continue
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                args.append(flag)
            continue
        if isinstance(value, (list, tuple)):
            args.append(flag)
            args.extend([str(item) for item in value])
            continue
        args.extend([flag, str(value)])
    return args


def _default_output_roots(config):
    roots = config.get("output_roots", {})
    return {
        "logs": _resolve_path(roots.get("logs", "./logs/experiments")),
        "eval": _resolve_path(roots.get("eval", "./artifacts/eval")),
    }


def _default_schedule(config):
    schedule = config.get("schedule", {})
    return {
        "start_game_number": int(schedule.get("start_game_number", 1000)),
        "repeats": int(schedule.get("repeats", 1)),
        "max_workers": int(schedule.get("max_workers", 1)),
        "timeout_sec": int(schedule.get("timeout_sec", 7200)),
        "resume": bool(schedule.get("resume", True)),
        "fail_fast": bool(schedule.get("fail_fast", False)),
    }


def _base_args(config, config_path):
    base_args = deepcopy(config.get("base_args", {}))
    resolved = {}
    for key, value in base_args.items():
        if key in {"environment_config", "role_config", "model_config"}:
            resolved[key] = _resolve_path(value, config_path=config_path)
        else:
            resolved[key] = value
    return resolved


def _build_run_descriptor(
    experiment_id,
    suite_name,
    suite_type,
    game_number,
    repeat_index,
    player_assignment_path,
    role_template_path,
    extra=None,
):
    run_id = f"{_slugify(experiment_id)}_{game_number}"
    descriptor = {
        "run_id": run_id,
        "experiment_id": experiment_id,
        "suite_name": suite_name,
        "suite_type": suite_type,
        "game_number": game_number,
        "repeat_index": repeat_index,
        "player_assignment_path": player_assignment_path,
        "role_template_path": role_template_path,
    }
    if extra:
        descriptor.update(extra)
    return descriptor


def _role_template_id(template_path):
    if not template_path:
        return "auto"
    return os.path.splitext(os.path.basename(template_path))[0]


def _run_mode_label(suite_type):
    normalized = str(suite_type or "").strip().lower()
    if normalized == "mirror_self_play":
        return "selfplay"
    if normalized == "mirror_self_play_random_roles":
        return "selfplay"
    if normalized == "cross_play":
        return "cross"
    if normalized in {"camp_pairwise_cross_play", "pairwise_camp_cross_play", "camp_cross_play"}:
        return "camp"
    return "run"


def _build_run_label(run):
    mode_label = _run_mode_label(run.get("suite_type"))
    variant_label = _slugify(run.get("variant_name") or run.get("suite_name") or "variant")
    template_label = _slugify(_role_template_id(run.get("role_template_path")))
    return f"{mode_label}_{variant_label}_tpl_{template_label}_g{run['game_number']}"


def _expand_suite_runs(config, config_path, suite, schedule, plan_inputs_dir):
    experiment_id = config["experiment_id"]
    suite_name = str(suite["name"])
    suite_type = str(suite["type"]).strip().lower()
    default_repeats = schedule["repeats"]
    runs = []

    if suite_type == "mirror_self_play":
        role_templates = suite.get("role_templates") or []
        models = suite.get("models") or []
        repeats = _normalize_suite_repeats(suite, default_repeats)
        counter = 0
        for model_name in models:
            for template_raw in role_templates:
                template_path = _resolve_path(template_raw, config_path=config_path)
                role_map = _load_role_template(template_path)
                ordered_players = sorted(role_map.keys(), key=lambda name: int("".join(ch for ch in name if ch.isdigit()) or 0))
                seat_models = [model_name for _ in ordered_players]
                payload = _build_manual_assignment(role_map, seat_models)
                template_id = os.path.splitext(os.path.basename(template_path))[0]
                for repeat_index in range(repeats):
                    counter += 1
                    input_name = f"{_slugify(suite_name)}__mirror__{_slugify(model_name)}__{template_id}__r{repeat_index + 1}.json"
                    input_path = os.path.join(plan_inputs_dir, input_name)
                    _write_generated_player_assignment(input_path, payload)
                    runs.append(
                        _build_run_descriptor(
                            experiment_id,
                            suite_name,
                            suite_type,
                            game_number=None,
                            repeat_index=repeat_index,
                            player_assignment_path=input_path,
                            role_template_path=template_path,
                            extra={
                                "variant_name": str(model_name),
                                "expected_play_mode": "mirror_self_play",
                                "model_roster": [str(model_name)],
                            },
                        )
                    )
        return runs

    if suite_type in {"mirror_self_play_random_roles", "selfplay_random_roles", "random_roles_selfplay"}:
        models = suite.get("models") or []
        repeats = _normalize_suite_repeats(suite, default_repeats)
        counter = 0
        for model_name in models:
            for repeat_index in range(repeats):
                counter += 1
                runs.append(
                    _build_run_descriptor(
                        experiment_id,
                        suite_name,
                        suite_type,
                        game_number=None,
                        repeat_index=repeat_index,
                        player_assignment_path=None,
                        role_template_path=None,
                        extra={
                            "variant_name": str(model_name),
                            "expected_play_mode": "mirror_self_play_random_roles",
                            "model_roster": [str(model_name)],
                        },
                    )
                )
        return runs

    if suite_type == "cross_play":
        role_templates = suite.get("role_templates") or []
        raw_variants = suite.get("variants") or suite.get("seat_models") or []
        repeats = _normalize_suite_repeats(suite, default_repeats)
        for variant_index, raw_variant in enumerate(raw_variants):
            if isinstance(raw_variant, dict):
                variant_name = raw_variant.get("name") or f"variant_{variant_index + 1}"
                seat_models = raw_variant.get("models") or raw_variant.get("seat_models") or []
            else:
                variant_name = f"variant_{variant_index + 1}"
                seat_models = raw_variant
            if not isinstance(seat_models, list) or not seat_models:
                raise ValueError(f"cross_play suite '{suite_name}' has an invalid seat model variant")

            rotation_mode = suite.get("rotation_mode")
            rotation_offsets = suite.get("rotation_offsets")
            expanded_variants = _expand_rotation_variants(seat_models, rotation_mode=rotation_mode, rotation_offsets=rotation_offsets)
            for rotated_models, rotation_offset in expanded_variants:
                for template_raw in role_templates:
                    template_path = _resolve_path(template_raw, config_path=config_path)
                    role_map = _load_role_template(template_path)
                    payload = _build_manual_assignment(role_map, rotated_models)
                    template_id = os.path.splitext(os.path.basename(template_path))[0]
                    for repeat_index in range(repeats):
                        input_name = (
                            f"{_slugify(suite_name)}__cross__{_slugify(variant_name)}__rot{rotation_offset}__"
                            f"{template_id}__r{repeat_index + 1}.json"
                        )
                        input_path = os.path.join(plan_inputs_dir, input_name)
                        _write_generated_player_assignment(input_path, payload)
                        runs.append(
                            _build_run_descriptor(
                                experiment_id,
                                suite_name,
                                suite_type,
                                game_number=None,
                                repeat_index=repeat_index,
                                player_assignment_path=input_path,
                                role_template_path=template_path,
                                extra={
                                    "variant_name": str(variant_name),
                                    "rotation_offset": rotation_offset,
                                    "expected_play_mode": "cross_play",
                                    "model_roster": [_model_identifier(item) for item in rotated_models],
                                },
                            )
                        )
        return runs

    if suite_type in {"camp_pairwise_cross_play", "pairwise_camp_cross_play", "camp_cross_play"}:
        role_templates = suite.get("role_templates") or []
        models = suite.get("models") or []
        repeats = _normalize_suite_repeats(suite, default_repeats)
        seed_values = suite.get("seed_values")
        if len(models) < 2:
            raise ValueError(f"camp pairwise suite '{suite_name}' requires at least two models")
        directions = suite.get("directions") or ["swap"]
        include_swap = any(str(item).strip().lower() == "swap" for item in directions)
        for left_index, evil_model in enumerate(models):
            for right_index in range(left_index + 1, len(models)):
                good_model = models[right_index]
                ordered_pairs = [(evil_model, good_model)]
                if include_swap:
                    ordered_pairs.append((good_model, evil_model))
                matchup_id = _pairwise_matchup_id(evil_model, good_model)
                for assigned_evil_model, assigned_good_model in ordered_pairs:
                    camp_assignment = f"evil:{assigned_evil_model}|good:{assigned_good_model}"
                    variant_name = f"{assigned_evil_model}_evil__vs__{assigned_good_model}_good"
                    effective_seeds = seed_values if seed_values is not None else [None for _ in range(repeats)]
                    if seed_values is None:
                        effective_seeds = [None for _ in range(repeats)]
                    for template_raw in role_templates:
                        template_path = _resolve_path(template_raw, config_path=config_path)
                        template_id = os.path.splitext(os.path.basename(template_path))[0]
                        for repeat_index, seed_value in enumerate(effective_seeds):
                            payload = _build_camp_assignment(
                                template_path=template_path,
                                evil_model=assigned_evil_model,
                                good_model=assigned_good_model,
                                seed_value=seed_value,
                            )
                            suffix = f"seed{seed_value}" if seed_value is not None else f"r{repeat_index + 1}"
                            input_name = (
                                f"{_slugify(suite_name)}__camp__{_slugify(variant_name)}__{template_id}__{suffix}.json"
                            )
                            input_path = os.path.join(plan_inputs_dir, input_name)
                            _write_generated_player_assignment(input_path, payload)
                            runs.append(
                                _build_run_descriptor(
                                    experiment_id,
                                    suite_name,
                                    "camp_pairwise_cross_play",
                                    game_number=None,
                                    repeat_index=repeat_index,
                                    player_assignment_path=input_path,
                                    role_template_path=template_path,
                                    extra={
                                        "variant_name": variant_name,
                                        "matchup_id": matchup_id,
                                        "camp_assignment": camp_assignment,
                                        "expected_play_mode": "cross_play",
                                        "model_roster": [str(assigned_evil_model), str(assigned_good_model)],
                                    },
                                )
                            )
        return runs

    if suite_type in {"player_assignment_file", "player_assignment_files", "assignment_files"}:
        player_assignments = suite.get("player_assignments") or suite.get("player_assignment")
        if isinstance(player_assignments, str):
            player_assignments = [player_assignments]
        if not isinstance(player_assignments, list) or not player_assignments:
            raise ValueError(f"assignment-file suite '{suite_name}' requires player_assignments")
        repeats = _normalize_suite_repeats(suite, default_repeats)
        seed_values = suite.get("seed_values")
        for assignment_raw in player_assignments:
            assignment_path = _resolve_path(assignment_raw, config_path=config_path)
            assignment_payload = _load_json(assignment_path)
            assignment_name = os.path.splitext(os.path.basename(assignment_path))[0]
            effective_seeds = seed_values if seed_values is not None else [None for _ in range(repeats)]
            if seed_values is None:
                # Keep explicit repeats even for deterministic/manual assignments.
                effective_seeds = [None for _ in range(repeats)]
            for repeat_index, seed_value in enumerate(effective_seeds):
                final_assignment_path = assignment_path
                if seed_value is not None:
                    overridden = _override_seed(assignment_payload, seed_value)
                    input_name = f"{_slugify(suite_name)}__{assignment_name}__seed{seed_value}.json"
                    final_assignment_path = os.path.join(plan_inputs_dir, input_name)
                    _write_generated_player_assignment(final_assignment_path, overridden)
                runs.append(
                    _build_run_descriptor(
                        experiment_id,
                        suite_name,
                        suite_type,
                        game_number=None,
                        repeat_index=repeat_index,
                        player_assignment_path=final_assignment_path,
                        role_template_path=None,
                        extra={
                            "variant_name": assignment_name,
                            "seed_value": seed_value,
                            "expected_play_mode": "auto",
                        },
                    )
                )
        return runs

    raise ValueError(f"unsupported suite type '{suite_type}'")


def build_plan(config, config_path, selected_suites=None, max_runs=None, start_game_number=None):
    experiment_id = str(config["experiment_id"])
    outputs = _default_output_roots(config)
    schedule = _default_schedule(config)
    if start_game_number is not None:
        schedule["start_game_number"] = int(start_game_number)

    plan_dir = os.path.join(outputs["eval"], "plans", experiment_id)
    inputs_dir = os.path.join(plan_dir, "inputs")
    _ensure_dir(inputs_dir)

    suites = config.get("suites") or []
    expanded_runs = []
    for suite in suites:
        suite_name = str(suite["name"])
        if selected_suites and suite_name not in selected_suites:
            continue
        expanded_runs.extend(_expand_suite_runs(config, config_path, suite, schedule, inputs_dir))

    for idx, run in enumerate(expanded_runs):
        run["game_number"] = schedule["start_game_number"] + idx
        run["run_id"] = f"{_slugify(experiment_id)}_{run['game_number']}"
        run["run_label"] = _build_run_label(run)

    if max_runs is not None:
        expanded_runs = expanded_runs[: int(max_runs)]

    plan_payload = {
        "experiment_id": experiment_id,
        "config_path": config_path,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "outputs": outputs,
        "schedule": schedule,
        "base_args": _base_args(config, config_path),
        "runs": expanded_runs,
    }

    plan_path = os.path.join(plan_dir, "plan.json")
    _ensure_dir(plan_dir)
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan_payload, f, indent=2, ensure_ascii=False)
    return plan_payload, plan_path


class StatusWriter:
    def __init__(self, path):
        self.path = path
        self._lock = Lock()
        _ensure_dir(os.path.dirname(path))

    def write(self, payload):
        record = dict(payload)
        record["timestamp"] = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _run_output_paths(plan_payload):
    outputs = plan_payload["outputs"]
    experiment_id = plan_payload["experiment_id"]
    logs_dir = os.path.join(outputs["logs"], experiment_id)
    _ensure_dir(logs_dir)
    return logs_dir


def _build_command(plan_payload, run):
    base_args = deepcopy(plan_payload["base_args"])
    logs_dir = _run_output_paths(plan_payload)

    base_args.update(
        {
            "current_game_number": run["game_number"],
            "logs_path_to": logs_dir,
            "player_assignment": run["player_assignment_path"],
            "experiment_id": plan_payload["experiment_id"],
            "eval_output_dir": plan_payload["outputs"]["eval"],
            "run_label": run.get("run_label"),
            "suite_name": run.get("suite_name"),
            "suite_type": run.get("suite_type"),
            "variant_name": run.get("variant_name"),
            "matchup_id": run.get("matchup_id"),
            "expected_play_mode": run.get("expected_play_mode"),
            "camp_assignment": run.get("camp_assignment"),
        }
    )

    if run.get("role_template_path") and not base_args.get("roles_assignment"):
        base_args["roles_assignment"] = run["role_template_path"]

    command = [sys.executable, os.path.join(PROJECT_ROOT, "run_werewolf.py")]
    command.extend(_json_arg_pairs(base_args))
    return command, logs_dir


def _run_artifact_exists(eval_root, run_id):
    run_dir = os.path.join(eval_root, "runs", run_id)
    required = [
        os.path.join(run_dir, "manifest.json"),
        os.path.join(run_dir, "trace.json"),
        os.path.join(run_dir, "metrics.json"),
    ]
    return all(os.path.exists(path) for path in required)


def _execute_run(plan_payload, run, timeout_sec, status_writer):
    command, logs_dir = _build_command(plan_payload, run)
    run_label = run.get("run_label") or str(run["game_number"])
    con_path = os.path.join(logs_dir, f"{run_label}.con")
    md_path = os.path.join(logs_dir, f"{run_label}.md")

    status_writer.write(
        {
            "event": "start",
            "run_id": run["run_id"],
            "game_number": run["game_number"],
            "suite_name": run["suite_name"],
            "player_assignment_path": run["player_assignment_path"],
            "run_label": run_label,
            "command": command,
        }
    )

    started_at = time.time()
    try:
        with open(con_path, "w", encoding="utf-8") as log_handle:
            completed = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                timeout=timeout_sec,
                check=False,
            )
        success = completed.returncode == 0 and _run_artifact_exists(plan_payload["outputs"]["eval"], run["run_id"])
        payload = {
            "event": "completed" if success else "failed",
            "run_id": run["run_id"],
            "game_number": run["game_number"],
            "suite_name": run["suite_name"],
            "returncode": completed.returncode,
            "duration_sec": round(time.time() - started_at, 3),
            "con_path": con_path,
            "md_path": md_path,
        }
        status_writer.write(payload)
        return {
            "run": run,
            "status": "completed" if success else "failed",
            "returncode": completed.returncode,
            "con_path": con_path,
            "md_path": md_path,
            "duration_sec": payload["duration_sec"],
        }
    except subprocess.TimeoutExpired:
        status_writer.write(
            {
                "event": "timeout",
                "run_id": run["run_id"],
                "game_number": run["game_number"],
                "suite_name": run["suite_name"],
                "duration_sec": round(time.time() - started_at, 3),
                "con_path": con_path,
                "md_path": md_path,
            }
        )
        return {
            "run": run,
            "status": "timeout",
            "returncode": None,
            "con_path": con_path,
            "md_path": md_path,
            "duration_sec": round(time.time() - started_at, 3),
        }


def execute_plan(plan_payload, resume=None, max_workers=None, fail_fast=None, timeout_sec=None):
    schedule = dict(plan_payload["schedule"])
    if resume is None:
        resume = schedule["resume"]
    if max_workers is None:
        max_workers = schedule["max_workers"]
    if fail_fast is None:
        fail_fast = schedule["fail_fast"]
    if timeout_sec is None:
        timeout_sec = schedule["timeout_sec"]

    status_writer = StatusWriter(
        os.path.join(plan_payload["outputs"]["eval"], "plans", plan_payload["experiment_id"], "runs.jsonl")
    )
    results = []
    pending_runs = []
    for run in plan_payload["runs"]:
        if resume and _run_artifact_exists(plan_payload["outputs"]["eval"], run["run_id"]):
            status_writer.write(
                {
                    "event": "skipped_resume",
                    "run_id": run["run_id"],
                    "game_number": run["game_number"],
                    "suite_name": run["suite_name"],
                }
            )
            results.append({"run": run, "status": "skipped_resume"})
            continue
        pending_runs.append(run)

    if max_workers <= 1:
        for run in pending_runs:
            result = _execute_run(plan_payload, run, timeout_sec, status_writer)
            results.append(result)
            if fail_fast and result["status"] != "completed":
                break
        return results

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_run = {
            executor.submit(_execute_run, plan_payload, run, timeout_sec, status_writer): run
            for run in pending_runs
        }
        for future in as_completed(future_to_run):
            result = future.result()
            results.append(result)
    return results


def aggregate_experiment(eval_root, experiment_id):
    run_artifacts = load_run_artifacts(eval_root, experiment_id=experiment_id)
    report = aggregate_run_artifacts(run_artifacts, experiment_id=experiment_id)
    save_aggregate_report(eval_root, report)
    return report


def _print_run_summary(results):
    counts = {}
    for item in results:
        status = item["status"]
        counts[status] = counts.get(status, 0) + 1
    summary = ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
    print(f"Run summary: {summary or 'no runs'}")


def main():
    parser = argparse.ArgumentParser(description="Batch experiment orchestrator for werewolf runs.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment config JSON.")
    parser.add_argument("--suite", nargs="*", default=None, help="Optional suite names to run.")
    parser.add_argument("--max-runs", type=int, default=None, help="Optional cap on expanded run count.")
    parser.add_argument("--max-workers", type=int, default=None, help="Override max parallel workers.")
    parser.add_argument("--timeout-sec", type=int, default=None, help="Override per-run timeout in seconds.")
    parser.add_argument("--start-game-number", type=int, default=None, help="Override starting game number.")
    parser.add_argument("--plan-only", action="store_true", help="Only expand and save the run plan, do not execute.")
    parser.add_argument("--resume", action="store_true", default=None, help="Skip runs whose artifacts already exist.")
    parser.add_argument("--no-resume", action="store_true", help="Force rerunning every expanded plan entry.")
    parser.add_argument("--fail-fast", action="store_true", default=None, help="Stop early on the first failure in sequential mode.")
    args = parser.parse_args()

    config_path = _resolve_path(args.config)
    config = _load_json(config_path)
    if "experiment_id" not in config:
        raise ValueError("experiment config must define 'experiment_id'")

    selected_suites = set(args.suite) if args.suite else None
    plan_payload, plan_path = build_plan(
        config=config,
        config_path=config_path,
        selected_suites=selected_suites,
        max_runs=args.max_runs,
        start_game_number=args.start_game_number,
    )
    print(f"Saved run plan to {plan_path}")
    print(f"Expanded {len(plan_payload['runs'])} runs for experiment {plan_payload['experiment_id']}")

    if args.plan_only:
        return

    resume = args.resume
    if args.no_resume:
        resume = False

    results = execute_plan(
        plan_payload,
        resume=resume,
        max_workers=args.max_workers,
        fail_fast=args.fail_fast,
        timeout_sec=args.timeout_sec,
    )
    _print_run_summary(results)

    report = aggregate_experiment(
        eval_root=plan_payload["outputs"]["eval"],
        experiment_id=plan_payload["experiment_id"],
    )
    report_dir = os.path.join(plan_payload["outputs"]["eval"], "reports", plan_payload["experiment_id"])
    print(f"Aggregated {report.run_count} runs into {report_dir}")


if __name__ == "__main__":
    main()
