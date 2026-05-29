"""Batch experiment runner that forces the `full` agent preset.

This wrapper reuses `run_experiments.py` (plan expansion, parallel execution, aggregation)
but overrides the experiment config at runtime so you can run a "full" variant without
editing your existing config JSON.

Typical usage:
  python run_experiments_full.py --config ./config/experiments/smoke_6p_three_regimes_v1.json

Notes:
- By default this appends a suffix to `experiment_id` to avoid overwriting previous outputs.
- It forces `base_args.agent_mode=full`.
"""

from __future__ import annotations

import argparse
import os
from copy import deepcopy

import run_experiments


def _normalize_suffix(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if not (text.startswith("_") or text.startswith("-")):
        return "_" + text
    return text


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch experiment orchestrator that forces agent-mode=full.",
    )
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

    parser.add_argument(
        "--experiment-id-suffix",
        type=str,
        default="full",
        help="Suffix appended to experiment_id (default: full). Use empty string to disable.",
    )
    parser.add_argument(
        "--no-experiment-id-suffix",
        action="store_true",
        help="Do not modify experiment_id; write outputs into the original experiment_id paths.",
    )

    args = parser.parse_args()

    config_path = run_experiments._resolve_path(args.config)
    config = run_experiments._load_json(config_path)
    if "experiment_id" not in config:
        raise ValueError("experiment config must define 'experiment_id'")

    patched = deepcopy(config)
    patched.setdefault("base_args", {})
    patched["base_args"]["agent_mode"] = "full"

    if not args.no_experiment_id_suffix:
        suffix = _normalize_suffix(args.experiment_id_suffix)
        if suffix:
            original_id = str(patched.get("experiment_id") or "")
            # Avoid double-suffixing common cases.
            if not (
                original_id.endswith(suffix)
                or original_id.endswith("_full")
                or original_id.endswith("-full")
            ):
                patched["experiment_id"] = original_id + suffix

    selected_suites = set(args.suite) if args.suite else None
    plan_payload, plan_path = run_experiments.build_plan(
        config=patched,
        config_path=config_path,
        selected_suites=selected_suites,
        max_runs=args.max_runs,
        start_game_number=args.start_game_number,
    )

    print(f"Saved run plan to {plan_path}")
    print(f"Expanded {len(plan_payload['runs'])} runs for experiment {plan_payload['experiment_id']}")
    print("Forced base_args.agent_mode=full")

    if args.plan_only:
        return

    resume = args.resume
    if args.no_resume:
        resume = False

    results = run_experiments.execute_plan(
        plan_payload,
        resume=resume,
        max_workers=args.max_workers,
        fail_fast=args.fail_fast,
        timeout_sec=args.timeout_sec,
    )
    run_experiments._print_run_summary(results)

    report = run_experiments.aggregate_experiment(
        eval_root=plan_payload["outputs"]["eval"],
        experiment_id=plan_payload["experiment_id"],
    )
    report_dir = os.path.join(plan_payload["outputs"]["eval"], "reports", plan_payload["experiment_id"])
    print(f"Aggregated {report.run_count} runs into {report_dir}")


if __name__ == "__main__":
    main()
