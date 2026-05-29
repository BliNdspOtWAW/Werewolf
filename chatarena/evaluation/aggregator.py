import json
import os
from collections import defaultdict

from .recorder import infer_side, winner_label_for_side
from .schemas import AggregateReport, GameMetrics, GameTrace, MetricRow, RunArtifact, RunManifest


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _metric_group_key(row):
    group_items = tuple(sorted((row.group or {}).items()))
    metadata_items = tuple(sorted((row.metadata or {}).items()))
    return row.metric_name, group_items, metadata_items


def load_run_artifacts(eval_output_dir, experiment_id=None):
    runs_dir = os.path.join(eval_output_dir, "runs")
    if not os.path.isdir(runs_dir):
        return []

    artifacts = []
    for run_name in sorted(os.listdir(runs_dir)):
        run_dir = os.path.join(runs_dir, run_name)
        if not os.path.isdir(run_dir):
            continue
        manifest_path = os.path.join(run_dir, "manifest.json")
        trace_path = os.path.join(run_dir, "trace.json")
        metrics_path = os.path.join(run_dir, "metrics.json")
        if not (os.path.exists(manifest_path) and os.path.exists(trace_path) and os.path.exists(metrics_path)):
            continue

        manifest_data = _load_json(manifest_path)
        if experiment_id and manifest_data.get("experiment_id") != experiment_id:
            continue

        artifacts.append(
            RunArtifact(
                manifest=RunManifest(**manifest_data),
                trace=GameTrace(**_load_json(trace_path)),
                metrics=GameMetrics(
                    run_id=_load_json(metrics_path).get("run_id"),
                    rows=[MetricRow(**row) for row in _load_json(metrics_path).get("rows", [])],
                ),
            )
        )
    return artifacts


def aggregate_run_artifacts(run_artifacts, experiment_id="default"):
    games = []
    appearances = []
    votes = []
    night_actions = []
    role_predictions = []
    grouped_metrics = defaultdict(lambda: {"numerator": 0.0, "denominator": 0.0, "row": None})

    for artifact in run_artifacts:
        games.append(dict(artifact.trace.game))
        winner_camp = artifact.trace.game.get("winner_camp")
        for item in artifact.trace.appearances or []:
            enriched = dict(item)
            side = enriched.get("side") or infer_side(enriched.get("role"))
            enriched["won"] = int(winner_camp == winner_label_for_side(side))
            appearances.append(enriched)
        votes.extend(list(artifact.trace.votes or []))
        night_actions.extend(list(artifact.trace.night_actions or []))
        role_predictions.extend(list(artifact.trace.role_predictions or []))

        for row in artifact.metrics.rows:
            key = _metric_group_key(row)
            grouped_metrics[key]["numerator"] += float(row.numerator or 0.0)
            grouped_metrics[key]["denominator"] += float(row.denominator or 0.0)
            if grouped_metrics[key]["row"] is None:
                grouped_metrics[key]["row"] = row

    aggregate_metrics = []
    for item in grouped_metrics.values():
        template = item["row"]
        numerator = item["numerator"]
        denominator = item["denominator"]
        value = round(numerator / denominator, 6) if denominator else None
        aggregate_metrics.append(
            MetricRow(
                metric_name=template.metric_name,
                group=dict(template.group or {}),
                numerator=numerator,
                denominator=denominator,
                value=value,
                run_id=None,
                metadata=dict(template.metadata or {}),
            )
        )

    aggregate_metrics.sort(key=lambda row: (row.metric_name, json.dumps(row.group, sort_keys=True)))

    return AggregateReport(
        experiment_id=experiment_id,
        run_count=len(run_artifacts),
        games=games,
        appearances=appearances,
        votes=votes,
        night_actions=night_actions,
        role_predictions=role_predictions,
        aggregate_metrics=aggregate_metrics,
    )
