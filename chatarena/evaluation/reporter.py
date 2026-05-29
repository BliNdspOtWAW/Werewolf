import csv
import json
import os

from .schemas import to_serializable


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def _write_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_serializable(payload), f, indent=2, ensure_ascii=False)


def _write_csv(path, rows):
    rows = list(rows or [])
    if not rows:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("")
        return

    columns = []
    for row in rows:
        for key in row.keys():
            if key not in columns:
                columns.append(key)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            normalized = {}
            for key in columns:
                value = row.get(key)
                if isinstance(value, (dict, list)):
                    normalized[key] = json.dumps(value, ensure_ascii=False, sort_keys=True)
                else:
                    normalized[key] = value
            writer.writerow(normalized)


def save_run_artifacts(eval_output_dir, artifact):
    run_dir = os.path.join(eval_output_dir, "runs", artifact.manifest.run_id)
    _ensure_dir(run_dir)
    _write_json(os.path.join(run_dir, "manifest.json"), artifact.manifest)
    _write_json(os.path.join(run_dir, "trace.json"), artifact.trace)
    _write_json(os.path.join(run_dir, "metrics.json"), artifact.metrics)


def save_aggregate_report(eval_output_dir, report):
    report_dir = os.path.join(eval_output_dir, "reports", report.experiment_id)
    tables_dir = os.path.join(report_dir, "tables")
    _ensure_dir(tables_dir)

    _write_json(os.path.join(report_dir, "summary.json"), report)
    _write_csv(os.path.join(tables_dir, "games.csv"), report.games)
    _write_csv(os.path.join(tables_dir, "appearances.csv"), report.appearances)
    _write_csv(os.path.join(tables_dir, "votes.csv"), report.votes)
    _write_csv(os.path.join(tables_dir, "night_actions.csv"), report.night_actions)
    _write_csv(os.path.join(tables_dir, "role_predictions.csv"), report.role_predictions)
    _write_csv(
        os.path.join(tables_dir, "aggregate_metrics.csv"),
        [to_serializable(row) for row in report.aggregate_metrics],
    )
