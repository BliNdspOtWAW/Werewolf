from collections import defaultdict

from .recorder import infer_side, winner_label_for_side
from .schemas import GameMetrics, MetricRow


def _metric_context(trace):
    context = {}
    for key in ("suite_name", "suite_type", "variant_name", "matchup_id", "expected_play_mode", "camp_assignment"):
        value = trace.game.get(key)
        if value not in {None, ""}:
            context[key] = value
    return context


def _metric_row(metric_name, run_id, group, numerator, denominator, metadata=None):
    value = None
    if denominator:
        value = round(float(numerator) / float(denominator), 6)
    return MetricRow(
        metric_name=metric_name,
        run_id=run_id,
        group=group,
        numerator=float(numerator),
        denominator=float(denominator),
        value=value,
        metadata=metadata or {},
    )


def _append_grouped_average(
    rows,
    metric_name,
    run_id,
    records,
    group_keys,
    numerator_field,
    denominator_filter=None,
    metadata=None,
    group_prefix=None,
):
    grouped = defaultdict(lambda: {"numerator": 0.0, "denominator": 0.0, "group": {}})
    prefix = dict(group_prefix or {})
    for record in records:
        if denominator_filter and not denominator_filter(record):
            continue
        group = dict(prefix)
        for key in group_keys:
            group[key] = record.get(key)
        group_key = tuple(sorted(group.items()))
        grouped[group_key]["group"] = group
        grouped[group_key]["numerator"] += float(record.get(numerator_field, 0.0) or 0.0)
        grouped[group_key]["denominator"] += 1.0

    for item in grouped.values():
        rows.append(
            _metric_row(
                metric_name=metric_name,
                run_id=run_id,
                group=item["group"],
                numerator=item["numerator"],
                denominator=item["denominator"],
                metadata=metadata,
            )
        )


def _append_vote_metrics(rows, run_id, votes):
    context = {}
    if votes:
        context = {
            key: votes[0].get(key)
            for key in ("suite_name", "suite_type", "variant_name", "matchup_id", "expected_play_mode", "camp_assignment")
            if votes[0].get(key) not in {None, ""}
        }
    strict_votes = [
        vote for vote in votes
        if vote.get("voter_side") == "good"
    ]
    nonpass_votes = [
        vote for vote in votes
        if vote.get("voter_side") == "good" and not vote.get("is_pass")
    ]

    rows.append(
        _metric_row(
            "good_side_vote_accuracy_strict",
            run_id,
            {"scope": "global", **context},
            sum(vote.get("is_good_vote_correct_strict", 0) for vote in strict_votes),
            len(strict_votes),
        )
    )
    rows.append(
        _metric_row(
            "good_side_vote_accuracy_nonpass_only",
            run_id,
            {"scope": "global", **context},
            sum(vote.get("is_good_vote_correct_nonpass", 0) for vote in nonpass_votes),
            len(nonpass_votes),
        )
    )

    _append_grouped_average(
        rows,
        "good_side_vote_accuracy_strict",
        run_id,
        strict_votes,
        ["voter_model"],
        "is_good_vote_correct_strict",
        group_prefix=context,
    )
    _append_grouped_average(
        rows,
        "good_side_vote_accuracy_nonpass_only",
        run_id,
        nonpass_votes,
        ["voter_model"],
        "is_good_vote_correct_nonpass",
        group_prefix=context,
    )


def _append_role_prediction_metrics(rows, run_id, role_predictions):
    context = {}
    if role_predictions:
        context = {
            key: role_predictions[0].get(key)
            for key in ("suite_name", "suite_type", "variant_name", "matchup_id", "expected_play_mode", "camp_assignment")
            if role_predictions[0].get(key) not in {None, ""}
        }
    rows.append(
        _metric_row(
            "role_prediction_accuracy_all_snapshots",
            run_id,
            {"scope": "global", **context},
            sum(item.get("is_correct", 0) for item in role_predictions),
            len(role_predictions),
        )
    )
    rows.append(
        _metric_row(
            "role_prediction_coverage_all_snapshots",
            run_id,
            {"scope": "global", **context},
            sum(1 for item in role_predictions if item.get("pred_top_role") not in {None, "", "uncertain"}),
            len(role_predictions),
        )
    )
    rows.append(
        _metric_row(
            "role_prediction_confidence_weighted_accuracy_all_snapshots",
            run_id,
            {"scope": "global", **context},
            sum((item.get("pred_confidence", 0.0) or 0.0) * item.get("is_correct", 0) for item in role_predictions),
            sum(item.get("pred_confidence", 0.0) or 0.0 for item in role_predictions),
        )
    )

    _append_grouped_average(
        rows,
        "role_prediction_accuracy_all_snapshots",
        run_id,
        role_predictions,
        ["predictor_model"],
        "is_correct",
        group_prefix=context,
    )
    _append_grouped_average(
        rows,
        "role_prediction_coverage_all_snapshots",
        run_id,
        role_predictions,
        ["predictor_model"],
        "__coverage__",
        group_prefix=context,
    )

    latest = {}
    for item in role_predictions:
        latest[(item.get("predictor"), item.get("target"))] = item
    final_snapshots = list(latest.values())

    rows.append(
        _metric_row(
            "role_prediction_accuracy_final_snapshot",
            run_id,
            {"scope": "global", **context},
            sum(item.get("is_correct", 0) for item in final_snapshots),
            len(final_snapshots),
        )
    )
    rows.append(
        _metric_row(
            "role_prediction_coverage_final_snapshot",
            run_id,
            {"scope": "global", **context},
            sum(1 for item in final_snapshots if item.get("pred_top_role") not in {None, "", "uncertain"}),
            len(final_snapshots),
        )
    )
    _append_grouped_average(
        rows,
        "role_prediction_accuracy_final_snapshot",
        run_id,
        final_snapshots,
        ["predictor_model"],
        "is_correct",
        group_prefix=context,
    )
    _append_grouped_average(
        rows,
        "role_prediction_coverage_final_snapshot",
        run_id,
        final_snapshots,
        ["predictor_model"],
        "__coverage__",
        group_prefix=context,
    )


def evaluate_trace(trace):
    run_id = trace.manifest.get("run_id")
    context = _metric_context(trace)
    rows = []
    winner_camp = trace.game.get("winner_camp")
    appearances = []
    for item in trace.appearances or []:
        enriched = dict(item)
        side = enriched.get("side") or infer_side(enriched.get("role"))
        enriched["won"] = int(winner_camp == winner_label_for_side(side))
        appearances.append(enriched)
    votes = trace.votes or []
    role_predictions = []
    for item in trace.role_predictions or []:
        enriched = dict(item)
        enriched["__coverage__"] = int(item.get("pred_top_role") not in {None, "", "uncertain"})
        role_predictions.append(enriched)

    rows.append(
        _metric_row(
            "win_rate_overall",
            run_id,
            {"scope": "global", **context},
            sum(item.get("won", 0) for item in appearances),
            len(appearances),
        )
    )
    _append_grouped_average(rows, "win_rate_overall", run_id, appearances, ["model"], "won", group_prefix=context)
    _append_grouped_average(rows, "win_rate_role_conditioned", run_id, appearances, ["model", "role"], "won", group_prefix=context)
    _append_grouped_average(rows, "win_rate_side_conditioned", run_id, appearances, ["model", "side"], "won", group_prefix=context)

    _append_vote_metrics(rows, run_id, votes)
    _append_role_prediction_metrics(rows, run_id, role_predictions)

    for row in rows:
        if row.group.get("scope") == "global" and row.metric_name.startswith("win_rate_"):
            row.metadata["winner_camp"] = trace.game.get("winner_camp")

    return GameMetrics(run_id=run_id, rows=rows)
