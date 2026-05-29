import argparse
import csv
import json
import math
import os
import pickle
from collections import Counter, defaultdict
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - optional runtime dependency
    SentenceTransformer = None

try:
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.feature_extraction.text import TfidfVectorizer
except Exception:  # pragma: no cover - optional runtime dependency
    AgglomerativeClustering = None
    PCA = None
    silhouette_score = None
    TfidfVectorizer = None


def _normalize_obj(value: Any) -> Any:
    if is_dataclass(value):
        return {k: _normalize_obj(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): _normalize_obj(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_obj(v) for v in value]
    if hasattr(value, "__dict__") and not isinstance(value, (str, bytes, int, float, bool, type(None))):
        return {str(k): _normalize_obj(v) for k, v in vars(value).items()}
    return value


def _load_memory_items(memory_root: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for path in sorted(memory_root.rglob("policy_memory.pkl")):
        # Skip manual backups and validation scratch stores.
        if "before_" in path.name:
            continue
        if "tmp" in {part.lower() for part in path.parts[-4:]}:
            continue
        try:
            with path.open("rb") as f:
                items = pickle.load(f)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[warn] failed to load {path}: {exc}")
            continue
        for idx, item in enumerate(items or []):
            payload = _normalize_obj(item)
            payload["_source_file"] = str(path)
            payload["_source_run"] = path.parent.name
            payload["_source_index"] = idx
            records.append(payload)
    return records


def _compact_json(value: Any, max_chars: int = 900) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _top_role_belief_lines(role_beliefs: Dict[str, Any], limit: int = 6) -> List[str]:
    scored: List[Tuple[float, str]] = []
    for player, belief in (role_beliefs or {}).items():
        if not isinstance(belief, dict):
            continue
        confidence = belief.get("confidence")
        try:
            confidence_value = float(confidence) if confidence is not None else 0.0
        except Exception:
            confidence_value = 0.0
        top_role = belief.get("top_role") or belief.get("most_likely_role") or ""
        status = belief.get("status") or ""
        scored.append((confidence_value, f"{player}: top_role={top_role}; status={status}; confidence={confidence_value:.3f}"))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [line for _, line in scored[:limit]]


def _behavior_lines(behavior_beliefs: Dict[str, Any], limit: int = 6) -> List[str]:
    lines: List[str] = []
    for player, belief in list((behavior_beliefs or {}).items())[:limit]:
        if not isinstance(belief, dict):
            continue
        goal = belief.get("goal") or ""
        pattern = belief.get("pattern") or ""
        nxt = belief.get("next") or ""
        lines.append(f"{player}: goal={goal}; pattern={pattern}; next={nxt}")
    return lines


def _graph_gap_lines(graph_gaps: List[Dict[str, Any]], limit: int = 5) -> List[str]:
    lines: List[str] = []
    for gap in list(graph_gaps or [])[:limit]:
        if not isinstance(gap, dict):
            continue
        gap_id = gap.get("gap_id") or gap.get("id") or ""
        summary = gap.get("summary") or gap.get("gap_information") or gap.get("description") or ""
        lines.append(f"{gap_id}: {summary}")
    return lines


def _event_feature_lines(event_summary: Dict[str, Any]) -> List[str]:
    facts = event_summary.get("facts") or {}
    public_night_results = facts.get("public_night_results") or []
    claims = facts.get("claims") or []
    check_claims = facts.get("check_claims") or []
    deaths = facts.get("deaths") or []
    vote_records = facts.get("vote_records") or []
    accusations = facts.get("accusations") or []
    role_discussions = facts.get("role_discussions") or []
    relation_edges = event_summary.get("relation_edges") or []

    lines: List[str] = []
    if public_night_results:
        result = public_night_results[0].get("result") or "unknown"
        lines.append(f"night_result={result}")
    lines.append(
        "counts:"
        f" claims={len(claims)}"
        f" checks={len(check_claims)}"
        f" deaths={len(deaths)}"
        f" votes={len(vote_records)}"
        f" accusations={len(accusations)}"
        f" role_talk={len(role_discussions)}"
        f" rel_edges={len(relation_edges)}"
    )

    claim_players = sorted({c.get("actor") for c in claims if isinstance(c, dict) and c.get("actor")})
    if claim_players:
        lines.append("claim_players=" + ",".join(claim_players[:4]))

    check_targets = []
    for claim in check_claims[:4]:
        if not isinstance(claim, dict):
            continue
        actor = claim.get("actor") or "?"
        target = claim.get("target") or "?"
        result = claim.get("result") or "?"
        check_targets.append(f"{actor}->{target}:{result}")
    if check_targets:
        lines.append("checks=" + " | ".join(check_targets))

    death_targets = [d.get("target") for d in deaths if isinstance(d, dict) and d.get("target")]
    if death_targets:
        lines.append("deaths=" + ",".join(death_targets[:4]))
    return lines


def _role_belief_feature_lines(role_beliefs: Dict[str, Any]) -> List[str]:
    role_counts: Counter = Counter()
    confident_lines: List[Tuple[float, str]] = []
    wolf_lines: List[Tuple[float, str]] = []

    for player, belief in (role_beliefs or {}).items():
        if not isinstance(belief, dict):
            continue
        top_role = belief.get("top_role") or belief.get("most_likely_role") or "uncertain"
        try:
            confidence = float(belief.get("confidence") or 0.0)
        except Exception:
            confidence = 0.0
        role_counts[top_role] += 1
        if top_role != "uncertain":
            confident_lines.append((confidence, f"{player}:{top_role}:{confidence:.2f}"))
        if top_role == "werewolf":
            wolf_lines.append((confidence, f"{player}:{confidence:.2f}"))

    lines: List[str] = []
    if role_counts:
        ordered = sorted(role_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        lines.append("role_count_top=" + ", ".join(f"{role}={count}" for role, count in ordered[:5]))
    confident_lines.sort(key=lambda x: x[0], reverse=True)
    if confident_lines:
        lines.append("top_non_uncertain=" + " | ".join(line for _, line in confident_lines[:4]))
    wolf_lines.sort(key=lambda x: x[0], reverse=True)
    if wolf_lines:
        lines.append("wolf_suspects=" + " | ".join(line for _, line in wolf_lines[:4]))
    return lines


def _behavior_feature_lines(behavior_beliefs: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    for player, belief in (behavior_beliefs or {}).items():
        if not isinstance(belief, dict):
            continue
        goal = (belief.get("goal") or "").strip()
        pattern = (belief.get("pattern") or "").strip()
        nxt = (belief.get("next") or "").strip()
        if not any([goal, pattern, nxt]):
            continue
        compact = []
        if goal:
            compact.append(f"goal={goal}")
        if pattern:
            compact.append(f"pattern={pattern}")
        if nxt:
            compact.append(f"next={nxt}")
        lines.append(f"{player}:" + "; ".join(compact))
    return lines[:5]


def _graph_feature_lines(graph_summary: Dict[str, Any], graph_gaps: List[Dict[str, Any]]) -> List[str]:
    top_node_gaps = graph_summary.get("top_node_gaps") or []
    top_edge_gaps = graph_summary.get("top_edge_gaps") or []
    top_local_conflicts = graph_summary.get("top_local_conflicts") or []
    event_stats = graph_summary.get("event_stats") or {}
    event_type_counts = event_stats.get("event_type_counts") or {}

    gap_kind_counts: Counter = Counter()
    gap_focus: List[str] = []
    for gap in graph_gaps or []:
        if not isinstance(gap, dict):
            continue
        gap_id = str(gap.get("gap_id") or gap.get("id") or "")
        if gap_id.startswith("node_gap_"):
            gap_kind_counts["node"] += 1
        elif gap_id.startswith("edge_gap_"):
            gap_kind_counts["edge"] += 1
        elif gap_id.startswith("local_conflict_"):
            gap_kind_counts["local"] += 1
        if gap_id:
            gap_focus.append(gap_id)

    lines: List[str] = []
    lines.append(
        "summary:"
        f" graph_events={event_stats.get('event_count', 0)}"
        f" node_gaps={len(top_node_gaps)}"
        f" edge_gaps={len(top_edge_gaps)}"
        f" local_conflicts={len(top_local_conflicts)}"
    )
    if event_type_counts:
        ordered = sorted(event_type_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        lines.append("graph_event_types=" + ", ".join(f"{k}={v}" for k, v in ordered[:5]))
    if top_node_gaps:
        lines.append(
            "top_nodes="
            + " | ".join(f"{g.get('player')}:{float(g.get('score') or 0.0):.2f}" for g in top_node_gaps[:4] if g.get("player"))
        )
    if top_edge_gaps:
        edge_parts = []
        for g in top_edge_gaps[:4]:
            edge = g.get("edge") or []
            if isinstance(edge, list) and len(edge) == 2:
                edge_parts.append(f"{edge[0]}-{edge[1]}:{float(g.get('score') or 0.0):.2f}")
        if edge_parts:
            lines.append("top_edges=" + " | ".join(edge_parts))
    if gap_kind_counts:
        lines.append("gap_kinds=" + ", ".join(f"{k}={v}" for k, v in sorted(gap_kind_counts.items())))
    if gap_focus:
        lines.append("gap_focus=" + " | ".join(gap_focus[:5]))
    return lines


def _build_context_text(item: Dict[str, Any], context_mode: str = "stage_plus") -> str:
    before = item.get("context_before") or {}
    belief_state = before.get("belief_state") or {}
    event_summary = belief_state.get("event_summary") or {}
    role_beliefs = belief_state.get("role_beliefs") or {}
    behavior_beliefs = belief_state.get("behavior_beliefs") or {}
    rule_adjustments = belief_state.get("rule_adjustments") or []
    graph_summary = before.get("graph_summary") or {}
    graph_gaps = before.get("graph_gaps") or []

    parts = []
    if context_mode != "belief_graph_only":
        parts.extend(
            [
                f"[TURN] {item.get('turn')}",
                f"[PHASE] {item.get('phase')}",
                f"[SELF_ROLE] {item.get('self_role')}",
                f"[ALIVE_COUNT] {len(item.get('alive_players') or [])}",
            ]
        )

    parts.extend(
        [
            "[EVENT_FEATURES]",
            "\n".join(_event_feature_lines(event_summary)) or "(none)",
            "[ROLE_FEATURES]",
            "\n".join(_role_belief_feature_lines(role_beliefs)) or "(none)",
            "[BEHAVIOR_FEATURES]",
            "\n".join(_behavior_feature_lines(behavior_beliefs)) or "(none)",
            "[RULE_FEATURES]",
            _compact_json(rule_adjustments, max_chars=240),
            "[GRAPH_FEATURES]",
            "\n".join(_graph_feature_lines(graph_summary, graph_gaps)) or "(none)",
        ]
    )
    return "\n".join(parts).strip()


def _build_strategy_text(item: Dict[str, Any]) -> str:
    probe = item.get("probe_intent") or {}
    parts = [
        f"[TYPE] {probe.get('strategy_type', '')}",
        f"[GOAL] {probe.get('probe_goal', '')}",
        f"[RATIONALE] {probe.get('private_rationale', '')}",
        f"[UTTERANCE] {probe.get('public_utterance', item.get('utterance', ''))}",
    ]
    return "\n".join(parts).strip()


def _build_feature_rows(
    items: List[Dict[str, Any]], context_mode: str = "stage_plus"
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    context_rows: List[Dict[str, Any]] = []
    strategy_rows: List[Dict[str, Any]] = []
    for item in items:
        probe = item.get("probe_intent") or {}
        before = item.get("context_before") or {}
        belief_state = before.get("belief_state") or {}
        graph_gaps = before.get("graph_gaps") or []
        graph_summary = before.get("graph_summary") or {}
        result = item.get("result") or {}
        if probe and probe.get("public_utterance") and probe.get("private_rationale"):
            strategy_rows.append(
                {
                    "memory_id": item.get("memory_id"),
                    "run": item.get("_source_run"),
                    "turn": item.get("turn"),
                    "phase": item.get("phase"),
                    "self_role": item.get("self_role"),
                    "strategy_type": probe.get("strategy_type", ""),
                    "strategy_id": probe.get("strategy_id", ""),
                    "probe_goal": probe.get("probe_goal", ""),
                    "public_utterance": probe.get("public_utterance", ""),
                    "private_rationale": probe.get("private_rationale", ""),
                    "target_players": probe.get("target_players", []),
                    "cluster_text": _build_strategy_text(item),
                }
            )

        if belief_state or graph_summary or graph_gaps:
            context_rows.append(
                {
                    "memory_id": item.get("memory_id"),
                    "run": item.get("_source_run"),
                    "turn": item.get("turn"),
                    "phase": item.get("phase"),
                    "self_role": item.get("self_role"),
                    "alive_count": len(item.get("alive_players") or []),
                    "graph_gap_count": len(graph_gaps),
                    "all_true_roles_count": len(result.get("all_player_true_roles") or []),
                    "cluster_text": _build_context_text(item, context_mode=context_mode),
                }
            )
    return context_rows, strategy_rows


def _embed_texts(texts: List[str], model_name: str) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    if SentenceTransformer is not None:
        try:
            model = SentenceTransformer(model_name, local_files_only=True)
            vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
            return np.asarray(vectors, dtype=np.float32)
        except Exception as exc:
            print(f"[warn] sentence-transformers local load failed, fallback to tf-idf: {exc}")
    if TfidfVectorizer is None:
        raise RuntimeError("Neither sentence-transformers nor sklearn TF-IDF is available in the current environment.")
    vectorizer = TfidfVectorizer(max_features=2048, ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(texts)
    return np.asarray(matrix.toarray(), dtype=np.float32)


def _estimate_best_k(vectors: np.ndarray, max_k: int = 8) -> int:
    n = len(vectors)
    if n <= 2 or AgglomerativeClustering is None or silhouette_score is None:
        return 1 if n <= 1 else 2
    upper = min(max_k, n - 1)
    best_k = 2
    best_score = -1.0
    for k in range(2, upper + 1):
        try:
            labels = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(vectors)
            if len(set(labels)) < 2:
                continue
            score = float(silhouette_score(vectors, labels, metric="cosine"))
        except Exception:
            continue
        if score > best_score:
            best_score = score
            best_k = k
    return best_k


def _cluster_vectors(vectors: np.ndarray, max_k: int = 8) -> np.ndarray:
    n = len(vectors)
    if n == 0:
        return np.zeros((0,), dtype=int)
    if n == 1 or AgglomerativeClustering is None:
        return np.zeros((n,), dtype=int)
    k = _estimate_best_k(vectors, max_k=max_k)
    if k <= 1:
        return np.zeros((n,), dtype=int)
    return AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(vectors)


def _project_vectors(vectors: np.ndarray) -> np.ndarray:
    if len(vectors) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if len(vectors) == 1:
        return np.zeros((1, 2), dtype=np.float32)
    if PCA is None:
        padded = np.zeros((len(vectors), 2), dtype=np.float32)
        width = min(2, vectors.shape[1])
        padded[:, :width] = vectors[:, :width]
        return padded
    n_components = 2 if vectors.shape[1] >= 2 else 1
    projected = PCA(n_components=n_components).fit_transform(vectors)
    if projected.shape[1] == 1:
        projected = np.concatenate([projected, np.zeros((len(vectors), 1), dtype=projected.dtype)], axis=1)
    return projected[:, :2]


def _write_json(path: Path, payload: Any):
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: List[Dict[str, Any]]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _representative_examples(rows: List[Dict[str, Any]], vectors: np.ndarray, labels: np.ndarray, text_key: str) -> Dict[str, Any]:
    output: Dict[str, Any] = {}
    if len(rows) == 0:
        return output
    for cluster_id in sorted(set(int(v) for v in labels.tolist())):
        indices = [idx for idx, lab in enumerate(labels.tolist()) if int(lab) == cluster_id]
        cluster_vectors = vectors[indices]
        centroid = cluster_vectors.mean(axis=0)
        scored: List[Tuple[float, int]] = []
        for idx in indices:
            vec = vectors[idx]
            score = float(np.dot(vec, centroid) / (np.linalg.norm(vec) * np.linalg.norm(centroid) + 1e-8))
            scored.append((score, idx))
        scored.sort(reverse=True)
        examples = []
        for _, idx in scored[:5]:
            row = rows[idx]
            examples.append(
                {
                    "memory_id": row.get("memory_id"),
                    "run": row.get("run"),
                    "turn": row.get("turn"),
                    "phase": row.get("phase"),
                    "strategy_type": row.get("strategy_type", ""),
                    "text": row.get(text_key, "")[:1200],
                }
            )
        output[str(cluster_id)] = examples
    return output


def _cluster_summary(rows: List[Dict[str, Any]], labels: np.ndarray, label_name: str) -> List[Dict[str, Any]]:
    summary: List[Dict[str, Any]] = []
    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row, label in zip(rows, labels.tolist()):
        grouped[int(label)].append(row)
    for cluster_id, cluster_rows in sorted(grouped.items(), key=lambda item: item[0]):
        strategy_counter = Counter(str(row.get("strategy_type", "")).strip() for row in cluster_rows if row.get("strategy_type"))
        summary.append(
            {
                label_name: cluster_id,
                "size": len(cluster_rows),
                "runs": sorted({row.get("run") for row in cluster_rows}),
                "top_strategy_types": strategy_counter.most_common(5),
                "turn_distribution": Counter(int(row.get("turn") or 0) for row in cluster_rows),
                "phase_distribution": Counter(str(row.get("phase") or "") for row in cluster_rows),
            }
        )
    return summary


def _attach_cluster_outputs(rows: List[Dict[str, Any]], vectors: np.ndarray, labels: np.ndarray, projection: np.ndarray, prefix: str) -> List[Dict[str, Any]]:
    enriched: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        enriched.append(
            {
                **row,
                f"{prefix}_cluster": int(labels[idx]) if len(labels) else 0,
                f"{prefix}_x": float(projection[idx, 0]) if len(projection) else 0.0,
                f"{prefix}_y": float(projection[idx, 1]) if len(projection) else 0.0,
            }
        )
    return enriched


def parse_args():
    parser = argparse.ArgumentParser(description="Cluster policy memory into context and strategy views.")
    parser.add_argument(
        "--memory-root",
        type=str,
        default="./memory/policy/experiments/memory_exp",
        help="Root directory containing per-run policy_memory.pkl files.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./tmp/cluster_memory_context_and_strategy",
        help="Where to write normalized rows, embeddings, and clustering summaries.",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="multi-qa-mpnet-base-cos-v1",
        help="SentenceTransformer model name used for both context and strategy text embedding.",
    )
    parser.add_argument(
        "--min-complete-roles",
        type=int,
        default=1,
        help="Only keep samples whose all_player_true_roles length is at least this value.",
    )
    parser.add_argument(
        "--context-mode",
        type=str,
        choices=["stage_plus", "belief_graph_only"],
        default="stage_plus",
        help="How to build context text. 'stage_plus' keeps turn/phase/self_role/alive_count; 'belief_graph_only' removes them.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    memory_root = Path(args.memory_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_items = _load_memory_items(memory_root)
    usable_items = []
    for item in all_items:
        result = item.get("result") or {}
        if len(result.get("all_player_true_roles") or []) < args.min_complete_roles:
            continue
        usable_items.append(item)

    context_rows, strategy_rows = _build_feature_rows(usable_items, context_mode=args.context_mode)
    if not context_rows and not strategy_rows:
        raise RuntimeError("No usable memory rows found after filtering.")

    context_texts = [row["cluster_text"] for row in context_rows]
    strategy_texts = [row["cluster_text"] for row in strategy_rows]

    context_vectors = _embed_texts(context_texts, args.embedding_model) if context_rows else np.zeros((0, 0), dtype=np.float32)
    strategy_vectors = _embed_texts(strategy_texts, args.embedding_model) if strategy_rows else np.zeros((0, 0), dtype=np.float32)

    context_labels = _cluster_vectors(context_vectors)
    strategy_labels = _cluster_vectors(strategy_vectors)
    context_proj = _project_vectors(context_vectors)
    strategy_proj = _project_vectors(strategy_vectors)

    enriched_context_rows = _attach_cluster_outputs(context_rows, context_vectors, context_labels, context_proj, "context")
    enriched_strategy_rows = _attach_cluster_outputs(strategy_rows, strategy_vectors, strategy_labels, strategy_proj, "strategy")

    _write_jsonl(output_dir / "context_rows.jsonl", enriched_context_rows)
    _write_jsonl(output_dir / "strategy_rows.jsonl", enriched_strategy_rows)
    _write_csv(output_dir / "context_rows.csv", enriched_context_rows)
    _write_csv(output_dir / "strategy_rows.csv", enriched_strategy_rows)
    np.save(output_dir / "context_embeddings.npy", context_vectors)
    np.save(output_dir / "strategy_embeddings.npy", strategy_vectors)

    context_summary = _cluster_summary(enriched_context_rows, context_labels, "context_cluster")
    strategy_summary = _cluster_summary(enriched_strategy_rows, strategy_labels, "strategy_cluster")
    context_examples = _representative_examples(enriched_context_rows, context_vectors, context_labels, "cluster_text")
    strategy_examples = _representative_examples(enriched_strategy_rows, strategy_vectors, strategy_labels, "cluster_text")

    heatmap_counter: Dict[Tuple[int, int], int] = Counter()
    strategy_by_memory = {row["memory_id"]: row for row in enriched_strategy_rows}
    context_by_memory = {row["memory_id"]: row for row in enriched_context_rows}
    for memory_id in sorted(set(strategy_by_memory).intersection(context_by_memory)):
        heatmap_counter[
            (
                int(context_by_memory[memory_id]["context_cluster"]),
                int(strategy_by_memory[memory_id]["strategy_cluster"]),
            )
        ] += 1

    heatmap_rows = [
        {"context_cluster": ctx, "strategy_cluster": strat, "count": count}
        for (ctx, strat), count in sorted(heatmap_counter.items())
    ]

    summary = {
        "memory_root": str(memory_root),
        "context_mode": args.context_mode,
        "loaded_items": len(all_items),
        "usable_items": len(usable_items),
        "context_rows": len(context_rows),
        "strategy_rows": len(strategy_rows),
        "context_cluster_count": len(set(context_labels.tolist())) if len(context_labels) else 0,
        "strategy_cluster_count": len(set(strategy_labels.tolist())) if len(strategy_labels) else 0,
        "context_clusters": context_summary,
        "strategy_clusters": strategy_summary,
        "context_strategy_heatmap": heatmap_rows,
    }
    _write_json(output_dir / "cluster_summary.json", summary)
    _write_json(output_dir / "context_representative_examples.json", context_examples)
    _write_json(output_dir / "strategy_representative_examples.json", strategy_examples)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved context rows to: {output_dir / 'context_rows.jsonl'}")
    print(f"Saved strategy rows to: {output_dir / 'strategy_rows.jsonl'}")
    print(f"Saved summary to: {output_dir / 'cluster_summary.json'}")


if __name__ == "__main__":
    main()
