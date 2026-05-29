import argparse
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape


PALETTE = [
    "#4C78A8",
    "#F58518",
    "#E45756",
    "#72B7B2",
    "#54A24B",
    "#EECA3B",
    "#B279A2",
    "#FF9DA6",
    "#9D755D",
    "#BAB0AC",
]


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _scale(values, lo, hi):
    vmin = min(values)
    vmax = max(values)
    if math.isclose(vmin, vmax):
        return [0.5 * (lo + hi) for _ in values]
    span = vmax - vmin
    return [lo + (v - vmin) * (hi - lo) / span for v in values]


def render_scatter_svg(rows, x_key, y_key, cluster_key, title, out_path: Path, label_key=None):
    width = 1100
    height = 760
    margin_left = 80
    margin_right = 260
    margin_top = 60
    margin_bottom = 80
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    xs = [row[x_key] for row in rows]
    ys = [row[y_key] for row in rows]
    sx = _scale(xs, margin_left, margin_left + plot_w)
    sy = _scale(ys, margin_top + plot_h, margin_top)

    clusters = sorted({row[cluster_key] for row in rows})
    color_map = {cluster: PALETTE[i % len(PALETTE)] for i, cluster in enumerate(clusters)}

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-size="24" font-family="Arial">{escape(title)}</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{margin_left + plot_w}" y2="{margin_top + plot_h}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#333" stroke-width="1.5"/>',
    ]

    for i, row in enumerate(rows):
        cx = sx[i]
        cy = sy[i]
        color = color_map[row[cluster_key]]
        parts.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="6" fill="{color}" fill-opacity="0.85"/>')
        label = row.get(label_key) if label_key else row.get("memory_id", "")
        if label:
            short = str(label)
            if len(short) > 24:
                short = short[:24] + "..."
            parts.append(
                f'<text x="{cx + 8:.2f}" y="{cy - 8:.2f}" font-size="11" font-family="Arial" fill="#222">{escape(short)}</text>'
            )

    legend_x = margin_left + plot_w + 20
    legend_y = margin_top + 10
    parts.append(f'<text x="{legend_x}" y="{legend_y}" font-size="16" font-family="Arial">Legend</text>')
    for i, cluster in enumerate(clusters):
        y = legend_y + 28 + i * 24
        color = color_map[cluster]
        parts.append(f'<rect x="{legend_x}" y="{y-10}" width="14" height="14" fill="{color}"/>')
        parts.append(
            f'<text x="{legend_x + 22}" y="{y+2}" font-size="13" font-family="Arial">{escape(f"{cluster_key}={cluster}")}</text>'
        )

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def render_bar_svg(summary_items, key_name, size_name, title, out_path: Path):
    width = 900
    height = 520
    margin_left = 70
    margin_right = 40
    margin_top = 60
    margin_bottom = 70
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    labels = [str(item[key_name]) for item in summary_items]
    sizes = [int(item[size_name]) for item in summary_items]
    ymax = max(sizes) if sizes else 1
    bar_w = plot_w / max(len(sizes), 1) * 0.65
    gap = plot_w / max(len(sizes), 1)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-size="24" font-family="Arial">{escape(title)}</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{margin_left + plot_w}" y2="{margin_top + plot_h}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#333" stroke-width="1.5"/>',
    ]

    for i, (label, size) in enumerate(zip(labels, sizes)):
        x = margin_left + i * gap + (gap - bar_w) / 2
        h = 0 if ymax == 0 else plot_h * size / ymax
        y = margin_top + plot_h - h
        color = PALETTE[i % len(PALETTE)]
        parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{h:.2f}" fill="{color}"/>')
        parts.append(
            f'<text x="{x + bar_w/2:.2f}" y="{y - 8:.2f}" text-anchor="middle" font-size="12" font-family="Arial">{size}</text>'
        )
        parts.append(
            f'<text x="{x + bar_w/2:.2f}" y="{margin_top + plot_h + 22:.2f}" text-anchor="middle" font-size="12" font-family="Arial">{escape(label)}</text>'
        )

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cluster-dir", default="tmp/cluster_memory_context_and_strategy")
    args = parser.parse_args()

    cluster_dir = Path(args.cluster_dir)
    context_rows = load_jsonl(cluster_dir / "context_rows.jsonl")
    strategy_rows = load_jsonl(cluster_dir / "strategy_rows.jsonl")
    with (cluster_dir / "cluster_summary.json").open("r", encoding="utf-8") as f:
        summary = json.load(f)

    render_scatter_svg(
        context_rows,
        x_key="context_x",
        y_key="context_y",
        cluster_key="context_cluster",
        title="Context Clusters",
        out_path=cluster_dir / "context_clusters.svg",
        label_key="run",
    )
    render_scatter_svg(
        strategy_rows,
        x_key="strategy_x",
        y_key="strategy_y",
        cluster_key="strategy_cluster",
        title="Strategy Clusters",
        out_path=cluster_dir / "strategy_clusters.svg",
        label_key="strategy_type",
    )
    render_bar_svg(
        summary["context_clusters"],
        key_name="context_cluster",
        size_name="size",
        title="Context Cluster Sizes",
        out_path=cluster_dir / "context_cluster_sizes.svg",
    )
    render_bar_svg(
        summary["strategy_clusters"],
        key_name="strategy_cluster",
        size_name="size",
        title="Strategy Cluster Sizes",
        out_path=cluster_dir / "strategy_cluster_sizes.svg",
    )

    print("Saved plots to:")
    print(cluster_dir / "context_clusters.svg")
    print(cluster_dir / "strategy_clusters.svg")
    print(cluster_dir / "context_cluster_sizes.svg")
    print(cluster_dir / "strategy_cluster_sizes.svg")


if __name__ == "__main__":
    main()
