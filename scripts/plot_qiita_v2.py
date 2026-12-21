"""Render Qiita v2 charts from the archived aggregate metrics."""

import argparse
from pathlib import Path

from src.common import read_json
from src.figures import plt, publication_font
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results/runs/zenodo-v2-full/metrics"
IMAGES = ROOT / "article/images"
INPUT_LABELS = {
    "url": "URL",
    "image": "画像",
    "both": "URL＋画像",
    "criteria": "URL＋画像\n＋判断基準",
}
MODEL_COLORS = ("#236780", "#854775")
THINKING_COLORS = ("#236780", "#a44e19")
OUTCOMES = (
    ("phishing", "フィッシング判定", "#a44438", "white"),
    ("legitimate", "正規判定", "#236780", "white"),
    ("uncertain", "保留", "#e9bb62", "#212934"),
    ("format_error", "形式エラー", "#bab8c2", "#212934"),
)
RATE_PANELS = (
    ("検出率（フィッシング350件）", "recall"),
    ("誤検知率（正規350件・0～5%に拡大）", "fpr"),
)
CLASS_SIZE = 350
INK = "#202b38"
GRID = "#dce2e9"


def save_figure(fig, output, filename):
    fig.savefig(output / filename, dpi=200, facecolor="white", transparent=False)
    plt.close(fig)


def figure_heading(fig, title, handles, legend_size, header_height):
    height = fig.get_figheight()
    fig.text(.5, 1 - .10 / height, title, ha="center", va="top", fontsize=18, fontweight="bold")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1 - .43 / height),
               ncols=2, frameon=False, fontsize=legend_size, borderaxespad=0)
    fig.get_layout_engine().set(rect=(.012, .006, .976, .994 - header_height / height))


def grouped_bars(ax, labels, series, fmt):
    positions = range(len(labels))
    spacing = min(.30, .82 / len(series))
    center = (len(series) - 1) / 2
    for index, (values, color) in enumerate(series):
        bars = ax.barh([pos + (index - center) * spacing for pos in positions],
                       values, height=spacing * .83, color=color)
        ax.bar_label(bars, labels=[format(value, fmt) for value in values],
                     padding=5, fontsize=13, color=color)
    ax.set(yticks=list(positions), yticklabels=labels)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)


def comparison_figure(output, filename, title, conditions, groups, colors, panels):
    fig, axes = plt.subplots(len(panels), 1, figsize=(6.4, 1.1 + 2.65 * len(panels)),
                             layout="constrained")
    for ax, (heading, metric) in zip(axes, panels, strict=True):
        seconds = metric == "median_seconds"
        series = []
        for (_, measures), color in zip(groups, colors, strict=True):
            values = [
                measures[condition][metric] if seconds else measures[condition]["all"][metric]
                for condition in conditions
            ]
            series.append((values, color))
        grouped_bars(ax, [INPUT_LABELS[c] for c in conditions], series, ".2f" if seconds else ".1%")
        ax.set_title(heading, loc="left", fontsize=16, pad=8)
        if seconds:
            ax.set(xlim=(0, 20), xticks=range(0, 21, 5), xlabel="秒")
        else:
            if metric == "fpr":
                ax.set(xlim=(0, .05), xticks=[i / 100 for i in range(6)])
            else:
                ax.set(xlim=(0, 1), xticks=[0, .25, .5, .75, 1])
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    handles = [Patch(facecolor=color, label=name)
               for (name, _), color in zip(groups, colors, strict=True)]
    figure_heading(fig, title, handles, legend_size=15, header_height=.90)
    save_figure(fig, output, filename)


def stacked_counts(ax, rows, row_labels, outcomes, title):
    if any(sum(row[key] for key, *_ in outcomes) != CLASS_SIZE for row in rows):
        raise ValueError("Expected 350 pages per class in every bar")
    positions = list(range(len(rows)))
    left = [0] * len(rows)
    for key, _, color, text_color in outcomes:
        counts = [row[key] for row in rows]
        bars = ax.barh(positions, counts, left=left, height=.53, color=color)
        labels = [str(count) if count >= 22 else "" for count in counts]
        ax.bar_label(bars, labels=labels, label_type="center", fontsize=14, color=text_color)
        left = [start + count for start, count in zip(left, counts, strict=True)]
    ax.set_title(title, loc="left", fontsize=16, pad=8)
    ax.set(yticks=positions, yticklabels=row_labels, xlim=(0, CLASS_SIZE),
           xticks=[0, 100, 200, 300, CLASS_SIZE])
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)


def outcome_figure(output, filename, title, by_class, row_labels, outcomes, height):
    fig, axes = plt.subplots(2, 1, figsize=(6.4, height), sharex=True, layout="constrained")
    for ax, truth, label in zip(axes, ("phishing", "legitimate"),
                                ("フィッシング350件", "正規350件"), strict=True):
        stacked_counts(ax, by_class[truth], row_labels, outcomes, label)
    axes[-1].set_xlabel("ページ数（件）")
    handles = [Patch(facecolor=color, label=label) for _, label, color, _ in outcomes]
    figure_heading(fig, title, handles, legend_size=13, header_height=1.12)
    save_figure(fig, output, filename)


def choice_outcomes(output, three_way, binary):
    by_class = {label: [run["matrix"][label] for run in (three_way, binary)]
                for label in ("phishing", "legitimate")}
    outcome_figure(output, "qiita-v2-three-vs-binary.png", "27B・思考オフ・URL＋画像＋判断基準",
                   by_class, ("三択", "二択"), OUTCOMES, height=5.8)


def confidence_outcomes(output, stats):
    thresholds = (0, 80, 90, 95)
    rows = {row["threshold"]: row for row in stats["rows"]}
    if stats["n"] != 2 * CLASS_SIZE:
        raise ValueError("Expected 700 pages in confidence-threshold data")
    by_class = {"phishing": [], "legitimate": []}
    for threshold in thresholds:
        row = rows[threshold]
        tp, fp, fn = (row[key] for key in ("true_positive", "false_positive", "false_negative"))
        tn = row["decided"] - tp - fn - fp
        phishing_review = CLASS_SIZE - tp - fn
        legitimate_review = CLASS_SIZE - fp - tn
        if min(tn, phishing_review, legitimate_review) < 0 or phishing_review + legitimate_review != row["review"]:
            raise ValueError(f"Inconsistent counts at confidence threshold {threshold}")
        by_class["phishing"].append({"phishing": tp, "legitimate": fn, "review": phishing_review})
        by_class["legitimate"].append({"phishing": fp, "legitimate": tn, "review": legitimate_review})
    outcomes = (
        ("phishing", "フィッシング判定を採用", OUTCOMES[0][2], "white"),
        ("legitimate", "正規判定を採用", OUTCOMES[1][2], "white"),
        ("review", "レビュー", OUTCOMES[2][2], INK),
    )
    outcome_figure(output, "qiita-v2-confidence-outcomes.png", "確信度の下限と判定の採用",
                   by_class, ("0（下限なし）", "80", "90", "95"), outcomes, height=7.0)


def url_shape_accuracy(output, cohorts):
    groups = (
        ("full", "全"),
        ("matched_depth_length", "ルート・長さ一致\n"),
        ("matched_path_length", "ルート表記も一致\n"),
    )
    models = (
        ("url_logistic", "字句モデル・11特徴", "#644a91"),
        ("url_logistic_without_lengths_paths_queries", "字句モデル・6特徴除外", "#317451"),
        ("27b_url_binary", "27B・二択・思考オフ", THINKING_COLORS[0]),
        ("27b_url_binary_thinking", "27B・二択・思考オン", THINKING_COLORS[1]),
    )
    labels = [f"{label}{sum(cohorts[key]['class_counts'].values())}件" for key, label in groups]
    series = []
    for name, _, color in models:
        values = [cohorts[key]["metrics"][name]["all"]["accuracy"] for key, _ in groups]
        series.append((values, color))
    fig, ax = plt.subplots(figsize=(6.4, 5.7), layout="constrained")
    grouped_bars(ax, labels, series, ".1%")
    ax.set(xlim=(0, 1), xticks=[0, .25, .5, .75, 1], xlabel="全件正解率")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    handles = [Patch(facecolor=color, label=label) for _, label, color in models]
    figure_heading(fig, "URLの形を揃えた比較", handles, legend_size=13, header_height=1.12)
    save_figure(fig, output, "qiita-v2-url-shape-accuracy.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, default=METRICS,
                        help="Aggregate metrics directory of a completed evaluation")
    parser.add_argument("--output-dir", type=Path, default=IMAGES)
    args = parser.parse_args()
    output = args.output_dir
    runs = read_json(args.metrics_dir / "article-review/full/metrics.json")["runs"]
    cohorts = read_json(args.metrics_dir / "controlled-urls/metrics.json")["cohorts"]
    confidence = read_json(args.metrics_dir / "publication-review/statistics.json")["confidence_thresholds"]
    font = publication_font()
    if not font:
        raise RuntimeError("Install a Japanese font such as Meiryo or Noto Sans CJK JP before plotting.")
    output.mkdir(parents=True, exist_ok=True)
    off = runs["27b-vision-binary"]["conditions"]
    on = runs["27b-vision-thinking"]["conditions"]
    primary = [(label, runs[key]["conditions"]) for label, key in (("27B", "27b"), ("4B", "4b"))]
    thinking = [
        ("思考オフ", {"url": runs["27b-url-binary"]["conditions"]["url"], **off}),
        ("思考オン", {"url": runs["27b-url-thinking"]["conditions"]["url"], **on}),
    ]
    with plt.rc_context({
        "font.family": font, "font.size": 13, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "ytick.major.size": 0,
    }):
        comparison_figure(output, "qiita-v2-input-metrics.png", "三択・思考オフ",
                          tuple(INPUT_LABELS), primary, MODEL_COLORS, RATE_PANELS)
        choice_outcomes(output, runs["27b"]["conditions"]["criteria"], off["criteria"])
        comparison_figure(output, "qiita-v2-thinking.png", "27B・二択の思考モード比較",
                          ("url", "both", "criteria"), thinking, THINKING_COLORS,
                          (*RATE_PANELS, ("応答時間の中央値（各700件・最大8並列）", "median_seconds")))
        url_shape_accuracy(output, cohorts)
        confidence_outcomes(output, confidence)


if __name__ == "__main__":
    main()
