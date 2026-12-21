import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np

from src.common import read_json, run_path
from src.evaluate import OUTPUT, TRUTH

CONDITIONS = {"url": "URL", "image": "Screenshot", "both": "URL + image", "criteria": "+ checklist"}
COLORS = ["#226c89", "#cb7235", "#518b66", "#a56b97"]


def bars(rows, series, ylabel, title, path, percent=False, labels=None, annotate=False):
    if labels is None:
        labels = [f"{r['model'].replace('Qwen', '')}\n{CONDITIONS[r['condition']]}" for r in rows]
    xs = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.23), 4.4), layout="constrained")
    width = 0.8 / len(series)
    values_seen = []
    for index, (name, values) in enumerate(series):
        values = [float("nan") if v is None else v for v in values]
        values_seen.extend(v for v in values if np.isfinite(v))
        bars_ = ax.bar(xs + (index - (len(series) - 1) / 2) * width, values, width,
                       label=name, color=COLORS[index])
        annotations = ["" if not np.isfinite(v) else (f"{v:.1%}" if percent else f"{v:,.1f}") for v in values]
        if annotate or len(series) <= 2:
            ax.bar_label(bars_, labels=annotations, fontsize=8, padding=3)
    ax.set(xticks=xs, xticklabels=labels, ylabel=ylabel, title=title)
    ax.grid(axis="y", alpha=0.20)
    ax.set_axisbelow(True)
    if percent:
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    elif values_seen:
        ax.set_ylim(0, max(1, max(values_seen) * 1.15))
    if len(series) > 1:
        ax.legend(loc="upper right", frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def matrices(rows, path):
    models = list(dict.fromkeys(row["model"] for row in rows))
    fig, axes = plt.subplots(len(models), len(CONDITIONS), figsize=(14, 2.9 * len(models)),
                             squeeze=False, layout="constrained")
    vmax = max(max(cells.values()) for row in rows for cells in row["matrix"].values())
    for row in rows:
        ax = axes[models.index(row["model"])][list(CONDITIONS).index(row["condition"])]
        matrix = [[row["matrix"][t][p] for p in OUTPUT] for t in TRUTH]
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(vmax, 1))
        ax.set_title(f"{row['model']} · {CONDITIONS[row['condition']]}", fontsize=9)
        ax.set_xticks(range(len(OUTPUT)), ["Legit.", "Phish.", "Hold", "JSON", "Run", "Missing"], rotation=35)
        ax.set_yticks(range(len(TRUTH)), ["Actual legit.", "Actual phish."])
        for y, counts in enumerate(matrix):
            for x, count in enumerate(counts):
                ax.text(x, y, str(count), ha="center", va="center",
                        color="white" if count > vmax * 0.63 else "#172e3c", fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def publication_font():
    installed = {face.name for face in font_manager.fontManager.ttflist}
    return next((face for face in ("Meiryo", "Noto Sans JP", "Noto Sans CJK JP", "Yu Gothic")
                 if face in installed), None)


def publication_outcomes(rows, path):
    font = publication_font()
    inputs = (dict(zip(CONDITIONS, ("URL", "画像", "URL＋画像", "URL＋画像＋基準"), strict=True))
              if font else CONDITIONS)
    labels = (("フィッシング判定", "正規判定", "保留", "形式エラー") if font else
              ("Phishing", "Legitimate", "Abstained", "Format error"))
    titles = (("ラベルがフィッシングのページ", "ラベルが正規のページ") if font else
              ("Labeled phishing", "Labeled legitimate"))
    colors = ("#a44438", "#236780", "#e9bb62", "#bab8c2")
    order = ("phishing", "legitimate", "uncertain", "format_error")
    rows = sorted(rows, key=lambda r: (-int(r["model"].split("-")[-1][:-1]), tuple(CONDITIONS).index(r["condition"])))
    ticks = [f"{row['model'].split('-')[-1]}  {inputs[row['condition']]}" for row in rows]
    positions = np.arange(len(rows), dtype=float)
    positions[np.array([r["model"] != rows[0]["model"] for r in rows])] += .55

    with plt.rc_context({"font.family": font or "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False}):
        fig, panels = plt.subplots(2, 1, figsize=(7.8, 8.5), sharex=True)
        for ax, truth, title in zip(panels, ("phishing", "legitimate"), titles, strict=True):
            totals = [sum(row["matrix"][truth][k] for k in order) for row in rows]
            if set(totals) != {350}:
                raise ValueError("Publication outcomes require all 350 predictions in each class")
            offset = np.zeros(len(rows))
            for key, label, color in zip(order, labels, colors, strict=True):
                values = [row["matrix"][truth][key] for row in rows]
                segments = ax.barh(positions, values, left=offset, height=.67, color=color, label=label)
                ax.bar_label(segments, [str(n) if n >= 26 else "" for n in values], label_type="center",
                             color="white" if key in TRUTH else "#242830", fontsize=10)
                offset += values
            ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=8)
            ax.set(yticks=positions, yticklabels=ticks, xlim=(0, 350), xticks=range(0, 351, 70))
            ax.invert_yaxis()
            ax.tick_params(axis="y", length=0, pad=7, labelsize=10)
            ax.tick_params(axis="x", length=0, labelsize=10)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#dfE3e8", linewidth=.65)
        panels[-1].set_xlabel("ページ数（各350件）" if font else "Pages (350 per labeled class)", labelpad=7)
        handles, _ = panels[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncols=4, frameon=False, fontsize=11)
        fig.subplots_adjust(left=.28, right=.965, top=.89, bottom=.08, hspace=.25)
        fig.savefig(path, dpi=180)
        plt.close(fig)


def confidence_thresholds_figure(rows, path):
    font = publication_font()
    labels = (("自動判定率", "フィッシング検出率", "正規の誤検知率", "判定を採用する最低の自己申告確信度") if font else
              ("Automatic coverage", "Phishing recall", "False positive rate", "Minimum reported confidence"))
    shown = [row for row in rows if row["threshold"] >= 60]
    thresholds = [row["threshold"] for row in shown]
    reference = next(row for row in shown if row["threshold"] == 90)
    with plt.rc_context({"font.family": font or "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False}):
        fig, panels = plt.subplots(2, 1, figsize=(7.1, 5.2), sharex=True,
                                   height_ratios=(2, 1), layout="constrained")
        series = ((panels[0], "coverage", labels[0], "#236780"),
                  (panels[0], "recall", labels[1], "#a44438"),
                  (panels[1], "fpr", labels[2], "#654681"))
        for ax, key, label, color in series:
            ax.step(thresholds, [row[key] for row in shown], where="pre", color=color, lw=2.1, label=label)
            ax.scatter([90], [reference[key]], color=color, s=24, zorder=3)
            ax.annotate(f"{reference[key]:.1%}", (90, reference[key]), xytext=(6, 6),
                        textcoords="offset points", fontsize=10, color=color)
        panels[0].set(ylim=(0, 1.06), yticks=np.linspace(0, 1, 6))
        panels[1].set(ylim=(0, .027), yticks=(0, .01, .02), xlim=(60, 100), xticks=range(60, 101, 10))
        panels[1].set_xlabel(labels[3])
        for ax in panels:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.axvline(90, color="#767d87", linestyle="--", lw=.8)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e0e4e9", linewidth=.7)
            ax.legend(loc="upper right", frameon=False, fontsize=10)
        fig.savefig(path, dpi=180)
        plt.close(fig)


def figures(phase):
    rows = read_json(run_path("results", "metrics", phase, "metrics.json"))
    target = run_path("results", "figures", phase)
    target.mkdir(parents=True, exist_ok=True)

    def every(name, key):
        return name, [r[key] for r in rows]

    def whole(name, key):
        return name, [r["all"][key] for r in rows]

    models = list(dict.fromkeys(row["model"] for row in rows))
    by_model = {model: {row["condition"]: row["all"]["accuracy"] for row in rows if row["model"] == model}
                for model in models}
    bars(rows, [(name, [by_model[name].get(condition) for condition in CONDITIONS]) for name in models],
         "Share of all pages", "Accuracy by model and input", target / "accuracy.png", True,
         labels=list(CONDITIONS.values()), annotate=True)
    bars(rows, [whole("Precision", "precision"), whole("Recall", "recall"), whole("F1", "f1")],
         "Score", "Phishing detection performance", target / "classification.png", True)
    bars(rows, [whole("False positive", "fpr"), whole("Explicit false negative", "fnr"),
                whole("Positive not detected", "not_detected")],
         "Share of the corresponding class", "False alarms and missed positives", target / "error-rates.png", True)
    bars(rows, [every("Median", "median_seconds"), every("Mean", "mean_seconds")],
         "Seconds per request", "Inference latency", target / "latency.png")
    bars(rows, [every("Peak", "peak_vram_mib")], "MiB (see runtime method)", "GPU memory high-water mark",
         target / "vram.png")
    bars(rows, [every("Uncertain", "uncertain_rate"), every("Format error", "format_error_rate"),
                every("Runtime error", "runtime_error_rate")], "Share of all pages",
         "Abstentions and output errors", target / "abstentions.png", True)
    if any(r["claim_flags"] for r in rows):
        flags = [sum(r["claim_flags"].values()) for r in rows]
        bars(rows, [("Flag hits", flags)], "Candidate flags (multiple per page)",
             "Evidence statements requiring review", target / "evidence-flags.png")
    matrices(rows, target / "confusion.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("pilot", "evaluation", "shopping"))
    figures(parser.parse_args().phase)
