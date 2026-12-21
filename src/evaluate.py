import argparse
import csv
import json
import math
import re
import sqlite3
import statistics
from collections import Counter

from src.common import config, fingerprint, read_json, run_path, write_json
from src.infer import parse_answer

TRUTH = ("legitimate", "phishing")
OUTPUT = (*TRUTH, "uncertain", "format_error", "runtime_error", "missing")
CLAIMS = {
    "domain_registration": r"WHOIS|ドメイン.{0,10}(登録|取得|作成)|domain (registration|age)|recently registered",
    "certificate": r"(SSL|TLS|HTTPS|証明書).{0,15}(有効|無効|期限|発行|検証|信頼)|certificate.{0,20}(valid|expired|issued)",
    "operator": r"(運営者|運営元|運営会社|会社).{0,12}(実在|未登録|登記|確認済み)|operator.{0,15}(verified|registered)",
    "reviews": r"口コミ|レビューサイト|評判|external reviews",
    "payment": r"決済(処理|先|が実行)|送金先|payment (actually|processed|processor)",
    "hosting": r"サーバー.{0,12}(所在|設置|場所)|hosted (in|at)|server location",
}


def ratio(count, total):
    return count / total if total else None


def wilson(count, total):
    if not total:
        return None
    z = 1.959963984540054
    p = count / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total ** 2)) / (1 + z * z / total)
    return [max(0, center - radius), min(1, center + radius)]


def exact_mcnemar(first_success, second_success):
    first_only = len(first_success - second_success)
    second_only = len(second_success - first_success)
    discordant = first_only + second_only
    tail = sum(math.comb(discordant, k) for k in range(min(first_only, second_only) + 1))
    return {"first_only": first_only, "second_only": second_only,
            "p_value": min(1.0, 2 * tail / 2**discordant)}


def scores(matrix, decided_only):
    tp, fp = (matrix[k]["phishing"] for k in ("phishing", "legitimate"))
    tn, fn = (matrix[k]["legitimate"] for k in ("legitimate", "phishing"))
    positives = tp + fn if decided_only else sum(matrix["phishing"].values())
    negatives = tn + fp if decided_only else sum(matrix["legitimate"].values())
    n = positives + negatives
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, positives)
    return {
        "n": n, "accuracy": ratio(tp + tn, n), "accuracy_ci95": wilson(tp + tn, n),
        "precision": precision, "recall": recall,
        "f1": ratio(2 * tp, 2 * tp + fp + positives - tp),
        "fpr": ratio(fp, negatives), "fnr": ratio(fn, positives),
        "not_detected": ratio(positives - tp, positives),
    }


def claim_flags(answer, condition):
    flags = set()
    for entry in answer.get("evidence", []):
        for name, pattern in CLAIMS.items():
            if re.search(pattern, entry, re.I):
                flags.add(name)
        if condition == "image" and re.search(r"URL|ドメイン|アドレスバー", entry, re.I):
            flags.add("url_reference_image_only")
    return sorted(flags)


def parse_fenced_answer(raw):
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", (raw or "").strip(), flags=re.S | re.I)
    return parse_answer(fenced.group(1)) if fenced else None


def collect(db, truth, condition, token_limit=256):
    outcomes = {label: dict.fromkeys(OUTPUT, 0) for label in TRUTH}
    timings, peaks, cases = [], [], []
    flags, json_errors, recovered = Counter(), Counter(), Counter()
    useful_ids = set()
    responses = {
        id_: (status, json.loads(answer), seconds, peak, tokens, raw)
        for id_, status, answer, seconds, peak, tokens, raw in db.execute(
            "select id,status,answer,elapsed,gpu_bytes,tokens,raw from predictions where condition=?", (condition,)
        )
    }
    for id_, label in truth.items():
        status, answer, seconds, peak, tokens, raw = responses.get(id_, ("missing", None, None, None, None, None))
        prediction = answer["prediction"] if status == "ok" else status
        outcomes[label][prediction] += 1
        if prediction == label:
            useful_ids.add(id_)
        if status == "format_error":
            cleaned = parse_fenced_answer(raw)
            if cleaned:
                json_errors["valid_if_fence_removed"] += 1
                recovered["correct"] += cleaned["prediction"] == label
                recovered["decided"] += cleaned["prediction"] in TRUTH
            elif tokens is not None and tokens >= token_limit:
                json_errors["generation_limit_reached"] += 1
            else:
                json_errors["other_format_error"] += 1
        if tokens is not None:
            timings.append(seconds)
        if peak is not None:
            peaks.append(peak)
        if answer:
            found = claim_flags(answer, condition)
            flags.update(found)
            if found or prediction != label:
                cases.append({"id": id_, "condition": condition, "label": label,
                              "flags": found, "tokens": tokens, **answer})
    counts = {p: sum(outcomes[t][p] for t in TRUTH) for p in OUTPUT}
    n = len(truth)
    return {
        "n": n, "completed": n - counts["missing"], "counts": counts,
        "all": scores(outcomes, False), "decided": scores(outcomes, True), "matrix": outcomes,
        "uncertain_rate": ratio(counts["uncertain"], n), "format_error_rate": ratio(counts["format_error"], n),
        "runtime_error_rate": ratio(counts["runtime_error"], n),
        "coverage": ratio(counts["legitimate"] + counts["phishing"], n),
        "inference_count": len(timings), "mean_seconds": statistics.mean(timings) if timings else None,
        "median_seconds": statistics.median(timings) if timings else None,
        "sum_inference_seconds": sum(timings),
        "peak_vram_mib": max(peaks) / 2**20 if peaks else None, "claim_flags": dict(flags),
        "json_error_types": dict(json_errors),
        "fence_sensitivity": {
            "extra_decided": recovered["decided"],
            "extra_correct": recovered["correct"],
            "accuracy": ratio(len(useful_ids) + recovered["correct"], n),
        },
    }, cases, useful_ids


def markdown(rows):
    def pct(value):
        return f"{value:.1%}" if value is not None else "—"

    def num(value):
        return f"{value:.2f}" if value is not None else "—"

    names = {"url": "URL", "image": "画像", "both": "URL＋画像", "criteria": "URL＋画像＋判断基準"}
    lines = [
        "| モデル | 入力 | 件数 | Accuracy | Precision | Recall | F1 | FPR | FNR | 保留 | 形式エラー | 中央値（秒） | Peak（MiB） |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        m = row["all"]
        cells = [row["model"], names[row["condition"]], str(row["n"]),
                 *[pct(m[k]) for k in ("accuracy", "precision", "recall", "f1", "fpr", "fnr")],
                 pct(row["uncertain_rate"]), pct(row["format_error_rate"]),
                 num(row["median_seconds"]), num(row["peak_vram_mib"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def evaluate(phase, allow_partial=False, gguf_backend=None):
    labels = read_json(run_path("data", "manifests", f"{phase}-labels.json"))
    source = read_json(run_path("data", "processed", f"{phase}-summary.json"))
    if source["labels_sha256"] != fingerprint(labels):
        raise ValueError("Label manifest digest mismatch")
    truth = {row["id"]: row["label"] for row in labels}
    if set(truth.values()) != set(TRUTH) or len(truth) != len(labels):
        raise ValueError("Invalid evaluation manifest")
    audit_file = run_path("results", "private", "error-page-audit.json")
    audit = json.loads(audit_file.read_text(encoding="utf-8-sig")).get(phase, {}) if audit_file.exists() else {}
    flagged_ids = {row["id"] for row in audit.get("flags", [])}
    if flagged_ids - truth.keys():
        raise ValueError("OCR audit is stale for the current manifest")
    reduced = {id_: label for id_, label in truth.items() if id_ not in flagged_ids}
    conditions = config()["conditions"]
    all_rows, paired, sensitivity = [], {}, []
    for path in sorted(run_path("results", "predictions").glob(f"{phase}-*.sqlite")):
        if ((gguf_backend == "cuda" and path.stem == f"{phase}-27b")
                or (gguf_backend == "vulkan" and path.stem == f"{phase}-27b-cuda")):
            continue
        with sqlite3.connect(path) as db:
            meta = {key: json.loads(value) for key, value in db.execute("select key,value from metadata")}
            if meta["identity"]["dataset_sha256"] != fingerprint(source):
                raise ValueError("Prediction provenance does not match the selected data")
            if db.execute("select name from sqlite_master where name='sessions'").fetchone():
                sessions = db.execute("select started,load_seconds,finished from sessions").fetchall()
            else:
                sessions = []
            if db.execute("select name from sqlite_master where name='runtime_attempt_errors'").fetchone():
                attempt_errors = dict(db.execute(
                    "select condition,count(*) from runtime_attempt_errors group by condition"
                ))
            else:
                attempt_errors = {}
            wall = sum(finished - started for started, _, finished in sessions if finished is not None)
            finished_at = [finished for _, _, finished in sessions if finished is not None]
            elapsed_span = max(finished_at) - min(started for started, _, _ in sessions) if finished_at else None
            if set(id_ for (id_,) in db.execute("select distinct id from predictions")) - truth.keys():
                raise ValueError("Prediction IDs do not match label manifest")
            pending, review, correct = [], [], {}
            for condition in conditions:
                values, cases, correct[condition] = collect(
                    db, truth, condition, meta["identity"]["settings"]["max_new_tokens"]
                )
                values.update({"model": meta["identity"]["model"].split("/")[-1], "condition": condition,
                               "provenance": meta, "completed_session_wall_seconds": wall,
                               "run_wall_span_seconds": elapsed_span,
                               "runtime_attempt_errors": attempt_errors.get(condition, 0),
                               "unfinished_sessions": sum(end is None for _, _, end in sessions)})
                pending.append(values)
                review.extend(cases)
                if flagged_ids:
                    reduced_values, _, _ = collect(
                        db, reduced, condition, meta["identity"]["settings"]["max_new_tokens"]
                    )
                    sensitivity.append({"model": values["model"], "condition": condition,
                                        "without_ocr_flags": reduced_values["all"]})
        if any(row["completed"] != row["n"] for row in pending) and not allow_partial:
            print(f"Skipping incomplete {path.name}", flush=True)
            continue
        if pending[0]["model"] in paired:
            raise ValueError("Multiple variants of the same model qualify. Select --gguf-backend.")
        all_rows.extend(pending)
        paired[pending[0]["model"]] = {
            f"{before}_to_{after}": {
                "became_correct": len(correct[after] - correct[before]),
                "became_incorrect": len(correct[before] - correct[after]),
            } for before, after in (("url", "both"), ("image", "both"), ("both", "criteria"))
        }
        write_json(run_path("results", "private", f"{path.stem}-review.json"), review)
    if not all_rows:
        raise ValueError(f"No eligible runs for {phase}")
    all_rows.sort(key=lambda row: (int(row["model"].split("-")[-1][:-1]),
                                   conditions.index(row["condition"])))
    target = run_path("results", "metrics", phase)
    write_json(target / "metrics.json", all_rows)
    write_json(target / "paired.json", paired)
    if audit:
        models = {r["model"] for r in all_rows}
        write_json(target / "ocr-audit-summary.json", {
            "checked": audit["checked"], "ocr_failures": audit["failures"],
            "flagged_by_truth": dict(Counter(truth[id_] for id_ in flagged_ids)),
            "terms": dict(Counter(term for row in audit.get("flags", []) for term in row["matches"])),
            "sensitivity": [row for row in sensitivity if row["model"] in models],
        })
    (target / "table.md").write_text(markdown(all_rows), encoding="utf-8")
    flat = []
    for row in all_rows:
        fields = {k: v for k, v in row.items() if not isinstance(v, dict)}
        for mode in ("all", "decided"):
            fields.update({f"{mode}_{k}": v for k, v in row[mode].items()})
        flat.append(fields)
    with (target / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=flat[0].keys())
        writer.writeheader()
        writer.writerows(flat)
    return all_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("pilot", "evaluation", "shopping"))
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--gguf-backend", choices=("vulkan", "cuda"))
    args = parser.parse_args()
    evaluate(args.phase, args.allow_partial, args.gguf_backend)


if __name__ == "__main__":
    main()
