"""Compare the 27B URL-only runs on the original Zenodo cohort."""

import argparse
import csv
import json
import re
import sqlite3
import statistics
from collections import Counter
from contextlib import closing
from itertools import combinations

from src.baseline import has_non_root_path
from src.common import fingerprint, read_json, run_path, write_json
from src.evaluate import OUTPUT, TRUTH, collect
from src.infer import BASE, CRITERIA, URL_VARIANTS, parse_answer

VARIANT_NAMES = {
    "original": "三択・思考オフ（元の評価）",
    "neutral-example": "三択・思考オフ（記入例のみ変更）",
    "binary": "二択・思考オフ",
    "three-thinking": "三択・思考オン",
    "binary-thinking": "二択・思考オン",
}
ABSTENTION_TERMS = {
    "page_content_or_interface": r"(?:ページ|サイト)(?:の|内の)?(?:内容|実態|本文|中身|表示)|コンテンツ|スクリーンショット|画像|フォーム|画面|表示内容|実ページ|実際の内容",
    "operator_or_legitimacy": r"運営|所有者|管理者|正規性|正当性|真正性|公式(?:性|サイト|ページ)",
    "only_url_or_insufficient_information": r"URL(?:のみ|だけ|文字列|から)|文字列(?:のみ|だけ|から)|情報(?:不足|が不足|が不十分)",
    "destination_or_redirect": r"リダイレクト|遷移先|転送先|リンク先",
    "credential_request": r"入力要求|情報要求|情報収集|認証情報|資格情報|個人情報|ログイン|パスワード",
}


def abstention_audit(answers):
    withheld = [answer for answer in answers if answer["prediction"] == "uncertain"]
    fields = {}
    for key in ("evidence", "uncertainties"):
        fields[key] = {
            category: sum(any(re.search(pattern, line, re.I) for line in answer[key]) for answer in withheld)
            for category, pattern in ABSTENTION_TERMS.items()
        }
    return {"n": len(withheld), "confidence_counts": dict(Counter(a["confidence"] for a in withheld)),
            "patterns": ABSTENTION_TERMS, "matching_rows": fields}


def evaluate(phase):
    summary = read_json(run_path("data", "processed", f"{phase}-summary.json"))
    inputs = read_json(run_path("data", "processed", f"{phase}-inputs.json"))
    labels = read_json(run_path("data", "manifests", f"{phase}-labels.json"))
    original_selection = read_json(run_path("data", "manifests", f"{phase}-private.json"))
    truth = {row["id"]: row["label"] for row in labels}
    if (fingerprint(original_selection) != summary["selection_sha256"]
            or fingerprint(labels) != summary["labels_sha256"]
            or inputs != [{key: row[key] for key in ("id", "url")} for row in original_selection]
            or labels != [{key: row[key] for key in ("id", "label")} for row in original_selection]):
        raise ValueError("Inputs and labels must match the original frozen cohort")
    data_digest, inputs_digest = fingerprint(summary), fingerprint(inputs)
    strata = {row["id"]: "non_root" if has_non_root_path(row["url"]) else "root" for row in inputs}

    root = run_path("results", "predictions")
    paths = {"original": root / f"{phase}-27b-cuda.sqlite"}
    paths.update({name: root / "url-followup" / f"{phase}-{name}.sqlite" for name in URL_VARIANTS})
    rows, predictions, correct = {}, {}, {}
    for name, path in paths.items():
        with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
            metadata = {key: json.loads(value) for key, value in db.execute("select key,value from metadata")}
            identity = metadata["identity"]
            settings = identity["settings"]
            if identity["dataset_sha256"] != data_digest:
                raise ValueError(f"{name}: source manifest differs from the original")
            if name == "original":
                original = identity
                original_prompt = fingerprint([BASE.read_text(encoding="utf-8"), CRITERIA.read_text(encoding="utf-8")])
                if identity["prompts_sha256"] != original_prompt:
                    raise ValueError("The original prompt differs from the saved reference")
            elif (identity["inputs_sha256"] != inputs_digest or settings["url_variant"] != name
                  or settings["conditions"] != ["url"] or settings["seed"] != original["settings"]["seed"]
                  or any(identity[key] != original[key] for key in ("revision", "model", "gguf_backend", "batch_size"))):
                raise ValueError(f"{name}: run identity differs from the comparison settings")

            outcomes = list(db.execute("select id,status,answer,tokens from predictions where condition='url'"))
            if {id_ for id_, *_ in outcomes} != truth.keys():
                raise ValueError(f"{name}: predictions do not cover exactly the original cases")
            metrics, _, correct[name] = collect(db, truth, "url", settings["max_new_tokens"])
            if metrics["counts"]["runtime_error"]:
                raise RuntimeError(f"{name}: resume the unfinished requests before aggregating")
            final_answers = {id_: json.loads(answer) for id_, status, answer, _ in outcomes if status == "ok"}
            predictions[name] = {id_: final_answers[id_]["prediction"] if status == "ok" else status
                                 for id_, status, _, _ in outcomes}

            by_path = {group: {label: dict.fromkeys(OUTPUT, 0) for label in TRUTH} for group in ("root", "non_root")}
            for id_, predicted in predictions[name].items():
                by_path[strata[id_]][truth[id_]][predicted] += 1
            tokens = [tokens for _, _, _, tokens in outcomes]
            metrics.update({"matrix_by_path": by_path, "median_completion_tokens": statistics.median(tokens),
                            "reasoning_budget": settings.get("reasoning_budget", 0),
                            "max_completion_tokens": settings["max_new_tokens"],
                            "elapsed_session_seconds": sum(end - start for start, end in db.execute(
                                "select started,finished from sessions where finished is not null")),
                            "abstention_audit": abstention_audit(final_answers.values())})
            if name != "original":
                generation = list(db.execute("select id,finish_reason,reasoning_present from generation"))
                if {id_ for id_, *_ in generation} != truth.keys():
                    raise ValueError(f"{name}: generation metadata is incomplete")
                metrics["reasoning_responses"] = sum(present for _, _, present in generation)
                metrics["finish_reasons"] = dict(Counter(reason for _, reason, _ in generation))
                metrics["rejected_uncertain"] = sum(
                    (parse_answer(raw) or {}).get("prediction") == "uncertain"
                    for (raw,) in db.execute("select raw from predictions where status='format_error'")
                )
            rows[name] = metrics

    pairs = {}
    for before, after in combinations(rows, 2):
        pairs[f"{before}_to_{after}"] = {
            "became_correct": len(correct[after] - correct[before]),
            "became_incorrect": len(correct[before] - correct[after]),
            "originally_uncertain_to_correct": sum(
                id_ in correct[after] for id_, outcome in predictions[before].items() if outcome == "uncertain"),
        }
    target = run_path("results", "metrics", "url-followup", phase)
    original_withheld = {id_ for id_, outcome in predictions["original"].items() if outcome == "uncertain"}
    with closing(sqlite3.connect(paths["original"].resolve().as_uri() + "?mode=ro", uri=True)) as db:
        augmented_inputs = {condition: collect(db, {id_: truth[id_] for id_ in original_withheld}, condition)[0]
                            for condition in ("image", "both", "criteria")}
    write_json(target / "metrics.json", {"phase": phase, "model": original["model"], "runs": rows, "paired": pairs,
                                        "original_withheld_with_other_inputs": augmented_inputs})

    lines = [
        "| 条件 | 正解 | 全件正解率 | 検出率 | 誤検知率 | 保留 | 形式エラー | 応答中央値（秒） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    csv_rows = []
    for name, metrics in rows.items():
        matrix = metrics["matrix"]
        correct_count = matrix["legitimate"]["legitimate"] + matrix["phishing"]["phishing"]
        all_cases = metrics["all"]
        counts = metrics["counts"]
        lines.append(f"| {VARIANT_NAMES[name]} | {correct_count}/{metrics['n']} | {all_cases['accuracy']:.1%} | "
                     f"{all_cases['recall']:.1%} | {all_cases['fpr']:.1%} | {counts['uncertain']} | "
                     f"{counts['format_error']} | {metrics['median_seconds']:.2f} |")
        csv_rows.append({"variant": name, "n": metrics["n"], "correct": correct_count,
                         "accuracy": all_cases["accuracy"], "recall": all_cases["recall"], "fpr": all_cases["fpr"],
                         **{f"predicted_{key}": val for key, val in counts.items()},
                         "median_seconds": metrics["median_seconds"],
                         "median_completion_tokens": metrics["median_completion_tokens"],
                         "reasoning_responses": metrics.get("reasoning_responses"),
                         "reasoning_budget": metrics["reasoning_budget"],
                         "max_completion_tokens": metrics["max_completion_tokens"]})
    table = "\n".join(lines) + "\n"
    (target / "table.md").write_text(table, encoding="utf-8")
    with (target / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_rows[0].keys())
        writer.writeheader()
        writer.writerows(csv_rows)
    print(table, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "evaluation"))
    evaluate(parser.parse_args().phase)


if __name__ == "__main__":
    main()
