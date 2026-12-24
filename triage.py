"""Rank handbook answers for review and count errors at a given review budget."""

import argparse
import csv
import json
import math
import re
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from generate import DATA, check_answers, request_body, request_id

NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
EXCEPTION = re.compile(r"\b(only|except|exactly|instead|never|but)\b", re.I)
CALCULATION = re.compile(r"\b(after|more|remain|extra|two|three|both|total|full)\b", re.I)


def canonical(value):
    text = str(value).strip().upper()
    if text in {"NONE", "N/A", "UNKNOWN", "NOT SPECIFIED", "NULL"}:
        return "NONE"
    if re.fullmatch(r"-?\d+\.0+", text):
        return text.split(".")[0]
    return text


def citations(sources, rules):
    """Keep invalid references visible even when the answer also cites a real rule."""
    if isinstance(sources, str):
        try:
            sources = json.loads(sources)
        except ValueError:
            return [], True
    if not isinstance(sources, list):
        return [], True

    cited = []
    invalid = False
    for value in sources:
        number = str(value).strip()
        if number.isdecimal() and 1 <= int(number) <= len(rules):
            cited.append(rules[int(number) - 1])
        else:
            invalid = True
    return cited, invalid


def signals(question, rules, plain, grounded):
    answer = canonical(grounded["answer"])
    cited, invalid = citations(grounded.get("sources", []), rules)
    evidence = " ".join(cited)
    values = {canonical(n) for n in NUMBER.findall(evidence)}
    # A calculated answer can be correct even when it never appears in the rule.
    return {
        "prompts_disagree": canonical(plain["answer"]) != answer,
        "abstention": answer == "NONE",
        "uncited": not cited,
        "bad_citation": invalid,
        "value_absent_from_cited_text": answer != "NONE" and answer not in values,
        "mentions_exception": bool(EXCEPTION.search(evidence)),
        "calculation_question": bool(CALCULATION.search(question)),
    }


def get_answers(book, responses, prompt):
    key = f"{book['id']}/{prompt}"
    if key not in responses:
        raise ValueError(f"Missing {key}. Finish collecting both prompts before scoring.")
    batch = responses[key]
    # The original response file predates request IDs. New runs record the exact input.
    if "request_id" in batch:
        payload = request_body(book, prompt, batch["model"])
        if batch["request_id"] != request_id(payload):
            raise ValueError(f"The prompt or handbook for {key} has changed.")
    check_answers(batch.get("answers"), len(book["cases"]), key)
    return batch["answers"]


def load_rows(books, responses):
    ids = [book["id"] for book in books]
    if len(set(ids)) != len(ids):
        raise ValueError("Each handbook must belong to one split only.")
    rows = []
    for book in books:
        plain = get_answers(book, responses, "plain")
        grounded = get_answers(book, responses, "grounded")
        rules = " ".join(f"[{n}] {rule}" for n, rule in enumerate(book["rules"], 1))
        for i, (question, gold, support) in enumerate(book["cases"], 1):
            first, second = plain[str(i)], grounded[str(i)]
            answer = canonical(second["answer"])
            rows.append({
                "id": f"{book['id']}-{i}",
                "split": book["split"],
                "question": question,
                "expected": canonical(gold),
                "support": support,
                "rules": rules,
                "cited": str(second.get("sources", [])),
                "plain": canonical(first["answer"]),
                "answer": answer,
                "error": answer != canonical(gold),
                "signals": signals(question, book["rules"], first, second),
            })
    return rows


def fit_ranker(train):
    labels = [row["error"] for row in train]
    if len(set(labels)) < 2:
        raise ValueError("Training needs examples of both correct and incorrect answers.")
    model = make_pipeline(
        DictVectorizer(sparse=False, sort=False),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=13),
    )
    return model.fit([row["signals"] for row in train], labels)


def rank(model, candidates):
    if not candidates:
        raise ValueError("Cannot rank an empty split.")
    scores = model.predict_proba([row["signals"] for row in candidates])[:, 1]
    scored = [dict(row, score=float(score)) for row, score in zip(candidates, scores)]
    return sorted(scored, key=lambda row: (-row["score"], row["id"]))


def evaluate(ranked, fraction):
    if not 0 < fraction <= 1 or not ranked:
        raise ValueError("Use a review fraction in (0, 1] and a nonempty split.")
    n = len(ranked)
    budget = math.ceil(n * fraction)
    wrong = {i for i, row in enumerate(ranked) if row["error"]}
    plain_wrong = {i for i, row in enumerate(ranked) if row["plain"] != row["expected"]}
    caught = sum(i < budget for i in wrong)
    return {
        "answers": n,
        "budget": budget,
        "errors": len(wrong),
        "caught": caught,
        "missed": len(wrong) - caught,
        "precision": round(caught / budget, 4),
        "recall": round(caught / len(wrong), 4) if wrong else None,
        "random_expected_caught": round(budget * len(wrong) / n, 4),
        "plain_answer_errors": len(plain_wrong),
        "fixed_by_grounded_prompt": len(plain_wrong - wrong),
        "introduced_by_grounded_prompt": len(wrong - plain_wrong),
        "wrong_under_both_prompts": len(wrong & plain_wrong),
    }


def write_queue(path, ranked, budget, blind):
    fields = ["id", "review_first", "score", "question", "answer", "plain", "cited", "rules"]
    if not blind:
        fields.extend(["expected", "support", "error"])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for index, row in enumerate(ranked):
            writer.writerow(dict(row, score=round(row["score"], 5), review_first=index < budget))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, default=DATA / "responses.json")
    parser.add_argument("--budget", type=float, default=0.2, help="Fraction of answers to check")
    parser.add_argument("--queue", type=Path, help="Write the ranked test answers to a CSV")
    parser.add_argument("--blind", action="store_true", help="Hide the answer key in the CSV")
    args = parser.parse_args()
    if args.blind and not args.queue:
        parser.error("--blind requires --queue")
    if args.queue and args.queue.suffix.lower() != ".csv":
        parser.error("Use a .csv file for --queue")

    try:
        books = json.loads((DATA / "handbooks.json").read_text(encoding="utf-8"))
        responses = json.loads(args.responses.read_text(encoding="utf-8"))
        rows = load_rows(books, responses)
        train = [row for row in rows if row["split"] == "train"]
        model = fit_ranker(train)
        validation = rank(model, [row for row in rows if row["split"] == "validation"])
        test = rank(model, [row for row in rows if row["split"] == "test"])
        names = model[0].get_feature_names_out()
        weights = model[1].coef_[0].round(4).tolist()
        report = {
            "validation": evaluate(validation, args.budget),
            "test": evaluate(test, args.budget),
            "training_answers": len(train),
            "feature_weights": dict(zip(names, weights)),
        }
        if args.queue:
            write_queue(args.queue, test, report["test"]["budget"], args.blind)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
