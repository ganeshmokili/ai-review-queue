"""Train and evaluate a review-priority model on held-out handbooks."""
import argparse
import csv
import json
import math
import re
from pathlib import Path

from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
SIGNALS = ["prompts_disagree", "abstention", "uncited", "bad_citation",
           "value_absent_from_cited_text", "mentions_exception", "calculation_question"]


def canonical(value):
    text = str(value).strip().upper()
    if text in {"NONE", "N/A", "UNKNOWN", "NOT SPECIFIED", "NULL"}:
        return "NONE"
    if re.fullmatch(r"-?\d+\.0+", text):
        return str(int(float(text)))
    return text


def signals(question, rules, plain, grounded):
    answer = canonical(grounded["answer"])
    sources = re.findall(r"\d+", str(grounded.get("sources", [])))
    indices = [int(i) - 1 for i in sources]
    cited = " ".join(rules[i] for i in indices if 0 <= i < len(rules))
    values = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", cited)
    # Derived answers may not occur verbatim. This is a risk signal, not a verdict.
    return [canonical(plain["answer"]) != answer, answer == "NONE",
            not indices, any(i < 0 or i >= len(rules) for i in indices),
            answer != "NONE" and answer not in values,
            bool(re.search(r"\b(only|except|exactly|instead|never|but)\b", cited, re.I)),
            bool(re.search(r"\b(after|more|remain|extra|two|three|both|total|full)\b", question, re.I))]


def load_rows(books, responses):
    rows = []
    seen = set()
    for book in books:
        if book["id"] in seen:
            raise ValueError("Each handbook must belong to one split only")
        seen.add(book["id"])
        for i, (question, gold, support) in enumerate(book["cases"], 1):
            pair = [responses[f"{book['id']}/{name}"]["answers"][str(i)]
                    for name in ("plain", "grounded")]
            rows.append({"id": f"{book['id']}-{i}", "split": book["split"],
                         "question": question, "expected": gold, "support": support,
                         "rules": " ".join(f"[{i}] {s}" for i, s in enumerate(book["rules"], 1)),
                         "cited": str(pair[1].get("sources", [])),
                         "plain": canonical(pair[0]["answer"]), "answer": canonical(pair[1]["answer"]),
                         "error": canonical(pair[1]["answer"]) != gold,
                         "signals": signals(question, book["rules"], *pair)})
    return rows


def rank(train, candidates):
    labels = [r["error"] for r in train]
    if len(set(labels)) < 2:
        raise ValueError("Training needs examples of both correct and incorrect answers.")
    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=13)
    model.fit([r["signals"] for r in train], labels)
    scores = model.predict_proba([r["signals"] for r in candidates])[:, 1]
    ranked = sorted((dict(r, score=float(s)) for r, s in zip(candidates, scores)),
                    key=lambda r: (-r["score"], r["id"]))
    return ranked, dict(zip(SIGNALS, model.coef_[0].round(4).tolist()))


def evaluate(ranked, fraction):
    if not 0 < fraction <= 1 or not ranked:
        raise ValueError("Use a review fraction in (0, 1] and a nonempty split.")
    n = len(ranked)
    k = math.ceil(n * fraction)
    errors = sum(r["error"] for r in ranked)
    caught = sum(r["error"] for r in ranked[:k])
    return {"answers": n, "budget": k, "errors": errors, "caught": caught,
            "missed": errors-caught, "precision": round(caught/k, 4),
            "recall": round(caught/errors, 4) if errors else None,
            "random_expected_caught": round(k * errors / n, 4),
            "plain_answer_errors": sum(r["plain"] != r["expected"] for r in ranked)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, default=ROOT / "data" / "responses.json")
    parser.add_argument("--budget", type=float, default=0.2)
    parser.add_argument("--queue", type=Path, help="Export the held-out queue with evidence for review")
    args = parser.parse_args()
    books = json.loads((ROOT / "data" / "handbooks.json").read_text(encoding="utf8"))
    responses = json.loads(args.responses.read_text(encoding="utf8"))
    rows = load_rows(books, responses)
    train = [r for r in rows if r["split"] == "train"]
    report = {}
    for split in ("validation", "test"):
        ranked, weights = rank(train, [r for r in rows if r["split"] == split])
        report[split] = evaluate(ranked, args.budget)
    report["training_answers"] = len(train)
    report["feature_weights"] = weights
    if args.queue:
        with args.queue.open("w", newline="", encoding="utf8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "score", "question", "answer", "plain",
                                                        "cited", "rules", "expected", "support", "error"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(ranked)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
