import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from generate import DATA, collect, request_body, request_id
from triage import canonical, evaluate, fit_ranker, load_rows, rank, signals, write_queue


class TriageTests(unittest.TestCase):
    def test_agreement_on_an_unsupported_number(self):
        reply = {"answer": "15", "sources": [1]}
        flags = signals("How many days?", ["A pass lasts 10 days."], reply, reply)
        self.assertFalse(flags["prompts_disagree"])
        self.assertTrue(flags["value_absent_from_cited_text"])

    def test_invalid_citation_alongside_a_valid_one(self):
        for bad in [-1, 0, 99, 1.5, "rule 1"]:
            with self.subTest(bad=bad):
                reply = {"answer": "3", "sources": [1, bad]}
                flags = signals("When?", ["In 3 days."], reply, reply)
                self.assertTrue(flags["bad_citation"])
                self.assertFalse(flags["uncited"])

    def test_integer_and_string_forms_in_model_output(self):
        first = {"answer": 3}
        second = {"answer": "3.0", "sources": '["1"]'}
        flags = signals("When?", ["In 3.0 days."], first, second)
        self.assertFalse(any(flags.values()))
        self.assertEqual(canonical(" N/A "), "NONE")

    def test_rejects_duplicate_handbook_even_across_splits(self):
        book = {"id": "duplicate", "split": "train", "cases": []}
        with self.assertRaisesRegex(ValueError, "one split"):
            load_rows([book, dict(book, split="test")], {})

    def test_ranking_does_not_need_the_answer_key(self):
        model = fit_ranker([
            {"signals": {"uncited": True}, "error": True},
            {"signals": {"uncited": False}, "error": False},
        ])
        blind = [
            {"id": "a", "signals": {"uncited": False}},
            {"id": "b", "signals": {"uncited": True}},
        ]
        labelled = [dict(row, error=True) for row in blind]
        self.assertEqual([r["id"] for r in rank(model, blind)], ["b", "a"])
        self.assertEqual([r["id"] for r in rank(model, labelled)], ["b", "a"])

    def test_paired_prompt_counts_and_review_budget(self):
        rows = [
            {"error": i in {0, 3}, "expected": "2", "plain": "1" if i in {0, 2} else "2"}
            for i in range(10)
        ]
        result = evaluate(rows, 0.2)
        self.assertEqual((result["caught"], result["missed"], result["budget"]), (1, 1, 2))
        self.assertEqual(result["random_expected_caught"], 0.4)
        self.assertEqual(result["fixed_by_grounded_prompt"], 1)
        self.assertEqual(result["introduced_by_grounded_prompt"], 1)
        self.assertEqual(result["wrong_under_both_prompts"], 1)

    def test_no_errors_and_invalid_budgets(self):
        rows = [{"error": False, "expected": "2", "plain": "2"}]
        self.assertIsNone(evaluate(rows, 0.2)["recall"])
        for fraction in (0, -0.1, 1.1):
            with self.assertRaises(ValueError):
                evaluate(rows, fraction)

    def test_blind_export_hides_references_but_marks_the_budget(self):
        rows = [
            {"id": str(i), "score": 0.5, "expected": "secret", "error": False}
            for i in range(2)
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "review.csv"
            write_queue(path, rows, 1, blind=True)
            with path.open(encoding="utf-8", newline="") as stream:
                records = list(csv.DictReader(stream))
        self.assertEqual([row["review_first"] for row in records], ["True", "False"])
        self.assertFalse({"expected", "support", "error"} & records[0].keys())

    def test_published_run(self):
        books = json.loads((DATA / "handbooks.json").read_text(encoding="utf-8"))
        responses = json.loads((DATA / "responses.json").read_text(encoding="utf-8"))
        rows = load_rows(books, responses)
        train = [r for r in rows if r["split"] == "train"]
        test = [r for r in rows if r["split"] == "test"]
        report = evaluate(rank(fit_ranker(train), test), 0.2)
        self.assertEqual((len(train), len(test)), (40, 25))
        self.assertEqual((report["budget"], report["errors"], report["caught"]), (5, 7, 3))


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.book = {
            "id": "desk",
            "rules": ["The desk opens at 9."],
            "cases": [["When does it open?", "hidden answer", "1"]],
        }

    def test_only_the_question_and_rules_go_to_ollama(self):
        payload = request_body(self.book, "plain", "gemma3:4b")
        self.assertIn("When does it open?", payload["prompt"])
        self.assertNotIn("hidden answer", payload["prompt"])

    def test_unchanged_run_resumes_but_changed_inputs_are_rejected(self):
        def reply(payload):
            return {
                "model": "local",
                "request_id": request_id(payload),
                "answers": {"1": {"answer": "9", "sources": [1]}},
            }

        with tempfile.TemporaryDirectory() as folder, patch("generate.ask_ollama", side_effect=reply) as ask:
            path = Path(folder) / "run.json"
            collect([self.book], "local", path)
            collect([self.book], "local", path)
            self.assertEqual(ask.call_count, 2)
            self.book["rules"] = ["The desk opens at 10."]
            with self.assertRaisesRegex(ValueError, "Cannot reuse"):
                collect([self.book], "local", path)
            self.assertEqual(ask.call_count, 2)


if __name__ == "__main__":
    unittest.main()
