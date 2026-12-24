import unittest
from triage import canonical, evaluate, load_rows, rank, signals


class TriageTests(unittest.TestCase):
    def test_wrong_agreement_requires_evidence_signal(self):
        reply = {"answer": "15", "sources": [1]}
        risk = signals("How many days?", ["A pass lasts 10 days."], reply, reply)
        self.assertFalse(risk[0])
        self.assertTrue(risk[4])

    def test_invalid_citation_is_retained(self):
        reply = {"answer": "3", "sources": [0, 99]}
        self.assertTrue(signals("When?", ["In 3 days."], reply, reply)[3])

    def test_duplicate_book_rejected(self):
        book = {"id": "duplicate", "split": "train", "cases": []}
        with self.assertRaises(ValueError):
            load_rows([book, dict(book, split="test")], {})

    def test_ranking_cannot_read_candidate_labels(self):
        rows = [{"id": str(i), "signals": [i % 2] * 7, "error": bool(i % 2)} for i in range(6)]
        blind = [{"id": r["id"], "signals": r["signals"]} for r in rows]
        self.assertEqual([r["id"] for r in rank(rows, rows)[0]],
                         [r["id"] for r in rank(rows, blind)[0]])

    def test_fixed_budget_and_random_expectation(self):
        rows = [{"error": i in {0, 3}, "expected": "2", "plain": "2"} for i in range(10)]
        result = evaluate(rows, 0.2)
        self.assertEqual((result["caught"], result["missed"], result["budget"]), (1, 1, 2))
        self.assertEqual(result["random_expected_caught"], 0.4)

    def test_zero_errors_and_normalization(self):
        self.assertIsNone(evaluate([{"error": False, "expected": "2", "plain": "2"}], 0.2)["recall"])
        self.assertEqual(canonical("2.0"), "2")


if __name__ == "__main__":
    unittest.main()
