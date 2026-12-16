from dataclasses import replace
import json
import unittest

from routing.data import FIXTURE, load, parse
from routing.metrics import evaluate
from routing.policy import experiment


class EvaluationTests(unittest.TestCase):
    def test_three_difficulty_classes(self):
        rows = load()["test"]
        metrics, audit = evaluate([rows[0], rows[1], rows[4]], ["swift", "wordy", None])
        self.assertEqual(metrics["answer_accuracy"], 2/3)
        self.assertEqual(metrics["coverage"], 2/3)
        self.assertEqual(metrics["routing_accuracy"], 1)
        self.assertEqual(metrics["decisive_accuracy"], 1)
        self.assertEqual(metrics["impossible_recall"], 1)
        self.assertIsNone(audit[-1]["regret"])
        self.assertEqual(audit[-1]["oracle_cost"], 0)

    def test_empty_subgroups_and_alignment(self):
        rows = load()["test"][:1]
        stats, _ = evaluate(rows, ["expert"])
        self.assertIsNone(stats["decisive_accuracy"])
        self.assertIsNone(stats["impossible_recall"])
        with self.assertRaises(ValueError):
            evaluate(rows, [])

    def test_wrong_answer_cannot_claim_savings(self):
        rows = load()["test"]
        stats, audit = evaluate([rows[1], rows[4]], ["swift", "expert"])
        self.assertEqual(stats["solvable_misses"], 1)
        self.assertEqual(stats["impossible_calls"], 1)
        self.assertTrue(all(x["regret"] is None for x in audit))
        self.assertIsNone(stats["mean_correct_regret"])

    def test_holdout_labels_and_costs_cannot_change_dispatch(self):
        splits = load()
        original = experiment(splits)
        splits["test"] = [replace(r, correct=dict.fromkeys(r.correct, 0),
                                  costs=dict.fromkeys(r.costs, 100))
                          for r in splits["test"]]
        changed = experiment(splits)
        for key in ("profile", "calibration", "selection"):
            self.assertEqual(original[key], changed[key])
        for before, after in zip(original["audit"], changed["audit"], strict=True):
            self.assertEqual(before["model"], after["model"])
        self.assertEqual(changed["test"]["answer_accuracy"], 0)
        self.assertNotEqual(original["test"]["mean_cost"], changed["test"]["mean_cost"])

    def test_holdout_tradeoff(self):
        result = experiment(load())
        adaptive, fixed = result["test"], result["fixed_models"]
        self.assertGreater(adaptive["decisive_accuracy"], fixed["swift"]["decisive_accuracy"])
        self.assertLess(adaptive["mean_cost"], fixed["expert"]["mean_cost"])
        self.assertEqual(result["audit"][0]["model"], "swift")
        self.assertEqual(result["audit"][2]["model"], "expert")
        self.assertAlmostEqual(result["audit"][-1]["regret"], .000114)
        self.assertEqual(adaptive["solvable_misses"], 1)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.records = self.doc["records"]

    def test_duplicate_id_and_request_leakage(self):
        self.records[-1]["id"] = self.records[0]["id"]
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            parse(self.doc)
        self.records[-1]["id"] = "unique"
        self.records[-1]["request"] = "  " + self.records[0]["request"].upper()
        with self.assertRaisesRegex(ValueError, "shared across"):
            parse(self.doc)

    def test_model_mismatch_and_negative_price(self):
        self.doc["prices"]["swift"][0] = -1
        with self.assertRaises(ValueError):
            parse(self.doc)
        self.doc["prices"]["swift"][0] = .8
        self.records[0]["models"].pop("expert")
        with self.assertRaises(ValueError):
            parse(self.doc)

    def test_invalid_measurements(self):
        for index, bad in [(0, float("nan")), (1, -.5), (2, -1), (3, True), (3, 2)]:
            with self.subTest(index=index, bad=bad):
                row = self.records[0]["models"]["swift"]
                old, row[index] = row[index], bad
                with self.assertRaises(ValueError):
                    parse(self.doc)
                row[index] = old
