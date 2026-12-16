import unittest

from routing.calibrate import calibrate
from routing.data import load
from routing.policy import profile, route, tune


class DispatchTests(unittest.TestCase):
    p = {"a": .88, "b": .90, "c": .99}
    prices = {"a": .0002, "b": .0007, "c": .002}

    def test_inclusive_thresholds(self):
        pick = route(self.p, .74, self.prices, .90, .75)
        self.assertEqual((pick.model, pick.profiled_cost), ("b", .0007))
        skip = route(self.p, .75, self.prices, .90, .75)
        self.assertIsNone(skip.model)
        self.assertEqual(skip.profiled_cost, 0)
        fallback = route(self.p, .74, self.prices, 1, .75)
        self.assertEqual((fallback.model, fallback.reason), ("c", "fallback"))

    def test_deterministic_ties(self):
        p = {"z": .9, "b": .9, "a": .9}
        cost = {"a": 2, "b": 1, "z": 1}
        for r in [.5, 1]:
            self.assertEqual(route(p, .1, cost, r, .5).model, "b")
        p["z"] = .95
        self.assertEqual(route(p, .1, cost, .5, .5).model, "z")

    def test_reject_invalid_inputs(self):
        for bad in (-1, float("nan"), float("inf"), 1.05):
            with self.assertRaises(ValueError):
                route(self.p, bad, self.prices, .9, .75)
        with self.assertRaises(ValueError):
            route(self.p, .4, {"a": 1}, .8, .5)

    def test_token_volume_overrides_unit_price(self):
        costs = profile(load()["profile"])
        self.assertAlmostEqual(costs["swift"], .0002)
        self.assertAlmostEqual(costs["wordy"], .0007)
        self.assertAlmostEqual(costs["expert"], .002)
        both = {"swift": .91, "wordy": .99, "expert": .1}
        self.assertEqual(route(both, .1, costs, .9, .75).model, "swift")
        with self.assertRaises(ValueError):
            profile(load()["test"])


class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        splits = load()
        cls.rows = splits["selection"]
        cls.calibration = calibrate(splits["calibration"])
        cls.prices = profile(splits["profile"])

    def test_feasibility_and_grid(self):
        result = tune(self.rows, self.calibration, self.prices)
        self.assertGreaterEqual(result["metrics"]["impossible_recall"], .55)
        self.assertLessEqual(result["mean_profiled_cost"], .0017)
        for key in ("reliability", "abstain"):
            self.assertIn(result[key], [k/20 for k in range(21)])

    def test_zero_budget_and_first_tied_pair(self):
        result = tune(self.rows, self.calibration, self.prices, budget=0)
        self.assertEqual(result["metrics"]["coverage"], 0)
        self.assertEqual((result["reliability"], result["abstain"]), (0, 0))

    def test_nonzero_service_requirement_can_be_infeasible(self):
        with self.assertRaisesRegex(ValueError, "no feasible"):
            tune(self.rows, self.calibration, self.prices, budget=0, min_coverage=.1)

    def test_selection_requires_both_difficulty_groups(self):
        for keep in (lambda r: not r.decisive, lambda r: not r.impossible):
            with self.assertRaises(ValueError):
                tune(list(filter(keep, self.rows)), self.calibration, self.prices)
