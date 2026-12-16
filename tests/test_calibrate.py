import json
import math
import unittest

from routing.calibrate import Calibration, calibrate, fit_binary, sigmoid
from routing.data import load


class CalibrationTests(unittest.TestCase):
    def test_sigmoid_extremes(self):
        self.assertEqual([sigmoid(x) for x in (-1000, 0, 1000)], [0, .5, 1])
        model = fit_binary([(-1000,), (1000,)], [0, 1])
        self.assertLess(model.predict([-1000]), .01)
        self.assertGreater(model.predict([1000]), .99)
        self.assertTrue(all(math.isfinite(v) for v in (*model.weights, model.bias)))

    def test_constant_labels_use_smoothed_prior(self):
        for label, expected in [(0, .2), (1, .8)]:
            model = fit_binary([(3,), (5,), (-1,)], [label]*3)
            self.assertEqual(model.weights, (0.0,))
            self.assertAlmostEqual(model.predict([1000]), expected)

    def test_negative_slope_is_learnable(self):
        model = fit_binary([(-2,), (-1,), (1,), (2,)], [1, 1, 0, 0])
        self.assertLess(model.weights[0], 0)
        self.assertLess(model.predict([1]), model.predict([-1]))

    def test_round_trip_and_canonical_order(self):
        splits = load()
        fit = calibrate(splits["calibration"])
        restored = Calibration.from_dict(json.loads(json.dumps(fit.to_dict())))
        self.assertEqual(fit, restored)
        self.assertEqual(fit.names, tuple(sorted(fit.names)))
        x = splits["test"][0].logits
        self.assertEqual(fit.predict(x), restored.predict(dict(reversed(x.items()))))
        with self.assertRaises(ValueError):
            fit.predict({"missing": 0})

    def test_joint_failure_head(self):
        fit = calibrate(load()["calibration"])
        failure = lambda value: fit.predict(dict.fromkeys(fit.names, value))[1]
        self.assertGreater(failure(-3), failure(3))

    def test_split_and_feature_guards(self):
        with self.assertRaises(ValueError):
            calibrate(load()["test"])
        for rows in [[(1,), (1, 2)], [(float("inf"),), (1,)]]:
            with self.assertRaises(ValueError):
                fit_binary(rows, [0, 1])
