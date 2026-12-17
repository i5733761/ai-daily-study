"""Day 04 - 실험 도우미(데이터 생성, 집계, 드롭아웃 기댓값, 저장) 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day04 -q
    python3 -m unittest discover -s day04 -t . -v

검증하는 것
    1) 데이터 생성기가 seed로 재현되고, 배율·범위를 지키는지
    2) mean/std/skill_score, _clean(NaN -> null) 같은 집계·저장 도우미
    3) 배치 평균 흔들림이 이론 sigma/sqrt(B)와 맞는지
    4) 드롭아웃 기댓값 실험과 과적합 실험이 약속한 키·관계를 돌려주는지
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from unittest import mock

try:  # 패키지로 import 될 때
    from . import experiment as exp
    from .mlp import MLP
except ImportError:  # 폴더 안에서 단위 실행될 때
    import experiment as exp  # type: ignore[no-redef]
    from mlp import MLP  # type: ignore[no-redef]


class TestHelpers(unittest.TestCase):
    def test_mean_std_variance(self):
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(exp.mean(values), 2.5)
        self.assertAlmostEqual(exp.variance(values), 1.25)
        self.assertAlmostEqual(exp.std(values), math.sqrt(1.25))

    def test_helpers_reject_empty(self):
        for fn in (exp.mean, exp.std, exp.variance):
            with self.assertRaises(ValueError):
                fn([])

    def test_skill_score(self):
        self.assertAlmostEqual(exp.skill_score(0.25, 2.0), 0.875)
        with self.assertRaises(ValueError):
            exp.skill_score(1.0, 0.0)

    def test_clean_turns_nan_into_null_and_rounds(self):
        payload = {"a": float("nan"), "b": [float("inf"), 1.23456789], "c": 3}
        cleaned = exp._clean(payload)
        self.assertIsNone(cleaned["a"])
        self.assertIsNone(cleaned["b"][0])
        self.assertAlmostEqual(cleaned["b"][1], 1.234568)
        self.assertEqual(cleaned["c"], 3)


class TestData(unittest.TestCase):
    def test_true_weights_are_deterministic(self):
        first = exp.true_weights()
        second = exp.true_weights()
        self.assertEqual(first, second)
        self.assertEqual(len(first), exp.IN_DIM)
        self.assertTrue(all(-1.0 <= w <= 1.0 for w in first))

    def test_feature_scaled_data_shapes_and_reproducibility(self):
        X, y = exp.make_feature_scaled_data(10, scale=[2.0] * exp.IN_DIM, seed=1)
        self.assertEqual(len(X), 10)
        self.assertEqual(len(X[0]), exp.IN_DIM)
        self.assertEqual(len(y), 10)
        again_X, again_y = exp.make_feature_scaled_data(10, scale=[2.0] * exp.IN_DIM, seed=1)
        self.assertEqual(X, again_X)
        self.assertEqual(y, again_y)

    def test_feature_scale_is_applied_exactly(self):
        scale = [10.0, 1.0, 10.0, 1.0, 10.0, 1.0]
        X, _ = exp.make_feature_scaled_data(4, scale=scale, seed=2)
        plain, _ = exp.make_feature_scaled_data(4, scale=[1.0] * exp.IN_DIM, seed=2)
        for row, base in zip(X, plain):
            for value, raw, factor in zip(row, base, scale):
                self.assertAlmostEqual(value, raw * factor, places=9)

    def test_feature_scaled_data_rejects_wrong_scale_length(self):
        with self.assertRaises(ValueError):
            exp.make_feature_scaled_data(2, scale=[1.0, 2.0])

    def test_sample_scaled_data_respects_factor_range(self):
        X, _ = exp.make_sample_scaled_data(20, low=0.5, high=4.0, seed=3)
        plain, _ = exp.make_sample_scaled_data(20, low=1.0, high=1.0, seed=3)
        for row, base in zip(X, plain):
            factor = row[0] / base[0]
            self.assertGreaterEqual(factor, 0.5 - 1e-12)
            self.assertLessEqual(factor, 4.0 + 1e-12)

    def test_sample_scaled_data_rejects_bad_range(self):
        with self.assertRaises(ValueError):
            exp.make_sample_scaled_data(3, low=0.0, high=1.0)
        with self.assertRaises(ValueError):
            exp.make_sample_scaled_data(3, low=2.0, high=1.0)

    def test_nonlinear_data_shapes(self):
        X, y = exp.make_nonlinear_data(7, seed=4)
        self.assertEqual(len(X), 7)
        self.assertEqual(len(y), 7)
        self.assertEqual(sum(y) / len(y), sum(exp.make_nonlinear_data(7, seed=4)[1]) / len(y))

    def test_build_setting_data_dispatch(self):
        X, _ = exp.build_setting_data({"kind": "feature", "scale": [1.0] * exp.IN_DIM}, 3, seed=0)
        self.assertEqual(len(X), 3)
        X, _ = exp.build_setting_data({"kind": "sample", "low": 1.0, "high": 2.0}, 3, seed=0)
        self.assertEqual(len(X), 3)
        with self.assertRaises(ValueError):
            exp.build_setting_data({"kind": "nope"}, 3, seed=0)


class TestBatchNoise(unittest.TestCase):
    def test_batch_size_one_matches_theory_exactly(self):
        X, y = exp.make_feature_scaled_data(64, seed=5)
        model = MLP(exp.IN_DIM, hidden=exp.HIDDEN, seed=0)
        measured, theory = exp.hidden_batch_mean_noise(model, X, 1)
        self.assertAlmostEqual(measured, theory, places=9)

    def test_measured_noise_is_in_the_right_ballpark(self):
        X, y = exp.make_feature_scaled_data(128, seed=6)
        model = MLP(exp.IN_DIM, hidden=exp.HIDDEN, seed=0)
        measured, theory = exp.hidden_batch_mean_noise(model, X, 16)
        self.assertGreater(measured, 0.0)
        self.assertLess(measured, theory * 2.0)


class TestDropoutExpectation(unittest.TestCase):
    def test_inverted_and_classic_ratios(self):
        result = exp.run_dropout_expectation(trials=4000, input_vector=(2.0, -1.0, 0.5))
        self.assertEqual(len(result["rows"]), 2 * len(exp.DROPOUT_P_VALUES))
        for row in result["rows"]:
            if row["label"] == "Inverted":
                self.assertAlmostEqual(row["mean_ratio"], 1.0, delta=0.05)
                self.assertAlmostEqual(row["eval_scale"], 1.0)
            else:
                self.assertAlmostEqual(row["mean_ratio"], 1.0 - row["p"], delta=0.06)
                self.assertAlmostEqual(row["eval_scale"], 1.0 - row["p"])
            self.assertAlmostEqual(row["var_ratio"], 1.0, delta=0.2)


class TestDropoutOverfitShape(unittest.TestCase):
    def test_rows_report_gap(self):
        with mock.patch.object(exp, "OVERFIT_STEPS", 40), mock.patch.object(
            exp, "OVERFIT_SEEDS", (0,)
        ), mock.patch.object(exp, "OVERFIT_P_VALUES", (0.0, 0.5)):
            result = exp.run_dropout_overfit()
        self.assertEqual(len(result["rows"]), 2)
        for row in result["rows"]:
            self.assertAlmostEqual(row["gap"], row["test_loss"] - row["train_loss"], places=9)
            self.assertIn("train_loss_std", row)
        self.assertEqual(result["problem"]["norm"], "none")


class TestSaveAndSingleRun(unittest.TestCase):
    def test_save_results_writes_three_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out.json")
            exp.save_results({"settings": []}, {"rows": []}, {"rows": []}, path=path)
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertEqual(
                sorted(payload), ["batch_size_experiment", "dropout_experiment", "norm_experiment"]
            )

    def test_run_one_norm_returns_curve_of_expected_length(self):
        X_train, y_train = exp.make_feature_scaled_data(32, seed=7)
        X_test, y_test = exp.make_feature_scaled_data(16, seed=8)
        result = exp.run_one_norm("layer", X_train, y_train, X_test, y_test, seed=0)
        self.assertEqual(len(result["curve_train_loss"]), len(result["record_steps"]))
        self.assertEqual(len(result["curve_test_loss"]), len(result["record_steps"]))
        self.assertTrue(math.isfinite(result["test_loss"]))
        self.assertEqual(result["prediction_gap"], 0.0)


if __name__ == "__main__":
    unittest.main()
