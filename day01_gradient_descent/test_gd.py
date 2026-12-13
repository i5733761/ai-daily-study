"""Day 01 - 경사하강법 선형 회귀 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day01_gradient_descent -q
    python3 -m unittest discover -s day01_gradient_descent -t . -v
"""

from __future__ import annotations

import math
import unittest

try:  # 패키지로 import 될 때(pytest, 루트에서 unittest discover)
    from . import gd_linear_regression as gd
except ImportError:  # 폴더 안에서 단독 실행될 때
    import gd_linear_regression as gd  # type: ignore[no-redef]


def _numerical_gradient(xs, ys, w, b, h=1e-6):
    """중심 차분으로 구한 수치 기울기(해석적 기울기 검증용)."""
    dw = (gd.mean_squared_error(xs, ys, w + h, b) - gd.mean_squared_error(xs, ys, w - h, b)) / (2 * h)
    db = (gd.mean_squared_error(xs, ys, w, b + h) - gd.mean_squared_error(xs, ys, w, b - h)) / (2 * h)
    return dw, db


class TestLossAndGradients(unittest.TestCase):
    def test_predict_and_mse_exact_values(self):
        xs = [0.0, 1.0, 2.0]
        ys = [1.0, 3.0, 5.0]  # y = 2x + 1
        self.assertEqual(gd.predict_all(xs, 2.0, 1.0), [1.0, 3.0, 5.0])
        self.assertAlmostEqual(gd.mean_squared_error(xs, ys, 2.0, 1.0), 0.0, places=12)

    def test_mse_value_by_hand(self):
        xs = [1.0, 2.0]
        ys = [1.0, 2.0]
        # h = 0 이므로 오차는 -1, -2 -> 제곱합 5 -> 평균 2.5
        self.assertAlmostEqual(gd.mean_squared_error(xs, ys, 0.0, 0.0), 2.5, places=12)
        # h = x 이면 데이터를 그대로 맞히므로 0
        self.assertAlmostEqual(gd.mean_squared_error(xs, ys, 1.0, 0.0), 0.0, places=12)

    def test_analytic_gradient_matches_numerical(self):
        xs, ys = gd.make_synthetic_dataset(n=12, noise=0.3, seed=7)
        for w, b in [(0.0, 0.0), (1.5, -0.5), (-2.0, 3.0)]:
            analytic = gd.gradients(xs, ys, w, b)
            numeric = _numerical_gradient(xs, ys, w, b)
            self.assertAlmostEqual(analytic[0], numeric[0], places=5)
            self.assertAlmostEqual(analytic[1], numeric[1], places=5)

    def test_gradient_is_zero_at_least_squares_optimum(self):
        # 잡음 없는 직선 데이터에서는 정답 파라미터에서 기울기가 0에 가깝다.
        xs = [-2.0, -1.0, 0.0, 1.0, 2.0]
        ys = [3.0 * x - 2.0 for x in xs]
        dw, db = gd.gradients(xs, ys, 3.0, -2.0)
        self.assertAlmostEqual(dw, 0.0, places=10)
        self.assertAlmostEqual(db, 0.0, places=10)


class TestTraining(unittest.TestCase):
    def test_fit_recovers_known_parameters(self):
        xs = [x / 4.0 for x in range(-12, 13)]
        ys = [3.0 * x - 2.0 for x in xs]
        result = gd.fit_linear_regression(xs, ys, learning_rate=0.1, epochs=5000, tolerance=1e-12)
        self.assertTrue(result.converged, msg=f"stop_reason={result.stop_reason}")
        self.assertAlmostEqual(result.w, 3.0, places=4)
        self.assertAlmostEqual(result.b, -2.0, places=4)
        self.assertLess(result.final_loss, 1e-10)

    def test_loss_decreases_and_prediction_error_shrinks(self):
        xs, ys = gd.make_synthetic_dataset(n=40, noise=0.5, seed=42)
        result = gd.fit_linear_regression(xs, ys, learning_rate=0.05, epochs=300, tolerance=0.0)
        losses = result.loss_history
        self.assertGreater(len(losses), 2)
        # 볼록한 MSE + 충분히 작은 학습률이면 손실은 매 스텝 단조 감소한다.
        for prev, cur in zip(losses, losses[1:]):
            self.assertLessEqual(cur, prev + 1e-12)
        self.assertLess(result.final_loss, result.initial_loss)
        # 예측 오차(평균 제곱 오차)도 초기보다 줄어야 한다.
        self.assertLess(result.final_loss, 0.5)

    def test_convergence_tolerance_stops_early(self):
        xs = [x / 4.0 for x in range(-12, 13)]
        ys = [2.0 * x + 1.0 for x in xs]
        early = gd.fit_linear_regression(xs, ys, learning_rate=0.1, epochs=5000, tolerance=1e-6)
        late = gd.fit_linear_regression(xs, ys, learning_rate=0.1, epochs=5000, tolerance=0.0)
        self.assertTrue(early.converged)
        self.assertEqual(early.stop_reason, gd.STOP_CONVERGED)
        self.assertLess(early.epochs_run, late.epochs_run)
        self.assertLessEqual(early.epochs_run, 5000)

    def test_max_epochs_is_reported_when_not_converged(self):
        xs, ys = gd.make_synthetic_dataset(n=30, noise=0.2, seed=3)
        result = gd.fit_linear_regression(xs, ys, learning_rate=0.001, epochs=50, tolerance=1e-12)
        self.assertEqual(result.stop_reason, gd.STOP_MAX_EPOCHS)
        self.assertEqual(result.epochs_run, 50)
        self.assertFalse(result.converged)
        self.assertFalse(result.diverged)

    def test_training_is_deterministic(self):
        xs, ys = gd.make_synthetic_dataset(n=20, noise=0.4, seed=11)
        a = gd.fit_linear_regression(xs, ys, learning_rate=0.05, epochs=200, tolerance=0.0)
        b = gd.fit_linear_regression(xs, ys, learning_rate=0.05, epochs=200, tolerance=0.0)
        self.assertEqual((a.w, a.b, a.epochs_run), (b.w, b.b, b.epochs_run))
        self.assertEqual(a.loss_history, b.loss_history)

    def test_initial_parameters_are_respected(self):
        xs = [-1.0, 0.0, 1.0]
        ys = [0.0, 0.0, 0.0]
        result = gd.fit_linear_regression(xs, ys, learning_rate=0.1, epochs=1, init_w=2.0, init_b=0.5, tolerance=0.0)
        self.assertAlmostEqual(result.initial_loss, gd.mean_squared_error(xs, ys, 2.0, 0.5), places=12)
        self.assertNotAlmostEqual(result.w, 2.0, places=6)


class TestDivergenceAndErrors(unittest.TestCase):
    def test_divergence_raises_by_default(self):
        xs, ys = gd.make_synthetic_dataset(n=40, noise=0.5, seed=42)
        with self.assertRaises(gd.GradientDescentError):
            gd.fit_linear_regression(xs, ys, learning_rate=1.0, epochs=100, tolerance=0.0)

    def test_divergence_can_be_reported_instead_of_raised(self):
        xs, ys = gd.make_synthetic_dataset(n=40, noise=0.5, seed=42)
        result = gd.fit_linear_regression(
            xs, ys, learning_rate=1.0, epochs=100, tolerance=0.0, raise_on_divergence=False
        )
        self.assertTrue(result.diverged)
        self.assertEqual(result.stop_reason, gd.STOP_DIVERGED)
        self.assertFalse(math.isfinite(result.final_loss))

    def test_compare_learning_rates_marks_small_and_large_rates(self):
        xs, ys = gd.make_synthetic_dataset(n=40, noise=0.5, seed=42)
        rates = [0.001, 0.1, 1.0]
        results = gd.compare_learning_rates(xs, ys, rates, epochs=2000, tolerance=1e-8)
        self.assertEqual([r.learning_rate for r in results], rates)
        self.assertEqual(results[0].stop_reason, gd.STOP_MAX_EPOCHS)   # 너무 작아 느리다
        self.assertEqual(results[1].stop_reason, gd.STOP_CONVERGED)     # 적절하다
        self.assertEqual(results[2].stop_reason, gd.STOP_DIVERGED)      # 너무 커서 발산
        self.assertLess(results[1].final_loss, results[0].final_loss)

    def test_compare_learning_rates_rejects_empty_list(self):
        xs, ys = gd.make_synthetic_dataset(n=5, seed=1)
        with self.assertRaises(gd.GradientDescentError):
            gd.compare_learning_rates(xs, ys, [], epochs=10)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(gd.GradientDescentError):
            gd.mean_squared_error([], [])
        with self.assertRaises(gd.GradientDescentError):
            gd.mean_squared_error([1.0, 2.0], [1.0])
        with self.assertRaises(gd.GradientDescentError):
            gd.gradients([1.0, 2.0], [1.0, 2.0], float("nan"), 0.0)
        with self.assertRaises(gd.GradientDescentError):
            gd.mean_squared_error([1.0], [1.0], 0.0, float("inf"))
        with self.assertRaises(gd.GradientDescentError):
            gd.fit_linear_regression([1.0], [1.0], learning_rate=0.1, init_w=float("nan"))
        with self.assertRaises(gd.GradientDescentError):
            gd.fit_linear_regression([1.0], [1.0], learning_rate=0.0)
        with self.assertRaises(gd.GradientDescentError):
            gd.fit_linear_regression([1.0], [1.0], learning_rate=-0.1)
        with self.assertRaises(gd.GradientDescentError):
            gd.fit_linear_regression([1.0], [1.0], learning_rate=float("inf"))
        with self.assertRaises(gd.GradientDescentError):
            gd.fit_linear_regression([1.0], [1.0], learning_rate=0.1, epochs=0)
        with self.assertRaises(gd.GradientDescentError):
            gd.fit_linear_regression([], [], learning_rate=0.1)
        with self.assertRaises(gd.GradientDescentError):
            gd.fit_linear_regression(["a"], ["b"], learning_rate=0.1)

    def test_dataset_factory_validates_arguments(self):
        with self.assertRaises(gd.GradientDescentError):
            gd.make_synthetic_dataset(n=0)
        with self.assertRaises(gd.GradientDescentError):
            gd.make_synthetic_dataset(noise=-1.0)


class TestReporting(unittest.TestCase):
    def test_format_comparison_table_lists_every_result(self):
        xs, ys = gd.make_synthetic_dataset(n=20, noise=0.3, seed=5)
        results = gd.compare_learning_rates(xs, ys, [0.1, 1.0], epochs=500, tolerance=1e-8)
        table = gd.format_comparison_table(results)
        lines = table.splitlines()
        self.assertEqual(len(lines), 2 + len(results))
        self.assertIn("learning_rate", lines[0])
        self.assertIn("converged", table)
        self.assertIn("diverged", table)

    def test_module_uses_only_standard_library(self):
        # "NumPy 없이 돌아간다"는 약속을 소스 수준에서 확인한다.
        with open(gd.__file__, "r", encoding="utf-8") as fh:
            source = fh.read()
        self.assertNotIn("import numpy", source)
        self.assertNotIn("import pandas", source)


if __name__ == "__main__":
    unittest.main()
