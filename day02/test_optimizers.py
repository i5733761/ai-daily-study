"""Day 02 - 옵티마이저 구현 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day02 -q
    python3 -m unittest discover -s day02 -t . -v

검증하는 것
    1) 각 갱신식이 손으로 계산한 값과 일치하는지
    2) Momentum의 상쇄, RMSProp의 축별 보폭, Adam의 편향 보정처럼
       '그 알고리즘만의 성질'이 실제로 나타나는지
    3) 잘못된 입력과 발산을 제대로 막는지
    4) 학습 루프·집계·저장이 약속대로 동작하는지
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

try:  # 패키지로 import 될 때(pytest, 루트에서 unittest discover)
    from . import optimizers as opt
    from . import experiment as exp
except ImportError:  # 폴더 안에서 단독 실행될 때
    import optimizers as opt  # type: ignore[no-redef]
    import experiment as exp  # type: ignore[no-redef]


def _numerical_gradient(fn, weights, h=1e-6):
    """중심 차분으로 구한 수치 기울기(해석적 기울기 검증용)."""
    grads = []
    for i in range(len(weights)):
        plus = list(weights)
        minus = list(weights)
        plus[i] += h
        minus[i] -= h
        grads.append((fn(plus) - fn(minus)) / (2 * h))
    return grads


class TestQuadraticProblem(unittest.TestCase):
    def test_loss_and_gradient_at_center_are_zero(self):
        self.assertAlmostEqual(opt.quadratic_loss([0.0, 0.0]), 0.0, places=12)
        self.assertEqual(opt.quadratic_gradient([0.0, 0.0]), [0.0, 0.0])

    def test_loss_value_by_hand(self):
        # f(1, 2) = 0.5 * (1*1 + 25*4) = 0.5 * 101
        self.assertAlmostEqual(opt.quadratic_loss([1.0, 2.0], curvature=(1.0, 25.0)), 50.5, places=12)

    def test_analytic_gradient_matches_numerical(self):
        loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(1.0, 25.0), center=(0.5, -1.0))
        for point in ([2.0, 0.3], [-1.5, 4.0], [0.0, 0.0]):
            analytic = grad_fn(point)
            numeric = _numerical_gradient(loss_fn, point)
            for a, n in zip(analytic, numeric):
                self.assertAlmostEqual(a, n, places=5)

    def test_center_shifts_the_minimum(self):
        loss_fn, _ = opt.make_quadratic_problem(curvature=(1.0, 25.0), center=(3.0, -2.0))
        self.assertAlmostEqual(loss_fn([3.0, -2.0]), 0.0, places=12)
        self.assertGreater(loss_fn([0.0, 0.0]), 0.0)


class TestSGD(unittest.TestCase):
    def test_first_step_is_minus_lr_times_grad(self):
        sgd = opt.SGD(learning_rate=0.1)
        self.assertEqual(sgd.step([1.0, 2.0]), [-0.1, -0.2])
        self.assertEqual(sgd.t, 1)

    def test_step_scales_with_learning_rate(self):
        slow = opt.SGD(learning_rate=0.05).step([2.0, -4.0])
        fast = opt.SGD(learning_rate=0.1).step([2.0, -4.0])
        for s, f in zip(slow, fast):
            self.assertAlmostEqual(f, 2 * s, places=12)


class TestMomentum(unittest.TestCase):
    def test_velocity_accumulates(self):
        mom = opt.Momentum(learning_rate=0.1, beta=0.9)
        self.assertAlmostEqual(mom.step([1.0])[0], -0.1, places=12)
        # v2 = 0.9 * (-0.1) - 0.1 * 0.5 = -0.14
        self.assertAlmostEqual(mom.step([0.5])[0], -0.14, places=12)
        self.assertAlmostEqual(mom.velocity[0], -0.14, places=12)

    def test_alternating_gradients_cancel_out(self):
        mom = opt.Momentum(learning_rate=0.1, beta=0.9)
        first = mom.step([1.0])[0]
        second = mom.step([-1.0])[0]
        self.assertLess(abs(second), abs(first) / 5)  # 진동하는 성분은 상쇄된다

    def test_beta_zero_is_plain_sgd(self):
        mom = opt.Momentum(learning_rate=0.1, beta=0.0)
        sgd = opt.SGD(learning_rate=0.1)
        self.assertEqual(mom.step([3.0, -2.0]), sgd.step([3.0, -2.0]))


class TestRMSProp(unittest.TestCase):
    def test_first_step_uses_sqrt_of_squared_average(self):
        rms = opt.RMSProp(learning_rate=0.1, beta=0.9, eps=1e-8)
        delta = rms.step([3.0])[0]
        # s = 0.1 * 9 = 0.9, delta = -0.1 * 3 / (sqrt(0.9) + 1e-8)
        self.assertAlmostEqual(delta, -0.3 / (math.sqrt(0.9) + 1e-8), places=9)

    def test_step_size_is_almost_same_for_different_scales(self):
        # 기울기가 10배 차이 나도 첫 보폭이 거의 같다 = 축별 보폭 조절
        rms = opt.RMSProp(learning_rate=0.1, beta=0.9)
        dx, dy = rms.step([1.0, 10.0])
        self.assertAlmostEqual(abs(dx), abs(dy), places=3)

    def test_square_average_is_exponential_moving_average(self):
        rms = opt.RMSProp(learning_rate=0.1, beta=0.9)
        rms.step([2.0])
        # s1 = 0.1 * 4 = 0.4, s2 = 0.9 * 0.4 + 0.1 * 1 = 0.46
        rms.step([1.0])
        self.assertAlmostEqual(rms.square_average[0], 0.46, places=12)


class TestAdam(unittest.TestCase):
    def test_bias_correction_makes_first_step_about_lr(self):
        adam = opt.Adam(learning_rate=0.1)
        update = adam.step([2.0, -0.5])
        # 편향 보정 덕분에 첫 스텝의 크기는 기울기 크기와 무관하게 lr에 가깝다.
        self.assertAlmostEqual(update[0], -0.1, places=6)
        self.assertAlmostEqual(update[1], 0.1, places=6)

    def test_moments_follow_beta1_beta2(self):
        adam = opt.Adam(learning_rate=0.1, beta1=0.9, beta2=0.999)
        adam.step([4.0])
        m, v = adam.moments
        self.assertAlmostEqual(m[0], 0.4, places=12)
        self.assertAlmostEqual(v[0], 0.001 * 16.0, places=12)
        self.assertEqual(adam.t, 1)

    def test_bias_correction_terms_grow_toward_one(self):
        adam = opt.Adam(learning_rate=0.1, beta1=0.9, beta2=0.999)
        for _ in range(10):
            adam.step([1.0])
        self.assertAlmostEqual(1.0 - adam.beta1**adam.t, 1.0 - 0.9**10, places=12)
        self.assertGreater(adam.t, 0)
        self.assertLess(1.0 - adam.beta2**adam.t, 0.05)

    def test_alternating_large_gradients_settle(self):
        # 부호가 번갈아 바뀌는 기울기에서는 m이 상쇄되어 보폭이 줄어든다.
        adam = opt.Adam(learning_rate=0.1)
        first = abs(adam.step([5.0])[0])
        for i in range(40):
            adam.step([5.0] if i % 2 == 0 else [-5.0])
        later = abs(adam.step([5.0])[0])
        self.assertLess(later, first)


class TestValidation(unittest.TestCase):
    def test_learning_rate_must_be_positive(self):
        with self.assertRaises(opt.OptimizerError):
            opt.SGD(learning_rate=0.0)
        with self.assertRaises(opt.OptimizerError):
            opt.Adam(learning_rate=-0.1)
        with self.assertRaises(opt.OptimizerError):
            opt.RMSProp(learning_rate=float("inf"))

    def test_beta_must_be_in_range(self):
        with self.assertRaises(opt.OptimizerError):
            opt.Momentum(learning_rate=0.1, beta=1.0)
        with self.assertRaises(opt.OptimizerError):
            opt.Adam(learning_rate=0.1, beta2=-0.1)

    def test_gradients_must_be_valid_vectors(self):
        sgd = opt.SGD(learning_rate=0.1)
        with self.assertRaises(opt.OptimizerError):
            sgd.step([])
        with self.assertRaises(opt.OptimizerError):
            sgd.step([float("nan")])
        with self.assertRaises(opt.OptimizerError):
            sgd.step(["a"])

    def test_dimension_cannot_change_between_steps(self):
        adam = opt.Adam(learning_rate=0.1)
        adam.step([1.0, 1.0])
        with self.assertRaises(opt.OptimizerError):
            adam.step([1.0])

    def test_make_quadratic_problem_rejects_mismatched_shapes(self):
        with self.assertRaises(opt.OptimizerError):
            opt.make_quadratic_problem(curvature=(1.0, 2.0), center=(0.0,))


class TestOptimizeLoop(unittest.TestCase):
    def test_converges_and_reports_reason(self):
        loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(1.0, 25.0))
        result = opt.optimize(
            opt.Adam(learning_rate=0.1), grad_fn, loss_fn, init=(3.0, 2.0), steps=400, tolerance=1e-6
        )
        self.assertTrue(result.converged, msg=f"stop_reason={result.stop_reason}")
        self.assertEqual(result.stop_reason, opt.STOP_CONVERGED)
        self.assertLess(result.final_loss, 1e-6)
        self.assertEqual(len(result.points), len(result.losses))

    def test_max_steps_is_reported_when_not_converged(self):
        loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(1.0, 25.0))
        result = opt.optimize(
            opt.SGD(learning_rate=0.001), grad_fn, loss_fn, init=(3.0, 2.0), steps=20, tolerance=0.0
        )
        self.assertEqual(result.stop_reason, opt.STOP_MAX_STEPS)
        self.assertEqual(result.steps_run, 20)
        self.assertFalse(result.converged)

    def test_divergence_is_detected(self):
        loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(1.0, 100.0))
        result = opt.optimize(
            opt.SGD(learning_rate=0.5), grad_fn, loss_fn, init=(2.0, 2.0), steps=50, tolerance=0.0
        )
        self.assertEqual(result.stop_reason, opt.STOP_DIVERGED)
        self.assertEqual(result.losses[-1], float("inf"))

    def test_divergence_can_be_raised(self):
        loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(1.0, 100.0))
        with self.assertRaises(opt.OptimizerError):
            opt.optimize(
                opt.SGD(learning_rate=0.5),
                grad_fn,
                loss_fn,
                init=(2.0, 2.0),
                steps=50,
                raise_on_divergence=True,
            )

    def test_run_is_deterministic(self):
        loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(1.0, 25.0))
        first = opt.optimize(opt.Momentum(learning_rate=0.01), grad_fn, loss_fn, init=(2.0, 1.0), steps=50)
        second = opt.optimize(opt.Momentum(learning_rate=0.01), grad_fn, loss_fn, init=(2.0, 1.0), steps=50)
        self.assertEqual(first.points, second.points)
        self.assertEqual(first.losses, second.losses)

    def test_invalid_loop_arguments_raise(self):
        loss_fn, grad_fn = opt.make_quadratic_problem()
        with self.assertRaises(opt.OptimizerError):
            opt.optimize(opt.SGD(0.1), grad_fn, loss_fn, steps=0)
        with self.assertRaises(opt.OptimizerError):
            opt.optimize(opt.SGD(0.1), grad_fn, loss_fn, steps=10, tolerance=-1.0)
        with self.assertRaises(opt.OptimizerError):
            opt.optimize(opt.SGD(0.1), grad_fn, loss_fn, init=[])


class TestReporting(unittest.TestCase):
    def test_steps_to_reach_finds_first_step(self):
        loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(1.0, 25.0))
        result = opt.optimize(opt.Adam(0.1), grad_fn, loss_fn, init=(2.0, 2.0), steps=300, tolerance=0.0)
        step = opt.steps_to_reach(result, 1e-4)
        self.assertIsNotNone(step)
        assert step is not None
        self.assertLessEqual(result.losses[step], 1e-4)
        self.assertGreater(result.losses[step - 1], 1e-4)

    def test_steps_to_reach_returns_none_when_target_never_met(self):
        loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(1.0, 25.0))
        result = opt.optimize(opt.SGD(0.001), grad_fn, loss_fn, init=(2.0, 2.0), steps=10, tolerance=0.0)
        self.assertIsNone(opt.steps_to_reach(result, 1e-12))

    def test_format_comparison_table_lists_every_run(self):
        loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(1.0, 25.0))
        results = [
            opt.optimize(o, grad_fn, loss_fn, init=(2.0, 2.0), steps=30, tolerance=0.0)
            for o in (opt.SGD(0.01), opt.Adam(0.1))
        ]
        table = opt.format_comparison_table(results, target_loss=1e-4)
        lines = table.splitlines()
        self.assertEqual(len(lines), 2 + len(results))
        self.assertIn("optimizer", lines[0])
        self.assertIn("SGD", table)
        self.assertIn("Adam", table)


class TestExperimentHelpers(unittest.TestCase):
    def test_pick_best_prefers_a_stable_run_over_a_fast_bouncy_one(self):
        rows = [
            {"optimizer": "RMSProp", "learning_rate": 0.1, "steps_to_target": 141, "final_loss": 1.2e-1},
            {"optimizer": "RMSProp", "learning_rate": 0.05, "steps_to_target": 247, "final_loss": 9.8e-19},
        ]
        best = exp.pick_best(rows, target_loss=1e-6)
        self.assertEqual(best["RMSProp"]["learning_rate"], 0.05)

    def test_pick_best_falls_back_to_smallest_final_loss(self):
        rows = [
            {"optimizer": "SGD", "learning_rate": 0.01, "steps_to_target": None, "final_loss": 1.2e-1},
            {"optimizer": "SGD", "learning_rate": 0.019, "steps_to_target": None, "final_loss": 5.0e-4},
        ]
        best = exp.pick_best(rows, target_loss=1e-6)
        self.assertEqual(best["SGD"]["learning_rate"], 0.019)

    def test_sweep_returns_one_row_per_candidate(self):
        rows = exp.sweep(steps=20)
        expected = sum(len(v) for v in exp.SWEEP_CANDIDATES.values())
        self.assertEqual(len(rows), expected)
        self.assertTrue(all("final_loss" in row for row in rows))

    def test_save_results_roundtrip(self):
        loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(1.0, 25.0))
        results = [opt.optimize(opt.SGD(0.01), grad_fn, loss_fn, init=(1.0, 1.0), steps=5, tolerance=0.0)]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "results.json")
            exp.save_results(results, path)
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        self.assertEqual(len(payload["runs"]), 1)
        self.assertEqual(payload["runs"][0]["name"], "SGD")
        self.assertEqual(len(payload["runs"][0]["points"]), len(payload["runs"][0]["losses"]))

    def test_default_optimizers_are_the_four_kinds(self):
        names = [o.name for o in opt.default_optimizers()]
        self.assertEqual(names, ["SGD", "Momentum", "RMSProp", "Adam"])
        self.assertTrue(all(o.learning_rate > 0 for o in opt.default_optimizers()))


class TestStdlibOnly(unittest.TestCase):
    def test_core_modules_do_not_import_numpy(self):
        # "표준 라이브러리만"이라는 약속을 소스 수준에서 확인한다.
        # (plot_results.py만 matplotlib를 쓴다.)
        for module in (opt, exp):
            with open(module.__file__, "r", encoding="utf-8") as fh:
                source = fh.read()
            self.assertNotIn("import numpy", source)
            self.assertNotIn("import matplotlib", source)
            self.assertNotIn("import pandas", source)


if __name__ == "__main__":
    unittest.main()
