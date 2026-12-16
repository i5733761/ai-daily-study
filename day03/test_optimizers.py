"""Day 03 - 옵티마이저(스케줄러 연동, Adam+L2, AdamW)와 실험 도우미 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day03 -q
    python3 -m unittest discover -s day03 -t . -v

검증하는 것
    1) Adam+L2는 감쇠를 기울기에 더한 L2 정규화 최적점(k*c/(k+wd))에 수렴하는지
    2) AdamW는 감쇠를 따로 적용해 좌표의 기울기 크기와 무관하게 같은 비율로 줄이는지
    3) 스케줄러 연동(lr_schedule)과 학습 루프 기록·발산 detection·저장이 약속대로인지
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

try:  # 패키지로 import 될 때
    from . import optimizers as opt
    from . import schedulers as sch
    from . import experiment as exp
except ImportError:  # 폴더 안에서 단독 실행될 때
    import optimizers as opt  # type: ignore[no-redef]
    import schedulers as sch  # type: ignore[no-redef]
    import experiment as exp  # type: ignore[no-redef]


def _numerical_gradient(fn, weights, h=1e-6):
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
        self.assertAlmostEqual(opt.quadratic_loss([1.0, 2.0], (1.0, 1.0), (1.0, 2.0)), 0.0, places=12)
        self.assertEqual(opt.quadratic_gradient([1.0, 2.0], (1.0, 1.0), (1.0, 2.0)), [0.0, 0.0])

    def test_loss_value_by_hand(self):
        # f(1, 2) = 0.5 * (1*1 + 100*4) = 200.5
        self.assertAlmostEqual(opt.quadratic_loss([1.0, 2.0], curvature=(1.0, 100.0)), 200.5, places=12)

    def test_analytic_gradient_matches_numerical(self):
        loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(1.0, 25.0), center=(0.5, -1.0))
        for point in ([2.0, 0.3], [-1.5, 4.0], [0.0, 0.0]):
            analytic = grad_fn(point)
            numeric = _numerical_gradient(loss_fn, point)
            for a, n in zip(analytic, numeric):
                self.assertAlmostEqual(a, n, places=5)

    def test_noisy_problem_is_deterministic_for_same_seed(self):
        _, grad_a = opt.make_noisy_quadratic_problem((1.0, 1.0), noise_std=1.0, seed=7)
        _, grad_b = opt.make_noisy_quadratic_problem((1.0, 1.0), noise_std=1.0, seed=7)
        self.assertEqual(grad_a([0.5, -0.5]), grad_b([0.5, -0.5]))
        self.assertEqual(grad_a([0.5, -0.5]), grad_b([0.5, -0.5]))

    def test_noisy_problem_differs_for_other_seed(self):
        _, grad_a = opt.make_noisy_quadratic_problem((1.0, 1.0), noise_std=1.0, seed=7)
        _, grad_b = opt.make_noisy_quadratic_problem((1.0, 1.0), noise_std=1.0, seed=8)
        self.assertNotEqual(grad_a([0.5, -0.5]), grad_b([0.5, -0.5]))

    def test_zero_noise_matches_plain_gradient(self):
        _, grad_noisy = opt.make_noisy_quadratic_problem((1.0, 25.0), (0.5, -1.0), noise_std=0.0, seed=1)
        _, grad_plain = opt.make_quadratic_problem((1.0, 25.0), (0.5, -1.0))
        self.assertEqual(grad_noisy([2.0, 0.3]), grad_plain([2.0, 0.3]))

    def test_noisy_problem_rejects_bad_arguments(self):
        with self.assertRaises(opt.OptimizerError):
            opt.make_noisy_quadratic_problem(noise_std=-0.1)
        with self.assertRaises(opt.OptimizerError):
            opt.make_noisy_quadratic_problem(seed=1.5)


class TestSGDAndScheduleIntegration(unittest.TestCase):
    def test_first_step_is_minus_lr_times_grad(self):
        sgd = opt.SGD(learning_rate=0.1)
        self.assertEqual(sgd.step([1.0, 2.0], [9.0, 9.0]), [-0.1, -0.2])
        self.assertEqual(sgd.t, 1)

    def test_constant_schedule_equals_fixed_learning_rate(self):
        loss_fn, grad_fn = opt.make_quadratic_problem()
        a = opt.optimize(opt.SGD(0.1), grad_fn, loss_fn, init=(1.0, -2.0), steps=10)
        b = opt.optimize(
            opt.SGD(0.1, lr_schedule=sch.ConstantLR(0.1)), grad_fn, loss_fn, init=(1.0, -2.0), steps=10
        )
        self.assertEqual(a.points, b.points)
        self.assertEqual(a.lrs, [0.1] * 10)

    def test_schedule_learning_rates_are_used_in_order(self):
        # 기울기를 항상 1로 주면 각 스텝의 이동량은 -lr이다.
        scheduler = sch.CosineAnnealingLR(0.1, t_max=10)
        sgd = opt.SGD(0.1, lr_schedule=scheduler)
        loss_fn = lambda w: 0.5 * w[0] ** 2  # noqa: E731
        grad_fn = lambda w: [1.0]  # noqa: E731
        result = opt.optimize(sgd, grad_fn, loss_fn, init=(0.0,), steps=10, name="Cosine")
        self.assertEqual(result.lrs, scheduler.schedule(10))
        self.assertAlmostEqual(result.points[-1][0], -sum(scheduler.schedule(10)), places=12)
        self.assertEqual(result.config["lr_schedule"], "CosineAnnealingLR")
        self.assertEqual(result.name, "Cosine")

    def test_invalid_schedule_is_rejected(self):
        with self.assertRaises(opt.OptimizerError):
            opt.SGD(0.1, lr_schedule=object())
        with self.assertRaises(opt.OptimizerError):
            opt.AdamW(0.1, lr_schedule={"lr_at": 3})

    def test_grad_and_weight_dimensions_must_match(self):
        sgd = opt.SGD(0.1)
        with self.assertRaises(opt.OptimizerError):
            sgd.step([1.0], [1.0, 2.0])
        sgd.step([1.0], [1.0])
        with self.assertRaises(opt.OptimizerError):
            sgd.step([1.0, 2.0], [1.0, 2.0])

    def test_learning_rate_must_be_positive(self):
        for bad in (0.0, -0.1, float("nan"), float("inf")):
            with self.assertRaises(opt.OptimizerError):
                opt.SGD(bad)


class TestAdamL2(unittest.TestCase):
    def test_zero_weight_decay_is_plain_adam_first_step(self):
        optm = opt.AdamL2(learning_rate=0.1, weight_decay=0.0)
        delta = optm.step([1.0, 2.0], [1.0, 1.0])
        # 편향 보정 후 첫 스텝: m_hat=g, v_hat=g^2 -> delta ~= -lr * sign(g)
        self.assertAlmostEqual(delta[0], -0.1, places=7)
        self.assertAlmostEqual(delta[1], -0.1, places=7)

    def test_decay_enters_the_gradient_and_can_flip_direction(self):
        # g=-0.5, w=1, wd=1 -> g_eff = +0.5 : 감쇠가 부호를 뒤집는다.
        with_decay = opt.AdamL2(learning_rate=0.1, weight_decay=1.0).step([-0.5], [1.0])
        without = opt.AdamL2(learning_rate=0.1, weight_decay=0.0).step([-0.5], [1.0])
        self.assertAlmostEqual(without[0], +0.1, places=7)
        self.assertAlmostEqual(with_decay[0], -0.1, places=7)

        # 첫 스텝의 정확한 식: g_eff=g+wd*w, m_hat=g_eff, v_hat=g_eff^2
        eps = 1e-8
        expected = -0.1 * 0.5 / (abs(0.5) + eps)
        self.assertAlmostEqual(with_decay[0], expected, places=12)

    def test_normalized_update_stays_bounded_by_lr(self):
        # 기울기가 아무리 작아도 sqrt(v_hat)로 나뉘므로 한 스텝 이동은 lr을 넘지 않는다.
        delta = opt.AdamL2(learning_rate=0.1, weight_decay=10.0).step([0.001], [1.0])
        self.assertLessEqual(abs(delta[0]), 0.1 * (1 + 1e-6))

    def test_converges_to_l2_regularized_optimum(self):
        # 1D: f(w)=0.5*k*(w-c)^2, L2 정규화 최적점은 w=k*c/(k+wd)
        for k, tolerance in ((1.0, 1e-4), (100.0, 1e-4)):
            loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(k,), center=(1.0,))
            result = opt.optimize(
                opt.AdamL2(learning_rate=0.05, weight_decay=0.1),
                grad_fn,
                loss_fn,
                init=(0.0,),
                steps=600,
            )
            expected = k * 1.0 / (k + 0.1)
            self.assertAlmostEqual(result.points[-1][0], expected, delta=tolerance)

    def test_without_decay_converges_to_center(self):
        loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(100.0, 1.0), center=(1.0, 1.0))
        result = opt.optimize(
            opt.AdamL2(learning_rate=0.05, weight_decay=0.0),
            grad_fn,
            loss_fn,
            init=(0.0, 0.0),
            steps=400,
        )
        self.assertAlmostEqual(result.points[-1][0], 1.0, places=4)
        self.assertAlmostEqual(result.points[-1][1], 1.0, places=4)

    def test_rejects_bad_arguments(self):
        for bad_wd in (-0.1, float("nan")):
            with self.assertRaises(opt.OptimizerError):
                opt.AdamL2(0.1, weight_decay=bad_wd)
        for bad_beta in (-0.1, 1.0):
            with self.assertRaises(opt.OptimizerError):
                opt.AdamL2(0.1, beta1=bad_beta)
            with self.assertRaises(opt.OptimizerError):
                opt.AdamW(0.1, beta2=bad_beta)
        with self.assertRaises(opt.OptimizerError):
            opt.AdamW(0.1, eps=0.0)


class TestAdamW(unittest.TestCase):
    def test_decay_is_subtracted_outside_the_adam_update(self):
        w, g = [1.0, 2.0], [0.5, -1.0]
        plain = opt.AdamW(learning_rate=0.1, weight_decay=0.0).step(g, w)
        decayed = opt.AdamW(learning_rate=0.1, weight_decay=0.3).step(g, w)
        for d, p, wi in zip(decayed, plain, w):
            self.assertAlmostEqual(d, p - 0.1 * 0.3 * wi, places=15)

    def test_decay_can_exceed_lr_in_one_step(self):
        # 적응형 나눗셈을 거치지 않으므로 기울기 항과 감쇠 항이 그대로 더해진다.
        delta = opt.AdamW(learning_rate=0.1, weight_decay=10.0).step([0.001], [1.0])
        self.assertLess(delta[0], -0.5)

    def test_shrinks_both_coordinates_by_the_same_fraction(self):
        # 곡률이 100배 다른 두 좌표라도 AdamW의 감쇠는 같은 비율로 줄인다.
        loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(100.0, 1.0), center=(1.0, 1.0))
        result = opt.optimize(
            opt.AdamW(learning_rate=0.05, weight_decay=0.1),
            grad_fn,
            loss_fn,
            init=(0.0, 0.0),
            steps=300,
        )
        w1, w2 = result.points[-1]
        self.assertAlmostEqual(w1, w2, places=6)
        self.assertLess(w1, 1.0)
        self.assertGreater(w1, 0.9)

    def test_zero_weight_decay_matches_adam_hand_calculation(self):
        optm = opt.AdamW(learning_rate=0.1, weight_decay=0.0)
        delta = optm.step([1.0, 2.0], [5.0, -3.0])
        eps = 1e-8
        expected = [-0.1 * 1.0 / (1.0 + eps), -0.1 * 2.0 / (2.0 + eps)]
        for d, e in zip(delta, expected):
            self.assertAlmostEqual(d, e, places=10)


class TestOptimizeLoop(unittest.TestCase):
    def test_records_points_losses_and_lrs(self):
        loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(1.0, 1.0))
        result = opt.optimize(opt.SGD(0.1), grad_fn, loss_fn, init=(1.0, 2.0), steps=10)
        self.assertEqual(result.steps_run, 10)
        self.assertEqual(result.stop_reason, opt.STOP_MAX_STEPS)
        self.assertEqual(len(result.points), 11)
        self.assertEqual(len(result.losses), 11)
        self.assertEqual(len(result.lrs), 10)
        self.assertEqual(result.name, "SGD")
        self.assertAlmostEqual(result.initial_loss, 2.5, places=12)

    def test_run_is_deterministic(self):
        loss_fn, grad_fn = opt.make_noisy_quadratic_problem(seed=3)
        a = opt.optimize(opt.SGD(0.05), grad_fn, loss_fn, init=(1.0, 1.0), steps=20)
        loss_fn, grad_fn = opt.make_noisy_quadratic_problem(seed=3)
        b = opt.optimize(opt.SGD(0.05), grad_fn, loss_fn, init=(1.0, 1.0), steps=20)
        self.assertEqual(a.points, b.points)
        self.assertEqual(a.losses, b.losses)

    def test_divergence_is_detected_and_stops_the_run(self):
        # w <- w - lr*k*w = (1 - 10)*w : lr=1, k=10 이면 매 스텝 9배로 커진다.
        loss_fn, grad_fn = opt.make_quadratic_problem(curvature=(10.0,), center=(0.0,))
        result = opt.optimize(
            opt.SGD(1.0),
            grad_fn,
            loss_fn,
            init=(1.0,),
            steps=20,
            divergence_threshold=1000.0,
        )
        self.assertEqual(result.stop_reason, opt.STOP_DIVERGED)
        self.assertLess(result.steps_run, 20)
        self.assertEqual(result.losses[-1], float("inf"))

    def test_invalid_loop_arguments_raise(self):
        loss_fn, grad_fn = opt.make_quadratic_problem()
        for bad_steps in (0, -1, 2.5, True):
            with self.assertRaises(opt.OptimizerError):
                opt.optimize(opt.SGD(0.1), grad_fn, loss_fn, steps=bad_steps)
        with self.assertRaises(opt.OptimizerError):
            opt.optimize(opt.SGD(0.1), grad_fn, loss_fn, steps=5, divergence_threshold=0.0)
        with self.assertRaises(opt.OptimizerError):
            opt.optimize(opt.SGD(0.1), grad_fn, loss_fn, init=(float("nan"), 0.0), steps=5)


class TestExperimentHelpers(unittest.TestCase):
    def test_tail_mean_uses_last_window(self):
        self.assertAlmostEqual(exp.tail_mean([1.0, 2.0, 3.0, 4.0, 5.0], window=2), 4.5)
        self.assertAlmostEqual(exp.tail_mean([1.0, 2.0, 3.0, 4.0, 5.0], window=1), 5.0)
        self.assertAlmostEqual(exp.tail_mean([1.0, 2.0, 3.0], window=10), 2.0)
        with self.assertRaises(ValueError):
            exp.tail_mean([1.0], window=0)
        with self.assertRaises(ValueError):
            exp.tail_mean([])

    def test_l2_regularized_optimum_formula(self):
        w_opt = exp.l2_regularized_optimum()
        self.assertAlmostEqual(w_opt[0], 100.0 / 100.1, places=12)
        self.assertAlmostEqual(w_opt[1], 1.0 / 1.1, places=12)

    def test_l2_objective_by_hand(self):
        # w=(1,1): f=0, penalty=0.5*0.1*2=0.1
        self.assertAlmostEqual(exp.l2_objective([1.0, 1.0]), 0.1, places=12)
        w_opt = exp.l2_regularized_optimum()
        expected = 0.5 * (100.0 * (1 - w_opt[0]) ** 2 + 1.0 * (1 - w_opt[1]) ** 2) + 0.5 * 0.1 * (
            w_opt[0] ** 2 + w_opt[1] ** 2
        )
        self.assertAlmostEqual(exp.l2_objective(w_opt), expected, places=12)

    def test_relative_shrink_and_zero_center(self):
        shrink = exp.relative_shrink([0.999, 0.909], [1.0, 1.0])
        self.assertAlmostEqual(shrink[0], 0.001, places=12)
        self.assertAlmostEqual(shrink[1], 0.091, places=12)
        with self.assertRaises(ValueError):
            exp.relative_shrink([1.0, 1.0], [0.0, 1.0])

    def test_build_schedules_has_the_four_kinds_and_parameters(self):
        schedules = exp.build_schedules()
        self.assertEqual(list(schedules.keys()), ["Constant", "StepLR", "Cosine", "WarmupCosine"])
        self.assertIsInstance(schedules["Constant"], sch.ConstantLR)
        self.assertIsInstance(schedules["StepLR"], sch.StepLR)
        self.assertEqual(schedules["StepLR"].step_size, exp.STEPLR_STEP_SIZE)
        self.assertEqual(schedules["StepLR"].gamma, exp.STEPLR_GAMMA)
        self.assertIsInstance(schedules["Cosine"], sch.CosineAnnealingLR)
        self.assertEqual(schedules["Cosine"].t_max, exp.SCHED_STEPS)
        self.assertIsInstance(schedules["WarmupCosine"], sch.WarmupCosineLR)
        self.assertEqual(schedules["WarmupCosine"].warmup_steps, exp.WARMUP_STEPS)
        self.assertEqual(schedules["WarmupCosine"].total_steps, exp.SCHED_STEPS)

    def test_schedule_comparison_results(self):
        results = exp.run_schedule_comparison()
        self.assertEqual([r.name for r in results], ["Constant", "StepLR", "Cosine", "WarmupCosine"])
        for r in results:
            self.assertEqual(r.steps_run, exp.SCHED_STEPS)
            self.assertEqual(r.stop_reason, opt.STOP_MAX_STEPS)
            self.assertEqual(len(r.lrs), exp.SCHED_STEPS)
            self.assertTrue(all(math.isfinite(loss) for loss in r.losses))
        by_name = {r.name: r for r in results}
        # 같은 시작 학습률 -> 첫 스텝은 같은 잡음, 같은 보폭이라 결과가 같아야 한다.
        self.assertEqual(by_name["Constant"].points[1], by_name["StepLR"].points[1])
        self.assertEqual(by_name["Constant"].points[1], by_name["Cosine"].points[1])
        self.assertNotEqual(by_name["Constant"].points[1], by_name["WarmupCosine"].points[1])
        # 감쇠 스케줄은 고정 학습률보다 잡음 바닥이 낮다.
        self.assertLess(
            exp.tail_mean(by_name["Cosine"].losses), exp.tail_mean(by_name["Constant"].losses)
        )

    def test_weight_decay_comparison_results(self):
        results = exp.run_weight_decay_comparison()
        self.assertEqual([r.name for r in results], ["Adam (wd=0)", "Adam+L2", "AdamW"])
        by_name = {r.name: r for r in results}
        self.assertAlmostEqual(by_name["Adam (wd=0)"].points[-1][0], 1.0, places=4)
        self.assertAlmostEqual(by_name["Adam (wd=0)"].points[-1][1], 1.0, places=4)
        l2 = by_name["Adam+L2"].points[-1]
        w_opt = exp.l2_regularized_optimum()
        self.assertAlmostEqual(l2[0], w_opt[0], places=4)
        self.assertAlmostEqual(l2[1], w_opt[1], places=4)
        adamw = by_name["AdamW"].points[-1]
        self.assertAlmostEqual(adamw[0], adamw[1], places=6)
        shrink_l2 = exp.relative_shrink(l2, exp.WD_CENTER)
        self.assertGreater(shrink_l2[1], 10 * shrink_l2[0])

    def test_save_results_roundtrip(self):
        loss_fn, grad_fn = opt.make_quadratic_problem()
        schedule_run = opt.optimize(
            opt.SGD(0.1, lr_schedule=sch.ConstantLR(0.1)),
            grad_fn,
            loss_fn,
            init=(1.0, 1.0),
            steps=5,
            name="Constant",
        )
        wd_run = opt.optimize(
            opt.AdamW(0.05, weight_decay=0.1), grad_fn, loss_fn, init=(0.0, 0.0), steps=5, name="AdamW"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "results.json")
            exp.save_results([schedule_run], [wd_run], path)
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        self.assertEqual(set(payload.keys()), {"schedule_experiment", "weight_decay_experiment"})
        sched_runs = payload["schedule_experiment"]["runs"]
        self.assertEqual(len(sched_runs), 1)
        self.assertEqual(sched_runs[0]["name"], "Constant")
        self.assertEqual(len(sched_runs[0]["lr_schedule"]), 5)
        self.assertEqual(len(sched_runs[0]["losses"]), 6)
        self.assertEqual(set(payload["schedule_experiment"]["schedules"].keys()), {
            "Constant", "StepLR", "Cosine", "WarmupCosine"
        })
        wd_runs = payload["weight_decay_experiment"]["runs"]
        self.assertEqual(len(wd_runs), 1)
        self.assertEqual(wd_runs[0]["name"], "AdamW")
        self.assertEqual(len(wd_runs[0]["points"]), 6)
        self.assertIn("relative_shrink", wd_runs[0])


class TestStdlibOnly(unittest.TestCase):
    def test_core_modules_do_not_import_numpy(self):
        # "표준 라이브러리만"이라는 약속을 소스 수준에서 확인한다.
        # (plot_results.py만 matplotlib를 쓴다.)
        for module in (sch, opt, exp):
            with open(module.__file__, "r", encoding="utf-8") as fh:
                source = fh.read()
            self.assertNotIn("import numpy", source)
            self.assertNotIn("import matplotlib", source)
            self.assertNotIn("import pandas", source)


if __name__ == "__main__":
    unittest.main()
