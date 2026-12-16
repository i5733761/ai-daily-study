"""Day 03 - 학습률 스케줄러 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day03 -q
    python3 -m unittest discover -s day03 -t . -v

검증하는 것
    1) 각 스케줄의 값이 손으로 계산한 값(경계·중간점·구간)과 일치하는지
    2) StepLR은 계단식, Cosine은 대칭 코사인, WarmupCosine은 선형 증가 뒤 코사인인지
    3) 상태(lr_at은 순수, step()만 카운터를 올림)와 입력 검증이 약속대로인지
"""

from __future__ import annotations

import math
import unittest

try:  # 패키지로 import 될 때
    from . import schedulers as sch
except ImportError:  # 폴더 안에서 단독 실행될 때
    import schedulers as sch  # type: ignore[no-redef]


class TestConstantLR(unittest.TestCase):
    def test_returns_base_lr_for_every_step(self):
        s = sch.ConstantLR(0.1)
        self.assertEqual([s.lr_at(t) for t in range(1, 6)], [0.1] * 5)

    def test_call_alias_and_schedule(self):
        s = sch.ConstantLR(0.05)
        self.assertEqual(s(3), 0.05)
        self.assertEqual(s.schedule(4), [0.05] * 4)

    def test_step_counter_advances_without_changing_lr(self):
        s = sch.ConstantLR(0.1)
        self.assertEqual([s.step(), s.step(), s.step()], [0.1, 0.1, 0.1])
        self.assertEqual(s.current_step, 3)


class TestStepLR(unittest.TestCase):
    def test_drops_by_gamma_every_step_size(self):
        s = sch.StepLR(0.1, step_size=100, gamma=0.5)
        self.assertEqual(s.lr_at(1), 0.1)
        self.assertEqual(s.lr_at(100), 0.1)
        self.assertEqual(s.lr_at(101), 0.05)
        self.assertEqual(s.lr_at(200), 0.05)
        self.assertEqual(s.lr_at(201), 0.025)
        self.assertAlmostEqual(s.lr_at(301), 0.1 * 0.5**3, places=12)

    def test_step_size_one_drops_every_step(self):
        s = sch.StepLR(1.0, step_size=1, gamma=0.5)
        for t in range(1, 6):
            self.assertAlmostEqual(s.lr_at(t), 0.5 ** (t - 1), places=12)

    def test_gamma_one_is_constant(self):
        s = sch.StepLR(0.2, step_size=3, gamma=1.0)
        self.assertEqual(s.lr_at(1), 0.2)
        self.assertEqual(s.lr_at(100), 0.2)

    def test_rejects_bad_arguments(self):
        for bad_step_size in (0, -5, 1.5, True):
            with self.assertRaises(sch.SchedulerError):
                sch.StepLR(0.1, step_size=bad_step_size)
        for bad_gamma in (0.0, -0.5, 1.5, float("nan"), float("inf")):
            with self.assertRaises(sch.SchedulerError):
                sch.StepLR(0.1, gamma=bad_gamma)

    def test_config_lists_its_parameters(self):
        cfg = sch.StepLR(0.1, step_size=10, gamma=0.25).config
        self.assertEqual(cfg["base_lr"], 0.1)
        self.assertEqual(cfg["step_size"], 10)
        self.assertEqual(cfg["gamma"], 0.25)


class TestCosineAnnealingLR(unittest.TestCase):
    def test_starts_at_base_lr_and_ends_at_eta_min(self):
        s = sch.CosineAnnealingLR(0.1, t_max=100, eta_min=0.0)
        self.assertEqual(s.lr_at(1), 0.1)
        self.assertAlmostEqual(s.lr_at(101), 0.0, places=15)
        self.assertEqual(s.lr_at(500), 0.0)

    def test_midpoint_is_average_of_endpoints(self):
        s = sch.CosineAnnealingLR(0.1, t_max=100, eta_min=0.02)
        # step 51 -> progress 0.5 -> cos(pi/2)=0
        self.assertAlmostEqual(s.lr_at(51), 0.06, places=12)

    def test_progress_pairs_sum_to_base_plus_eta_min(self):
        # cos(pi*(1-p)) = -cos(pi*p) 이므로 p와 1-p의 학습률 합은 base_lr + eta_min
        s = sch.CosineAnnealingLR(0.1, t_max=100, eta_min=0.02)
        for k in (10, 25, 40):
            self.assertAlmostEqual(s.lr_at(1 + k) + s.lr_at(1 + (100 - k)), 0.12, places=12)

    def test_monotone_decreasing_until_t_max(self):
        s = sch.CosineAnnealingLR(0.1, t_max=100, eta_min=0.001)
        values = [s.lr_at(t) for t in range(1, 102)]
        for a, b in zip(values, values[1:]):
            self.assertLessEqual(b, a + 1e-15)
        self.assertGreaterEqual(min(values), 0.001 - 1e-15)

    def test_rejects_bad_arguments(self):
        for bad_t_max in (0, -1, 2.5, False):
            with self.assertRaises(sch.SchedulerError):
                sch.CosineAnnealingLR(0.1, t_max=bad_t_max)
        for bad_eta in (-0.01, 0.2, float("nan")):
            with self.assertRaises(sch.SchedulerError):
                sch.CosineAnnealingLR(0.1, t_max=10, eta_min=bad_eta)


class TestWarmupCosineLR(unittest.TestCase):
    def test_linear_warmup_reaches_base_lr_at_warmup_steps(self):
        s = sch.WarmupCosineLR(0.1, warmup_steps=10, total_steps=110)
        for t in range(1, 11):
            self.assertAlmostEqual(s.lr_at(t), 0.1 * t / 10, places=12)
        self.assertEqual(s.lr_at(10), 0.1)

    def test_decay_midpoint_and_end(self):
        s = sch.WarmupCosineLR(0.1, warmup_steps=10, total_steps=110, min_lr=0.02)
        # decay 구간 100스텝의 중간(step 60)은 (base+min_lr)/2
        self.assertAlmostEqual(s.lr_at(60), 0.06, places=12)
        self.assertAlmostEqual(s.lr_at(110), 0.02, places=12)
        self.assertEqual(s.lr_at(200), 0.02)

    def test_is_continuous_right_after_warmup(self):
        s = sch.WarmupCosineLR(0.1, warmup_steps=25, total_steps=400)
        self.assertEqual(s.lr_at(25), 0.1)
        self.assertLess(s.lr_at(26), 0.1)
        self.assertGreater(s.lr_at(26), 0.099)

    def test_monotone_decreasing_after_warmup(self):
        s = sch.WarmupCosineLR(0.1, warmup_steps=25, total_steps=400)
        values = [s.lr_at(t) for t in range(25, 402)]
        for a, b in zip(values, values[1:]):
            self.assertLessEqual(b, a + 1e-15)

    def test_zero_warmup_is_pure_cosine_ending_at_min_lr(self):
        s = sch.WarmupCosineLR(0.1, warmup_steps=0, total_steps=100, min_lr=0.0)
        self.assertLess(s.lr_at(1), 0.1)
        self.assertAlmostEqual(s.lr_at(1), 0.5 * 0.1 * (1 + math.cos(math.pi / 100)), places=12)
        self.assertAlmostEqual(s.lr_at(100), 0.0, places=15)

    def test_rejects_bad_arguments(self):
        for bad_warmup in (-1, 2.5, True):
            with self.assertRaises(sch.SchedulerError):
                sch.WarmupCosineLR(0.1, warmup_steps=bad_warmup, total_steps=100)
        with self.assertRaises(sch.SchedulerError):
            sch.WarmupCosineLR(0.1, warmup_steps=100, total_steps=100)
        with self.assertRaises(sch.SchedulerError):
            sch.WarmupCosineLR(0.1, warmup_steps=10, total_steps=5)
        for bad_min in (-0.01, 0.2):
            with self.assertRaises(sch.SchedulerError):
                sch.WarmupCosineLR(0.1, warmup_steps=10, total_steps=100, min_lr=bad_min)


class TestCommonBehavior(unittest.TestCase):
    def test_lr_at_is_pure_and_step_advances_counter(self):
        s = sch.CosineAnnealingLR(0.1, t_max=10)
        self.assertEqual(s.lr_at(4), s.lr_at(4))
        self.assertEqual(s.current_step, 0)
        first = s.step()
        second = s.step()
        self.assertEqual(s.current_step, 2)
        self.assertEqual(first, s.lr_at(1))
        self.assertEqual(second, s.lr_at(2))
        s.reset()
        self.assertEqual(s.current_step, 0)
        self.assertEqual(s.step(), s.lr_at(1))

    def test_schedule_matches_lr_at(self):
        s = sch.WarmupCosineLR(0.1, warmup_steps=3, total_steps=10)
        self.assertEqual(s.schedule(10), [s.lr_at(t) for t in range(1, 11)])
        with self.assertRaises(sch.SchedulerError):
            s.schedule(0)
        with self.assertRaises(sch.SchedulerError):
            s.schedule(2.5)

    def test_invalid_step_raises_for_all_schedulers(self):
        schedulers = [
            sch.ConstantLR(0.1),
            sch.StepLR(0.1),
            sch.CosineAnnealingLR(0.1, t_max=10),
            sch.WarmupCosineLR(0.1, warmup_steps=2, total_steps=10),
        ]
        for s in schedulers:
            for bad in (0, -1, 1.5, True, "1"):
                with self.assertRaises(sch.SchedulerError):
                    s.lr_at(bad)

    def test_base_lr_must_be_positive_and_finite(self):
        for bad in (0.0, -0.1, float("nan"), float("inf"), "abc"):
            with self.assertRaises(sch.SchedulerError):
                sch.ConstantLR(bad)
            with self.assertRaises(sch.SchedulerError):
                sch.CosineAnnealingLR(bad, t_max=10)

    def test_config_starts_with_base_lr(self):
        s = sch.WarmupCosineLR(0.1, warmup_steps=25, total_steps=400, min_lr=0.001)
        cfg = s.config
        self.assertEqual(cfg["base_lr"], 0.1)
        self.assertEqual(cfg["warmup_steps"], 25)
        self.assertEqual(cfg["total_steps"], 400)
        self.assertEqual(cfg["min_lr"], 0.001)


if __name__ == "__main__":
    unittest.main()
