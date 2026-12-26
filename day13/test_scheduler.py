"""Day 13 - Continuous batching / static batching 시뮬레이터 · 워크로드 생성 테스트.

    python3 -m pytest day13 -q
    python3 -m unittest discover -s day13 -t . -v
"""

from __future__ import annotations

import math
import random
import unittest

try:  # 패키지로 import 될 때
    from . import scheduler as sc
except ImportError:  # 폴더 안에서 단독 실행될 때
    import scheduler as sc  # type: ignore[no-redef]


def _req(rid: int, arrival: int, length: int) -> sc.Request:
    return sc.Request(rid, arrival, length)


class TestStatistics(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(sc.mean([1, 2, 3]), 2.0)
        with self.assertRaises(sc.SchedulerError):
            sc.mean([])

    def test_percentile_linear(self):
        values = [1, 2, 3, 4]
        self.assertEqual(sc.percentile(values, 0.0), 1.0)
        self.assertEqual(sc.percentile(values, 1.0), 4.0)
        self.assertEqual(sc.percentile(values, 0.5), 2.5)
        self.assertEqual(sc.percentile(values, 0.25), 1.75)
        self.assertEqual(sc.percentile([7], 0.9), 7.0)
        self.assertAlmostEqual(sc.percentile([1, 2, 3, 4], 0.95), 3.85, places=12)
        with self.assertRaises(sc.SchedulerError):
            sc.percentile([], 0.5)
        for bad in (-0.1, 1.1):
            with self.assertRaises(sc.SchedulerError):
                sc.percentile(values, bad)


class TestWorkload(unittest.TestCase):
    def test_lognormal_lengths_deterministic_and_bounded(self):
        a = sc.lognormal_lengths(50, seed=2026, median=200.0, sigma=0.9, low=8, high=1024)
        b = sc.lognormal_lengths(50, seed=2026, median=200.0, sigma=0.9, low=8, high=1024)
        c = sc.lognormal_lengths(50, seed=2027, median=200.0, sigma=0.9, low=8, high=1024)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 50)
        self.assertTrue(all(isinstance(x, int) and 8 <= x <= 1024 for x in a))

    def test_lognormal_lengths_clipping(self):
        tiny = sc.lognormal_lengths(30, seed=1, median=1.0, sigma=0.1, low=8, high=1024)
        self.assertEqual(set(tiny), {8})  # 전부 하한으로 잘림
        huge = sc.lognormal_lengths(30, seed=1, median=1e9, sigma=0.1, low=8, high=1024)
        self.assertEqual(set(huge), {1024})

    def test_lognormal_validation(self):
        with self.assertRaises(sc.SchedulerError):
            sc.lognormal_lengths(0, 1)
        with self.assertRaises(sc.SchedulerError):
            sc.lognormal_lengths(5, 1, median=0.0)
        with self.assertRaises(sc.SchedulerError):
            sc.lognormal_lengths(5, 1, sigma=-1.0)
        with self.assertRaises(sc.SchedulerError):
            sc.lognormal_lengths(5, 1, low=0)
        with self.assertRaises(sc.SchedulerError):
            sc.lognormal_lengths(5, 1, low=10, high=5)
        with self.assertRaises(sc.SchedulerError):
            sc.lognormal_lengths(5, 1.5)  # type: ignore[arg-type]
        with self.assertRaises(sc.SchedulerError):
            sc.lognormal_lengths(5, True)  # type: ignore[arg-type]

    def test_poisson_arrivals(self):
        arrivals = sc.poisson_arrivals(0.1, 200, seed=99)
        self.assertEqual(arrivals, sc.poisson_arrivals(0.1, 200, seed=99))
        self.assertTrue(all(isinstance(x, int) and 0 <= x < 200 for x in arrivals))
        self.assertEqual(arrivals, sorted(arrivals))
        # rate 0.1 × 200스텝 ≈ 20개
        self.assertGreater(len(arrivals), 5)
        self.assertLess(len(arrivals), 45)
        self.assertEqual(sc.poisson_arrivals(1e-9, 10, seed=1), [])
        with self.assertRaises(sc.SchedulerError):
            sc.poisson_arrivals(0.0, 10, seed=1)
        with self.assertRaises(sc.SchedulerError):
            sc.poisson_arrivals(0.1, 0, seed=1)
        with self.assertRaises(sc.SchedulerError):
            sc.poisson_arrivals(0.1, 10, seed=1.0)  # type: ignore[arg-type]

    def test_make_requests_and_validation(self):
        requests = sc.make_requests([3, 5], [0, 2])
        self.assertEqual(requests, [sc.Request(0, 0, 3), sc.Request(1, 2, 5)])
        with self.assertRaises(sc.SchedulerError):
            sc.make_requests([3], [0, 1])
        with self.assertRaises(sc.SchedulerError):
            sc.make_requests([0], [0])
        with self.assertRaises(sc.SchedulerError):
            sc.make_requests([3], [-1])
        self.assertEqual(sc.validate_requests([], 4), [])
        with self.assertRaises(sc.SchedulerError):
            sc.validate_requests(requests, 0)
        with self.assertRaises(sc.SchedulerError):
            sc.validate_requests([_req(0, 0, 1), _req(0, 1, 2)], 2)  # 중복 id
        with self.assertRaises(sc.SchedulerError):
            sc.validate_requests([_req(0, 0, 0)], 2)
        with self.assertRaises(sc.SchedulerError):
            sc.validate_requests([_req(0, -1, 1)], 2)
        with self.assertRaises(sc.SchedulerError):
            sc.validate_requests(["not a request"], 2)  # type: ignore[list-item]


class TestStaticBatching(unittest.TestCase):
    def test_hand_example(self):
        requests = sc.make_requests([3, 1, 2, 4], [0, 0, 0, 0])
        result = sc.simulate_static(requests, 2)
        self.assertEqual(result.policy, "static")
        self.assertEqual(result.max_batch, 2)
        # 배치1 [3, 1] → 3스텝(최댓값 3), 배치2 [2, 4] → 4스텝(최댓값 4)
        self.assertEqual(result.steps, 7)
        self.assertEqual(result.completed, 4)
        self.assertEqual(result.total_tokens, 10)
        self.assertEqual(result.admits, {0: 0, 1: 0, 2: 3, 3: 3})
        self.assertEqual(result.latencies, {0: 3, 1: 1, 2: 5, 3: 7})
        self.assertEqual(result.latency_list(), [3, 1, 5, 7])
        self.assertAlmostEqual(result.throughput, 10 / 7, places=15)
        self.assertAlmostEqual(result.slot_occupancy, 10 / 14, places=15)
        self.assertEqual(result.wait_list(), [0, 0, 3, 3])

    def test_single_batch_waits_for_longest(self):
        requests = sc.make_requests([1, 10, 2], [0, 0, 0])
        result = sc.simulate_static(requests, 8)
        self.assertEqual(result.steps, 10)  # 셋 다 한 배치 → 최장 10스텝
        self.assertEqual(result.latencies, {0: 1, 1: 10, 2: 2})
        self.assertEqual([result.admits[i] for i in range(3)], [0, 0, 0])

    def test_arrivals_wait_for_batch_boundary(self):
        # 배치1(요청0, 길이 5)은 스텝 0..4. 스텝 3에 도착한 요청1은 배치가 끝난 스텝 5부터.
        requests = sc.make_requests([5, 2], [0, 3])
        result = sc.simulate_static(requests, 4)  # 용량 4라 요청0 혼자 시작
        self.assertEqual(result.steps, 7)
        self.assertEqual(result.admits, {0: 0, 1: 5})
        self.assertEqual(result.latencies, {0: 5, 1: 4})

    def test_batch_formed_only_from_arrived_requests(self):
        # 스텝 0에 하나만 도착 → 하나짜리 배치(용량 4라도). 스텝 1에 도착한 요청은 그 배치가 끝난 뒤.
        requests = sc.make_requests([3, 3, 1], [0, 1, 1])
        result = sc.simulate_static(requests, 4)
        self.assertEqual(result.admits, {0: 0, 1: 3, 2: 3})
        self.assertEqual(result.steps, 3 + 3)  # 배치 [0] (3스텝) + 배치 [1, 2] (3스텝)
        self.assertEqual(result.latencies, {0: 3, 1: 5, 2: 3})

    def test_empty(self):
        result = sc.simulate_static([], 4)
        self.assertEqual(result.steps, 0)
        self.assertEqual(result.completed, 0)
        self.assertEqual(result.throughput, 0.0)
        self.assertEqual(result.slot_occupancy, 0.0)
        self.assertEqual(result.summary()["mean_latency"], 0.0)

    def test_summary(self):
        result = sc.simulate_static(sc.make_requests([3, 1, 2, 4], [0, 0, 0, 0]), 2)
        summary = result.summary()
        for key in ("steps", "completed", "total_tokens", "throughput_tokens_per_step", "slot_occupancy",
                    "mean_latency", "p50_latency", "p95_latency", "max_latency", "mean_wait", "max_wait"):
            self.assertIn(key, summary)
        self.assertEqual(summary["steps"], result.steps)
        self.assertAlmostEqual(summary["mean_latency"], (3 + 1 + 5 + 7) / 4, places=15)
        self.assertEqual(summary["max_latency"], 7)
        self.assertEqual(summary["max_wait"], 3)


class TestContinuousBatching(unittest.TestCase):
    def test_hand_example(self):
        requests = sc.make_requests([3, 1, 2, 4], [0, 0, 0, 0])
        result = sc.simulate_continuous(requests, 2)
        self.assertEqual(result.policy, "continuous")
        # t=0: [0,1] → 요청1 완료(스텝1). t=1: 요청2 합류. t=2 끝나고 t=3: 요청3 합류.
        self.assertEqual(result.admits, {0: 0, 1: 0, 2: 1, 3: 3})
        self.assertEqual(result.latencies, {0: 3, 1: 1, 2: 3, 3: 7})
        self.assertEqual(result.steps, 7)
        self.assertAlmostEqual(result.slot_occupancy, 10 / (7 * 2), places=15)
        self.assertEqual(result.wait_list(), [0, 0, 1, 3])

    def test_hand_example_with_earlier_finish(self):
        # 길이 2인 요청이 빨리 끝나면 같은 스텝에 다음 요청이 들어와 연속으로 흐른다
        requests = sc.make_requests([2, 1, 3], [0, 0, 0])
        result = sc.simulate_continuous(requests, 2)
        # t=0: [0,1], 요청1(t=1) 완료. t=1: 요청2 합류(짝이 빠져서). t=2: 요청0 완료. t=3: 요청2 완료
        # admit: req2 at t=1 → latency = (1+3)-0 = 4
        self.assertEqual(result.admits, {0: 0, 1: 0, 2: 1})
        self.assertEqual(result.latencies, {0: 2, 1: 1, 2: 4})
        self.assertEqual(result.steps, 4)
        static = sc.simulate_static(requests, 2)
        self.assertEqual(static.steps, 2 + 3)  # 배치1 [2,1] 2스텝 + 배치2 [3] 3스텝
        self.assertEqual(static.latencies, {0: 2, 1: 1, 2: 5})

    def test_never_exceeds_capacity_and_respects_length(self):
        lengths = sc.lognormal_lengths(40, seed=3, median=40.0, sigma=0.8, low=1, high=200)
        requests = sc.make_requests(lengths, [0] * 40)
        for max_batch in (1, 3, 8, 40):
            result = sc.simulate_continuous(requests, max_batch)
            self.assertEqual(result.completed, 40)
            self.assertEqual(set(result.latencies), set(range(40)))
            for i, length in enumerate(lengths):
                self.assertGreaterEqual(result.latencies[i], length)
                self.assertEqual(result.latencies[i], result.admits[i] + length - 0)
            active = None
            for step in range(result.steps):
                active = sum(1 for i in range(40) if result.admits[i] <= step < result.admits[i] + lengths[i])
                self.assertLessEqual(active, max_batch)

    def test_capacity_one_matches_static(self):
        lengths = sc.lognormal_lengths(20, seed=11, median=20.0, sigma=0.7, low=1, high=100)
        requests = sc.make_requests(lengths, [0] * 20)
        static = sc.simulate_static(requests, 1)
        cont = sc.simulate_continuous(requests, 1)
        self.assertEqual(static.steps, cont.steps)
        self.assertEqual(static.admits, cont.admits)
        self.assertEqual(static.latencies, cont.latencies)

    def test_capacity_all_matches_static(self):
        lengths = sc.lognormal_lengths(20, seed=11, median=20.0, sigma=0.7, low=1, high=100)
        requests = sc.make_requests(lengths, [0] * 20)
        static = sc.simulate_static(requests, 20)
        cont = sc.simulate_continuous(requests, 20)
        self.assertEqual(static.steps, cont.steps)
        self.assertEqual(static.latencies, cont.latencies)

    def test_arrivals_jump_when_idle(self):
        requests = sc.make_requests([2, 3], [5, 1])
        result = sc.simulate_continuous(requests, 4)
        # 스텝 1 도착(req1) → 1..3 (3스텝, 완료 4). 스텝 5 도착(req0) → 완료 7
        self.assertEqual(result.admits, {1: 1, 0: 5})
        self.assertEqual(result.latencies, {1: 3, 0: 2})
        self.assertEqual(result.steps, 7)
        self.assertEqual(result.wait_list(), [0, 0])  # arrive→admit 0 (각자 도착하자마자)

    def test_empty(self):
        result = sc.simulate_continuous([], 4)
        self.assertEqual(result.steps, 0)
        self.assertEqual(result.completed, 0)
        self.assertEqual(result.throughput, 0.0)
        self.assertEqual(result.latency_list(), [])

    def test_continuous_beats_static_at_mid_batch(self):
        lengths = sc.lognormal_lengths(64, seed=2026, median=100.0, sigma=0.9, low=4, high=512)
        requests = sc.make_requests(lengths, [0] * 64)
        static = sc.simulate_static(requests, 8)
        cont = sc.simulate_continuous(requests, 8)
        self.assertLess(cont.steps, static.steps)
        self.assertGreater(cont.slot_occupancy, static.slot_occupancy)
        self.assertEqual(cont.total_tokens, static.total_tokens)
        self.assertEqual(sum(lengths), cont.total_tokens)


class TestCompletionCurve(unittest.TestCase):
    def test_curve_monotone_and_ends_at_completed(self):
        lengths = sc.lognormal_lengths(16, seed=5, median=30.0, sigma=0.8, low=3, high=100)
        requests = sc.make_requests(lengths, [0] * 16)
        for simulator in (sc.simulate_static, sc.simulate_continuous):
            result = simulator(requests, 4)
            curve = sc.completion_curve(result, stride=7)
            self.assertEqual(curve[0], (0, 0))
            self.assertEqual(curve[-1], (result.steps, 16))
            counts = [c for _, c in curve]
            steps = [s for s, _ in curve]
            self.assertEqual(counts, sorted(counts))
            self.assertEqual(steps, sorted(steps))
            self.assertEqual(len(set(steps)), len(steps))

    def test_curve_validation_and_empty(self):
        result = sc.simulate_static([], 4)
        self.assertEqual(sc.completion_curve(result), [(0, 0)])
        with self.assertRaises(sc.SchedulerError):
            sc.completion_curve(result, stride=0)


if __name__ == "__main__":
    unittest.main()
