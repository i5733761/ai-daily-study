"""Day 16 - 라우팅 기초 테스트: softmax · top-k · 부하 지표 · aux · capacity · expert-choice.

    python3 -m pytest day16 -q
    python3 -m unittest discover -s day16 -t . -v
"""

from __future__ import annotations

import math
import random
import unittest

try:  # 패키지로 import 될 때
    from . import moe
except ImportError:  # 폴더 안에서 단독 실행될 때
    import moe  # type: ignore[no-redef]


class TestSoftmax(unittest.TestCase):
    def test_basic_and_symmetry(self):
        p = moe.softmax([0.0, 0.0, 0.0])
        for v in p:
            self.assertAlmostEqual(v, 1.0 / 3.0, places=15)
        q = moe.softmax([0.0, math.log(3.0)])
        self.assertAlmostEqual(q[0], 0.25, places=15)
        self.assertAlmostEqual(q[1], 0.75, places=15)
        self.assertAlmostEqual(sum(q), 1.0, places=15)

    def test_stability_large_logits(self):
        p = moe.softmax([1000.0, 999.0])
        self.assertTrue(all(math.isfinite(v) for v in p))
        self.assertAlmostEqual(p[0], math.e / (1.0 + math.e), places=12)
        p2 = moe.softmax([-1000.0, -1001.0])
        self.assertAlmostEqual(p2[0], math.e / (1.0 + math.e), places=12)

    def test_monotone_and_shift_invariance(self):
        a = moe.softmax([1.0, 2.0, 3.0])
        b = moe.softmax([11.0, 12.0, 13.0])
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=12)
        self.assertLess(a[0], a[1])
        self.assertLess(a[1], a[2])

    def test_invalid(self):
        with self.assertRaises(moe.MoEError):
            moe.softmax([])
        with self.assertRaises(moe.MoEError):
            moe.softmax([1.0, float("nan")])
        with self.assertRaises(moe.MoEError):
            moe.softmax([1.0, float("inf")])
        with self.assertRaises(moe.MoEError):
            moe.softmax([1.0, True])  # type: ignore[list-item]

    def test_softmax_rows(self):
        rows = moe.softmax_rows([[0.0, 0.0], [1.0, 0.0]])
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0][0], 0.5, places=15)
        self.assertAlmostEqual(rows[1][0], math.e / (1.0 + math.e), places=12)
        with self.assertRaises(moe.MoEError):
            moe.softmax_rows([])
        with self.assertRaises(moe.MoEError):
            moe.softmax_rows([[0.0], [0.0, 0.0]])


class TestTopK(unittest.TestCase):
    def test_indices_descending_with_tie_break(self):
        self.assertEqual(moe.top_k_indices([1.0, 3.0, 3.0, 2.0], 2), [1, 2])
        self.assertEqual(moe.top_k_indices([0.0, 0.0, 0.0], 1), [0])
        self.assertEqual(moe.top_k_indices([5.0, 1.0, 4.0], 3), [0, 2, 1])
        self.assertEqual(moe.top_k_indices([5.0, 1.0, 4.0], 1), [0])

    def test_indices_invalid(self):
        with self.assertRaises(moe.MoEError):
            moe.top_k_indices([1.0, 2.0], 3)
        with self.assertRaises(moe.MoEError):
            moe.top_k_indices([1.0, 2.0], 0)
        with self.assertRaises(moe.MoEError):
            moe.top_k_indices([1.0, 2.0], True)  # type: ignore[arg-type]
        with self.assertRaises(moe.MoEError):
            moe.top_k_indices([], 1)

    def test_select_top_k_raw_weights(self):
        probs = [[0.1, 0.6, 0.3], [0.5, 0.4, 0.1]]
        indices, weights = moe.select_top_k(probs, 2, renormalize=False)
        self.assertEqual(indices, [[1, 2], [0, 1]])
        self.assertEqual(weights, [[0.6, 0.3], [0.5, 0.4]])

    def test_select_top_k_renormalized_weights(self):
        probs = [[0.1, 0.6, 0.3], [0.5, 0.4, 0.1]]
        indices, weights = moe.select_top_k(probs, 2, renormalize=True)
        self.assertEqual(indices, [[1, 2], [0, 1]])
        self.assertAlmostEqual(sum(weights[0]), 1.0, places=15)
        self.assertAlmostEqual(weights[0][0], 0.6 / 0.9, places=15)
        self.assertAlmostEqual(weights[1][1], 0.4 / 0.9, places=15)

    def test_select_top_k_k1_renormalized_is_one(self):
        probs = [[0.1, 0.6, 0.3], [0.5, 0.4, 0.1]]
        indices, weights = moe.select_top_k(probs, 1, renormalize=True)
        self.assertEqual(indices, [[1], [0]])
        self.assertEqual(weights, [[1.0], [1.0]])

    def test_select_top_k_invalid(self):
        with self.assertRaises(moe.MoEError):
            moe.select_top_k([[0.5, 0.5]], 3)
        with self.assertRaises(moe.MoEError):
            moe.select_top_k([[0.5, -0.5]], 1)
        with self.assertRaises(moe.MoEError):
            moe.select_top_k([[0.0, 0.0]], 1, renormalize=True)
        with self.assertRaises(moe.MoEError):
            moe.select_top_k([], 1)


class TestLoadMetrics(unittest.TestCase):
    def test_load_counts_and_fractions(self):
        indices = [[0, 1], [1, 2], [2, 3]]
        self.assertEqual(moe.load_counts(indices, 4), [1, 2, 2, 1])
        self.assertEqual(moe.load_fractions(indices, 4), [1 / 6, 2 / 6, 2 / 6, 1 / 6])
        with self.assertRaises(moe.MoEError):
            moe.load_counts([[0], [4]], 4)
        with self.assertRaises(moe.MoEError):
            moe.load_counts([[-1]], 4)
        with self.assertRaises(moe.MoEError):
            moe.load_fractions([], 4)

    def test_mean_gate_probs(self):
        probs = [[0.5, 0.5], [1.0, 0.0]]
        self.assertEqual(moe.mean_gate_probs(probs), [0.75, 0.25])
        with self.assertRaises(moe.MoEError):
            moe.mean_gate_probs([])

    def test_load_metrics_uniform(self):
        m = moe.load_metrics([25, 25, 25, 25])
        self.assertAlmostEqual(m["max_share"], 0.25, places=12)
        self.assertAlmostEqual(m["cv"], 0.0, places=12)
        self.assertAlmostEqual(m["normalized_entropy"], 1.0, places=12)
        self.assertAlmostEqual(m["effective_experts"], 4.0, places=12)
        self.assertEqual(m["dead_experts"], 0)
        self.assertAlmostEqual(m["entropy"], math.log(4), places=12)

    def test_load_metrics_collapsed(self):
        m = moe.load_metrics([100, 0, 0, 0])
        self.assertEqual(m["max_share"], 1.0)
        self.assertEqual(m["min_share"], 0.0)
        self.assertAlmostEqual(m["effective_experts"], 1.0, places=12)
        self.assertAlmostEqual(m["normalized_entropy"], 0.0, places=12)
        self.assertEqual(m["dead_experts"], 3)

    def test_load_metrics_with_probs_adds_aux(self):
        probs = [[0.5, 0.5], [0.5, 0.5]]
        indices = [[0], [0]]
        m = moe.load_metrics([2, 0], probs, indices)
        self.assertIn("aux", m)
        self.assertAlmostEqual(m["aux"], 1.0, places=12)  # P 균일 → aux=1
        self.assertEqual(m["mean_gate_probs"], [0.5, 0.5])

    def test_load_metrics_invalid(self):
        with self.assertRaises(moe.MoEError):
            moe.load_metrics([])
        with self.assertRaises(moe.MoEError):
            moe.load_metrics([0, 0])
        with self.assertRaises(moe.MoEError):
            moe.load_metrics([3, -1])
        single = moe.load_metrics([5])
        self.assertAlmostEqual(single["normalized_entropy"], 1.0, places=12)


class TestAuxLoss(unittest.TestCase):
    def test_uniform_is_minimum_one(self):
        e = 8
        n = 64
        probs = [[1.0 / e] * e for _ in range(n)]
        indices = [[t % e] for t in range(n)]
        self.assertAlmostEqual(moe.load_balancing_aux(probs, indices), 1.0, places=12)
        self.assertAlmostEqual(moe.load_balancing_aux(probs, indices, alpha=0.5), 0.5, places=12)
        self.assertAlmostEqual(moe.load_balancing_aux(probs, indices, alpha=0.0), 0.0, places=12)

    def test_collapsed_is_e(self):
        e = 8
        probs = [[1.0] + [0.0] * (e - 1) for _ in range(16)]
        indices = [[0] for _ in range(16)]
        self.assertAlmostEqual(moe.load_balancing_aux(probs, indices), float(e), places=12)

    def test_uniform_probs_collapsed_assignment_stays_one(self):
        e = 4
        probs = [[0.25] * e for _ in range(8)]
        indices = [[0] for _ in range(8)]
        self.assertAlmostEqual(moe.load_balancing_aux(probs, indices), 1.0, places=12)

    def test_concentrated_assignment_split_prob(self):
        e = 4
        probs = [[0.5, 0.5, 0.0, 0.0] for _ in range(8)]
        indices = [[0] for _ in range(8)]
        self.assertAlmostEqual(moe.load_balancing_aux(probs, indices), 2.0, places=12)

    def test_aux_invalid(self):
        with self.assertRaises(moe.MoEError):
            moe.load_balancing_aux([[0.5, 0.5]], [[0]], alpha=-0.1)
        with self.assertRaises(moe.MoEError):
            moe.load_balancing_aux([[0.5, 0.5]], [[0], [1]])

    def test_aux_grad_per_token_formula(self):
        probs = [[0.5, 0.3, 0.2], [0.2, 0.5, 0.3]]
        indices = [[0], [1]]
        f = [0.5, 0.5, 0.0]
        g = moe.aux_grad_per_token(probs, indices, alpha=1.0)
        self.assertEqual(len(g), 2)
        for t in range(2):
            for i in range(3):
                self.assertAlmostEqual(g[t][i], 3 * f[i] / 2, places=12)
        g0 = moe.aux_grad_per_token(probs, indices, alpha=0.0)
        self.assertTrue(all(v == 0.0 for row in g0 for v in row))

    def test_aux_gate_gradient_matches_finite_difference(self):
        rng = random.Random(11)
        n, d, e = 6, 3, 4
        X = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(n)]
        W = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(e)]
        W[0][0] += 2.0

        def aux_from_gate(gate: list[list[float]]) -> float:
            probs, indices, _ = moe.gate_route(gate, X, top_k=1, renormalize=False)
            return moe.load_balancing_aux(probs, indices, 1.0)

        probs, indices, _ = moe.gate_route(W, X, top_k=1, renormalize=False)
        grad = moe.aux_gate_gradient(probs, indices, X, alpha=1.0)
        eps = 1e-6
        for i in range(e):
            for j in range(d):
                orig = W[i][j]
                W[i][j] = orig + eps
                lp = aux_from_gate(W)
                W[i][j] = orig - eps
                lm = aux_from_gate(W)
                W[i][j] = orig
                self.assertAlmostEqual((lp - lm) / (2 * eps), grad[i][j], places=5)

    def test_aux_gate_gradient_zero_when_balanced(self):
        e = 4
        n = 8
        X = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]] * 2
        W = [[0.0, 0.0] for _ in range(e)]  # 로짓 모두 0 → probs 균일, 배정도 균일하게 순환
        positions = [[t % e] for t in range(n)]
        probs = [[0.25] * e for _ in range(n)]
        grad = moe.aux_gate_gradient(probs, positions, X, alpha=1.0)
        for row in grad:
            for v in row:
                self.assertAlmostEqual(v, 0.0, places=12)
        # 반대로 f가 한 곳에 몰리면(동점 붕괴) 기울기는 0이 아니다: expert 0 쪽 로짓이 내려간다
        collapsed = [[0] for _ in range(n)]
        grad_collapsed = moe.aux_gate_gradient(probs, collapsed, X, alpha=1.0)
        self.assertTrue(any(abs(v) > 1e-9 for row in grad_collapsed for v in row))

    def test_gate_route_shapes_and_sums(self):
        gate = [[1.0, 0.0], [0.0, 1.0]]
        X = [[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]
        probs, indices, weights = moe.gate_route(gate, X, top_k=1, renormalize=False)
        self.assertEqual(len(probs), 3)
        for row in probs:
            self.assertAlmostEqual(sum(row), 1.0, places=15)
        self.assertEqual(indices, [[0], [1], [0]])
        self.assertEqual(len(weights), 3)


class TestCapacity(unittest.TestCase):
    def test_compute_capacity_ceil(self):
        self.assertEqual(moe.compute_capacity(1024, 8, 1, 1.0), 128)
        self.assertEqual(moe.compute_capacity(1024, 8, 1, 1.1), 141)  # 140.8 → 141
        self.assertEqual(moe.compute_capacity(1000, 8, 2, 1.25), 313)  # 312.5 → 313
        self.assertEqual(moe.compute_capacity(1, 8, 1, 1.0), 1)
        self.assertEqual(moe.compute_capacity(1024, 8, 2, 1.0), 256)

    def test_compute_capacity_invalid(self):
        with self.assertRaises(moe.MoEError):
            moe.compute_capacity(0, 8, 1, 1.0)
        with self.assertRaises(moe.MoEError):
            moe.compute_capacity(10, 8, 1, 0.0)
        with self.assertRaises(moe.MoEError):
            moe.compute_capacity(10, 8, 1, -1.0)
        with self.assertRaises(moe.MoEError):
            moe.compute_capacity(10, 8, 1.0, 1.0)  # type: ignore[arg-type]

    def test_dispatch_first_policy_keeps_earliest(self):
        probs = [[0.5, 0.4, 0.1]] * 4
        indices = [[0], [1], [0], [1]]
        dispatch = moe.token_choice_dispatch(indices, probs, capacity=1, policy="first")
        self.assertEqual(dispatch["kept"], [[True], [True], [False], [False]])
        self.assertEqual(dispatch["drop_total"], 2)
        self.assertEqual(dispatch["drops_per_expert"], [1, 1, 0])
        self.assertAlmostEqual(dispatch["drop_rate"], 0.5, places=12)
        self.assertEqual(dispatch["tokens_fully_dropped"], 2)

    def test_dispatch_highest_prob_policy(self):
        probs = [[0.2, 0.8], [0.9, 0.1], [0.6, 0.4], [0.3, 0.7]]
        indices = [[1], [0], [0], [1]]
        dispatch = moe.token_choice_dispatch(indices, probs, capacity=1, policy="highest_prob")
        # expert 0: tokens 1(0.9), 2(0.6) → token 1 kept; expert 1: tokens 0(0.8), 3(0.7) → token 0 kept
        self.assertEqual(dispatch["kept"], [[True], [True], [False], [False]])

    def test_dispatch_random_policy_deterministic(self):
        probs = [[0.5, 0.5]] * 8
        indices = [[0], [0], [1], [1], [0], [1], [0], [1]]
        a = moe.token_choice_dispatch(indices, probs, 2, "random", rng=random.Random(3))
        b = moe.token_choice_dispatch(indices, probs, 2, "random", rng=random.Random(3))
        self.assertEqual(a["kept"], b["kept"])
        self.assertEqual(a["kept_total"], 4)
        self.assertEqual(a["drop_total"], 4)

    def test_dispatch_no_drops_when_capacity_large(self):
        probs = [[0.5, 0.5]] * 8
        indices = [[0], [1]] * 4
        dispatch = moe.token_choice_dispatch(indices, probs, capacity=10, policy="first")
        self.assertEqual(dispatch["drop_total"], 0)
        self.assertEqual(dispatch["kept_total"], 8)
        self.assertTrue(all(flag for row in dispatch["kept"] for flag in row))

    def test_dispatch_multi_slot_and_partial_drop(self):
        probs = [[0.5, 0.3, 0.2]] * 3
        indices = [[0, 1], [0, 1], [0, 1]]
        dispatch = moe.token_choice_dispatch(indices, probs, capacity=2, policy="first")
        # expert 0: tokens 0,1 kept, token 2 dropped; expert 1: tokens 0,1 kept, token 2 dropped
        self.assertEqual(dispatch["kept"], [[True, True], [True, True], [False, False]])
        self.assertEqual(dispatch["tokens_fully_dropped"], 1)
        self.assertEqual(dispatch["kept_total"], 4)

    def test_dispatch_invalid(self):
        with self.assertRaises(moe.MoEError):
            moe.token_choice_dispatch([[0]], [[0.5, 0.5]], 1, policy="bogus")
        with self.assertRaises(moe.MoEError):
            moe.token_choice_dispatch([[0]], [[0.5, 0.5]], 1, policy="random")
        with self.assertRaises(moe.MoEError):
            moe.token_choice_dispatch([[2]], [[0.5, 0.5]], 1)
        with self.assertRaises(moe.MoEError):
            moe.token_choice_dispatch([[0]], [[0.5, 0.5]], 0)
        ok = moe.token_choice_dispatch([[0]], [[0.5, 0.5]], 1, policy="first")
        self.assertEqual(ok["drop_total"], 0)

    def test_dispatch_counts(self):
        probs = [[0.5, 0.5]] * 3
        indices = [[0], [1], [0]]
        dispatch = moe.token_choice_dispatch(indices, probs, 1, "first")
        self.assertEqual(dispatch["assignments_total"], 3)
        self.assertEqual(dispatch["kept_total"], 2)
        self.assertEqual(dispatch["tokens_fully_dropped"], 1)

    def test_expert_choice(self):
        probs = [[0.1, 0.9], [0.8, 0.2], [0.7, 0.3], [0.4, 0.6]]
        ec = moe.expert_choice_route(probs, capacity=2)
        # expert 0: tokens 1(0.8), 2(0.7); expert 1: tokens 0(0.9), 3(0.6)
        self.assertEqual(ec["assignments"], [[1], [0], [0], [1]])
        self.assertEqual(ec["counts"], [2, 2])
        self.assertEqual(ec["total_assignments"], 4)
        self.assertEqual(ec["coverage_rate"], 1.0)
        self.assertAlmostEqual(ec["mean_experts_per_token"], 1.0, places=12)
        self.assertEqual(ec["max_experts_per_token"], 1)
        self.assertEqual(ec["zero_expert_tokens"], 0)

    def test_expert_choice_overflow_and_zero_coverage(self):
        probs = [[0.5, 0.5]] * 6
        ec = moe.expert_choice_route(probs, capacity=1)
        self.assertEqual(ec["total_assignments"], 2)
        # 동점 tie-break로 두 expert 모두 token 0을 고른다 → 커버된 토큰은 1/6
        self.assertEqual(ec["coverage_rate"], 1 / 6)
        self.assertEqual(ec["zero_expert_tokens"], 5)
        self.assertEqual(ec["max_experts_per_token"], 2)
        clamped = moe.expert_choice_route(probs, capacity=100)
        self.assertEqual(clamped["capacity"], 6)
        self.assertEqual(clamped["total_assignments"], 12)
        self.assertEqual(clamped["max_experts_per_token"], 2)

    def test_expert_choice_invalid(self):
        with self.assertRaises(moe.MoEError):
            moe.expert_choice_route([], 1)
        with self.assertRaises(moe.MoEError):
            moe.expert_choice_route([[0.5, 0.5]], 0)

    def test_binomial_overflow_expectation(self):
        self.assertEqual(moe.binomial_overflow_expectation(10, 0.5, 10), 0.0)
        self.assertEqual(moe.binomial_overflow_expectation(10, 0.5, 20), 0.0)
        expected = (1 * 210 + 2 * 120 + 3 * 45 + 4 * 10 + 5 * 1) / 1024
        self.assertAlmostEqual(moe.binomial_overflow_expectation(10, 0.5, 5), expected, places=12)
        with self.assertRaises(moe.MoEError):
            moe.binomial_overflow_expectation(10, 0.0, 5)
        with self.assertRaises(moe.MoEError):
            moe.binomial_overflow_expectation(10, 1.0, 5)
        with self.assertRaises(moe.MoEError):
            moe.binomial_overflow_expectation(10, 0.5, 0)


if __name__ == "__main__":
    unittest.main()
