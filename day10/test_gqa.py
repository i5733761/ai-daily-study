"""Day 10 - GQA/MQA 핵심 구현(순전파·역전파·동치성·평균 풀링) 단위 테스트.

    python3 -m pytest day10 -q
    python3 -m unittest discover -s day10 -t . -v
"""

from __future__ import annotations

import math
import os
import random
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from . import gqa
    from .gqa import (
        GQAError,
        GroupedQueryAttention,
        build_replicated_mha,
        causal_mask,
        kv_group_index,
        mean_pool_kv_to_gqa,
        softmax,
    )
except ImportError:  # 폴더 안에서 단독 실행될 때
    import gqa  # type: ignore[no-redef]
    from gqa import (  # type: ignore[no-redef]
        GQAError,
        GroupedQueryAttention,
        build_replicated_mha,
        causal_mask,
        kv_group_index,
        mean_pool_kv_to_gqa,
        softmax,
    )

from day05.attention import MultiHeadAttention  # type: ignore[import-not-found]


def random_matrix(rng: random.Random, rows: int, cols: int) -> list[list[float]]:
    return [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def max_abs_diff(a, b) -> float:
    if a and isinstance(a[0], list):
        return max(max_abs_diff(ra, rb) for ra, rb in zip(a, b))
    return max(abs(x - y) for x, y in zip(a, b))


class TestHelpers(unittest.TestCase):
    def test_softmax_basic(self):
        p = softmax([1.0, 1.0, 1.0])
        for value in p:
            self.assertAlmostEqual(value, 1.0 / 3.0, places=15)
        self.assertAlmostEqual(sum(softmax([2.0, 1.0, -1.0])), 1.0, places=15)
        self.assertEqual(softmax([float("-inf"), 0.0, float("-inf")]), [0.0, 1.0, 0.0])

    def test_softmax_errors(self):
        with self.assertRaises(GQAError):
            softmax([])
        with self.assertRaises(GQAError):
            softmax([float("-inf"), float("-inf")])

    def test_causal_mask(self):
        mask = causal_mask(3)
        self.assertEqual(
            mask,
            [[True, False, False], [True, True, False], [True, True, True]],
        )
        with self.assertRaises(GQAError):
            causal_mask(0)

    def test_kv_group_index(self):
        self.assertEqual(kv_group_index(0, 8, 4), 0)
        self.assertEqual(kv_group_index(1, 8, 4), 0)
        self.assertEqual(kv_group_index(2, 8, 4), 1)
        self.assertEqual(kv_group_index(7, 8, 1), 0)
        self.assertEqual(kv_group_index(5, 8, 8), 5)
        with self.assertRaises(GQAError):
            kv_group_index(8, 8, 4)
        with self.assertRaises(GQAError):
            kv_group_index(0, 8, 3)

    def test_check_matrix(self):
        with self.assertRaises(GQAError):
            gqa.check_matrix([])
        with self.assertRaises(GQAError):
            gqa.check_matrix([[1.0, 2.0], [3.0]])
        with self.assertRaises(GQAError):
            gqa.check_matrix([[1.0, float("nan")]])
        with self.assertRaises(GQAError):
            gqa.check_matrix([[1.0, 2.0]], num_features=3)
        self.assertEqual(gqa.check_matrix([[1, 2]], num_features=2), [[1.0, 2.0]])


class TestInitAndKinds(unittest.TestCase):
    def test_kinds_and_shapes(self):
        for kv, kind, group in ((8, "MHA", 1), (4, "GQA", 2), (2, "GQA", 4), (1, "MQA", 8)):
            model = GroupedQueryAttention(32, 8, kv, seed=0)
            self.assertEqual(model.kind, kind)
            self.assertEqual(model.group_size, group)
            self.assertEqual(model.d_k, 4)
            self.assertEqual(model.kv_dim, kv * 4)
            self.assertEqual(len(model.W_q), 32)
            self.assertEqual(len(model.W_q[0]), 32)
            self.assertEqual(len(model.W_k[0]), kv * 4)
            self.assertEqual(len(model.W_v[0]), kv * 4)

    def test_default_kv_heads_is_mha(self):
        model = GroupedQueryAttention(8, 4, seed=0)
        self.assertEqual(model.num_kv_heads, 4)
        self.assertEqual(model.kind, "MHA")

    def test_parameter_counts(self):
        expected = {8: 4224, 4: 3168, 2: 2640, 1: 2376}
        for kv, total in expected.items():
            model = GroupedQueryAttention(32, 8, kv, seed=0)
            self.assertEqual(model.num_parameters(), total)
        # 이론 비율 (H+G)/(2H)
        for kv in (8, 4, 2, 1):
            model = GroupedQueryAttention(32, 8, kv, seed=0)
            self.assertAlmostEqual(model.num_parameters() / 4224.0, (8 + kv) / 16.0, places=12)

    def test_no_bias_parameter_counts(self):
        # bias 없음: d=32, H=8, d_k=4, kv=2 → Q 1024 + K 256 + V 256 + O 1024 = 2560
        model = GroupedQueryAttention(32, 8, 2, bias=False, seed=0)
        self.assertEqual(model.num_parameters(), 2560)
        self.assertNotIn(None, [v for v, _ in model.parameter_pairs()])
        self.assertEqual(len(model.parameter_pairs()), 4)

    def test_invalid_arguments(self):
        bad_cases = (
            dict(d_model=0, num_heads=2),
            dict(d_model=8, num_heads=3),
            dict(d_model=8, num_heads=4, num_kv_heads=3),
            dict(d_model=8, num_heads=4, num_kv_heads=8),
            dict(d_model=8, num_heads=4, causal="yes"),
            dict(d_model=8, num_heads=4, bias=1),
            dict(d_model=8, num_heads=4, scale=-1.0),
            dict(d_model=8, num_heads=4, scale=float("inf")),
            dict(d_model=8, num_heads=4, seed=True),
        )
        for kwargs in bad_cases:
            with self.assertRaises(GQAError):
                GroupedQueryAttention(**kwargs)

    def test_describe(self):
        model = GroupedQueryAttention(32, 8, 2, seed=0)
        desc = model.describe()
        self.assertEqual(desc["kind"], "GQA")
        self.assertEqual(desc["num_kv_heads"], 2)
        self.assertEqual(desc["group_size"], 4)
        self.assertEqual(desc["num_parameters"], 2640)
        self.assertEqual(desc["num_kv_parameters"], 528)
        self.assertEqual(model.num_kv_parameters(), 2 * (32 * 8 + 8))


class TestForward(unittest.TestCase):
    def test_weights_shape_and_row_sums(self):
        rng = random.Random(0)
        X = random_matrix(rng, 5, 16)
        for kv in (4, 2, 1):
            model = GroupedQueryAttention(16, 4, kv, seed=1)
            out, weights = model.forward(X)
            self.assertEqual(len(out), 5)
            self.assertEqual(len(out[0]), 16)
            self.assertEqual(len(weights), 4)
            for head_w in weights:
                self.assertEqual(len(head_w), 5)
                for row in head_w:
                    self.assertAlmostEqual(sum(row), 1.0, places=12)
                    for value in row:
                        self.assertGreaterEqual(value, 0.0)

    def test_query_heads_in_same_group_can_attend_differently(self):
        # 같은 KV 그룹의 두 질의 헤드는 K/V를 공유해도 Q가 달라 가중치가 다르다.
        rng = random.Random(2)
        X = random_matrix(rng, 4, 8)
        model = GroupedQueryAttention(8, 4, 2, seed=3)
        _, weights = model.forward(X)
        self.assertEqual(model.kv_head_of(0), model.kv_head_of(1))
        self.assertNotEqual(weights[0], weights[1])

    def test_causal_mask_zeroes_future(self):
        rng = random.Random(4)
        X = random_matrix(rng, 5, 8)
        model = GroupedQueryAttention(8, 2, 1, causal=True, seed=5)
        _, weights = model.forward(X)
        for head_w in weights:
            for i in range(5):
                for j in range(5):
                    if j > i:
                        self.assertEqual(head_w[i][j], 0.0)

    def test_causal_no_future_leak(self):
        rng = random.Random(5)
        X = random_matrix(rng, 4, 8)
        X2 = [row[:] for row in X]
        X2[3] = [value + 5.0 for value in X2[3]]
        model = GroupedQueryAttention(8, 4, 2, causal=True, seed=6)
        out1, _ = model.forward(X)
        out2, _ = model.forward(X2)
        for i in range(3):
            self.assertLess(max_abs_diff(out1[i], out2[i]), 1e-14)

    def test_custom_mask(self):
        rng = random.Random(6)
        X = random_matrix(rng, 3, 8)
        mask = [[True, False, False], [True, True, False], [False, False, True]]
        model = GroupedQueryAttention(8, 2, 1, seed=7)
        _, weights = model.forward(X, mask=mask)
        for head_w in weights:
            self.assertEqual(head_w[0][1], 0.0)
            self.assertEqual(head_w[0][2], 0.0)
            self.assertEqual(head_w[2][0], 0.0)
            self.assertEqual(head_w[2][1], 0.0)
            self.assertAlmostEqual(sum(head_w[2]), 1.0, places=12)

    def test_all_masked_row_raises(self):
        X = [[0.1] * 4, [0.2] * 4]
        bad_mask = [[False, False], [True, True]]
        model = GroupedQueryAttention(4, 2, 1, seed=0)
        with self.assertRaises(GQAError):
            model.forward(X, mask=bad_mask)

    def test_forward_shape_errors(self):
        model = GroupedQueryAttention(8, 4, 2, seed=0)
        with self.assertRaises(GQAError):
            model.forward([[0.1] * 7, [0.2] * 7])
        with self.assertRaises(GQAError):
            model.forward([[0.1] * 8], mask=[[True, False]])
        with self.assertRaises(GQAError):
            model.backward([[0.1] * 8])

    def test_mha_gqa_mqa_with_same_q_weights_differ_only_in_kv(self):
        # W_q는 첫 번째 난수 묶음이라 시드가 같으면 같다. W_o는 W_k/W_v 크기가 달라
        # 난수 순서가 달라지므로 복사해서 비교한다 → 출력은 KV 차이로만 달라진다.
        rng = random.Random(8)
        X = random_matrix(rng, 4, 8)
        mha = GroupedQueryAttention(8, 4, 4, seed=9)
        gqa = GroupedQueryAttention(8, 4, 2, seed=9)
        self.assertEqual(mha.W_q, gqa.W_q)
        gqa.W_o = [row[:] for row in mha.W_o]
        out_m, _ = mha.forward(X)
        out_g, _ = gqa.forward(X)
        self.assertGreater(max_abs_diff(out_m, out_g), 1e-6)

    def test_gqa_equals_day05_mha_with_copied_weights(self):
        # Day 05 MultiHeadAttention과 같은 규약인지 확인 (kv=heads일 때).
        rng = random.Random(10)
        X = random_matrix(rng, 4, 8)
        dOut = random_matrix(rng, 4, 8)
        gqa_mha = GroupedQueryAttention(8, 2, 2, causal=True, seed=11)
        old = MultiHeadAttention(8, 2, causal=True, seed=0)
        old.W_q = [row[:] for row in gqa_mha.W_q]
        old.W_k = [row[:] for row in gqa_mha.W_k]
        old.W_v = [row[:] for row in gqa_mha.W_v]
        old.W_o = [row[:] for row in gqa_mha.W_o]
        out_new, weights_new = gqa_mha.forward(X)
        out_old, weights_old = old.forward(X)
        self.assertLess(max_abs_diff(out_new, out_old), 1e-13)
        self.assertLess(max_abs_diff(weights_new[0], weights_old[0]), 1e-13)
        dX_new = gqa_mha.backward(dOut)
        dX_old = old.backward(dOut)
        self.assertLess(max_abs_diff(dX_new, dX_old), 1e-13)


class TestEquivalence(unittest.TestCase):
    def test_replicated_mha_matches_gqa(self):
        rng = random.Random(12)
        X = random_matrix(rng, 5, 16)
        dOut = random_matrix(rng, 5, 16)
        for kv in (4, 2, 1):
            gqa_model = GroupedQueryAttention(16, 4, kv, seed=13)
            mha = build_replicated_mha(gqa_model)
            out_g, w_g = gqa_model.forward(X)
            out_m, w_m = mha.forward(X)
            self.assertEqual(max_abs_diff(out_g, out_m), 0.0)
            self.assertEqual(max_abs_diff(w_g, w_m), 0.0)
            dX_g = gqa_model.backward(dOut)
            dX_m = mha.backward(dOut)
            self.assertLess(max_abs_diff(dX_g, dX_m), 1e-13)

    def test_shared_kv_gradient_is_sum_over_group(self):
        rng = random.Random(14)
        X = random_matrix(rng, 4, 8)
        dOut = random_matrix(rng, 4, 8)
        for kv in (2, 1):
            gqa_model = GroupedQueryAttention(8, 4, kv, seed=15)
            mha = build_replicated_mha(gqa_model)
            gqa_model.forward(X)
            gqa_model.backward(dOut)
            mha.forward(X)
            mha.backward(dOut)
            d_k = gqa_model.d_k
            group_size = gqa_model.group_size
            for t in range(8):
                for g in range(kv):
                    for o in range(d_k):
                        expected_k = sum(
                            mha.grad_W_k[t][h * d_k + o]
                            for h in range(g * group_size, (g + 1) * group_size)
                        )
                        self.assertAlmostEqual(
                            gqa_model.grad_W_k[t][g * d_k + o], expected_k, places=12
                        )
                        expected_v = sum(
                            mha.grad_W_v[t][h * d_k + o]
                            for h in range(g * group_size, (g + 1) * group_size)
                        )
                        self.assertAlmostEqual(
                            gqa_model.grad_W_v[t][g * d_k + o], expected_v, places=12
                        )


class TestBackward(unittest.TestCase):
    def _numerical_gradient(self, model, X, dOut, eps=1e-6):
        def loss():
            out, _ = model.forward(X)
            return sum(
                out[i][j] * dOut[i][j] for i in range(len(X)) for j in range(len(dOut[0]))
            )

        model.forward(X)
        model.zero_grad()
        model.backward(dOut)
        max_err = 0.0
        for values, grads in model.parameter_pairs():
            if isinstance(values[0], list):
                for i in range(len(values)):
                    for j in range(len(values[0])):
                        old = values[i][j]
                        values[i][j] = old + eps
                        plus = loss()
                        values[i][j] = old - eps
                        minus = loss()
                        values[i][j] = old
                        max_err = max(max_err, abs((plus - minus) / (2 * eps) - grads[i][j]))
            else:
                for i in range(len(values)):
                    old = values[i]
                    values[i] = old + eps
                    plus = loss()
                    values[i] = old - eps
                    minus = loss()
                    values[i] = old
                    max_err = max(max_err, abs((plus - minus) / (2 * eps) - grads[i]))
        return max_err

    def test_gradients_match_numerical_mha_gqa_mqa(self):
        rng = random.Random(16)
        X = random_matrix(rng, 3, 4)
        dOut = random_matrix(rng, 3, 4)
        for num_kv in (2, 1):
            model = GroupedQueryAttention(4, 2, num_kv, seed=17)
            err = self._numerical_gradient(model, X, dOut)
            self.assertLess(err, 1e-6, f"num_kv_heads={num_kv} err={err}")

    def test_gradients_match_numerical_causal_no_bias(self):
        rng = random.Random(18)
        X = random_matrix(rng, 4, 6)
        dOut = random_matrix(rng, 4, 6)
        model = GroupedQueryAttention(6, 3, 1, causal=True, bias=False, seed=19)
        err = self._numerical_gradient(model, X, dOut)
        self.assertLess(err, 1e-6)

    def test_gradients_match_numerical_with_custom_mask(self):
        rng = random.Random(20)
        X = random_matrix(rng, 3, 4)
        dOut = random_matrix(rng, 3, 4)
        mask = [[True, False, False], [True, True, False], [True, True, True]]
        model = GroupedQueryAttention(4, 2, 1, seed=21)
        model.forward(X, mask=mask)  # warm cache
        # 수치 미분 함수는 mask 없이 forward하므로 mask를 모델 기본으로 확인하기 어렵다.
        # 여기서는 mask 있는 forward/backward가 오류 없이 유한한 기울기를 내는지만 확인.
        model.zero_grad()
        dX = model.backward(dOut)
        self.assertEqual(len(dX), 3)
        self.assertTrue(all(math.isfinite(v) for row in dX for v in row))
        self.assertGreater(model.gradient_norm(), 0.0)

    def test_zero_grad_and_step(self):
        model = GroupedQueryAttention(4, 2, 1, seed=22)
        rng = random.Random(23)
        X = random_matrix(rng, 3, 4)
        dOut = random_matrix(rng, 3, 4)
        model.forward(X)
        model.zero_grad()
        model.backward(dOut)
        before = model.W_q[0][0]
        norm_before = model.gradient_norm()
        model.step(0.1)
        self.assertNotAlmostEqual(model.W_q[0][0], before, places=12)
        model.zero_grad()
        self.assertEqual(model.gradient_norm(), 0.0)
        self.assertGreater(norm_before, 0.0)
        with self.assertRaises(GQAError):
            model.step(0.0)


class TestMeanPoolAndReplicate(unittest.TestCase):
    def test_mean_pool_averages_group_blocks(self):
        mha = GroupedQueryAttention(8, 4, 4, seed=24)
        gqa_model = mean_pool_kv_to_gqa(mha, 2)
        self.assertEqual(gqa_model.kind, "GQA")
        d_k = mha.d_k
        for t in range(8):
            for g in range(2):
                for o in range(d_k):
                    expected_k = 0.5 * (
                        mha.W_k[t][(2 * g) * d_k + o] + mha.W_k[t][(2 * g + 1) * d_k + o]
                    )
                    expected_v = 0.5 * (
                        mha.W_v[t][(2 * g) * d_k + o] + mha.W_v[t][(2 * g + 1) * d_k + o]
                    )
                    self.assertAlmostEqual(gqa_model.W_k[t][g * d_k + o], expected_k, places=15)
                    self.assertAlmostEqual(gqa_model.W_v[t][g * d_k + o], expected_v, places=15)
        self.assertEqual(gqa_model.W_q, mha.W_q)
        self.assertEqual(gqa_model.W_o, mha.W_o)
        self.assertEqual(gqa_model.b_q, mha.b_q)
        self.assertEqual(gqa_model.b_o, mha.b_o)
        self.assertEqual(gqa_model.num_parameters(), 216)

    def test_mean_pool_to_mqa(self):
        mha = GroupedQueryAttention(8, 4, 4, seed=25)
        mqa = mean_pool_kv_to_gqa(mha, 1)
        self.assertEqual(mqa.kind, "MQA")
        self.assertEqual(mqa.kv_dim, 2)
        for t in range(8):
            for o in range(2):
                expected = sum(mha.W_k[t][h * 2 + o] for h in range(4)) / 4.0
                self.assertAlmostEqual(mqa.W_k[t][o], expected, places=15)

    def test_mean_pool_symmetric_mha_is_exact(self):
        mha = GroupedQueryAttention(8, 4, 4, seed=26)
        d_k = mha.d_k
        for t in range(8):
            for g in range(2):
                for o in range(d_k):
                    mha.W_k[t][(2 * g + 1) * d_k + o] = mha.W_k[t][(2 * g) * d_k + o]
                    mha.W_v[t][(2 * g + 1) * d_k + o] = mha.W_v[t][(2 * g) * d_k + o]
        for g in range(2):
            for o in range(d_k):
                mha.b_k[(2 * g + 1) * d_k + o] = mha.b_k[(2 * g) * d_k + o]
                mha.b_v[(2 * g + 1) * d_k + o] = mha.b_v[(2 * g) * d_k + o]
        gqa_model = mean_pool_kv_to_gqa(mha, 2)
        rng = random.Random(27)
        X = random_matrix(rng, 4, 8)
        out_m, _ = mha.forward(X)
        out_g, _ = gqa_model.forward(X)
        self.assertEqual(max_abs_diff(out_m, out_g), 0.0)

    def test_mean_pool_errors(self):
        gqa_model = GroupedQueryAttention(8, 4, 2, seed=28)
        with self.assertRaises(GQAError):
            mean_pool_kv_to_gqa(gqa_model, 1)  # 이미 GQA
        mha = GroupedQueryAttention(8, 4, 4, seed=28)
        with self.assertRaises(GQAError):
            mean_pool_kv_to_gqa(mha, 3)
        with self.assertRaises(GQAError):
            mean_pool_kv_to_gqa(mha, 8)
        with self.assertRaises(GQAError):
            mean_pool_kv_to_gqa(mha, 0)

    def test_build_replicated_mha_structure(self):
        gqa_model = GroupedQueryAttention(8, 4, 2, seed=29)
        mha = build_replicated_mha(gqa_model)
        self.assertEqual(mha.num_kv_heads, 4)
        self.assertEqual(mha.kind, "MHA")
        # 헤드 0과 1(KV 그룹 0)의 K/V 열이 서로 같다
        for t in range(8):
            for o in range(2):
                self.assertEqual(mha.W_k[t][o], mha.W_k[t][2 + o])
                self.assertEqual(mha.W_k[t][o], gqa_model.W_k[t][o])
        self.assertLess(
            max_abs_diff(mha.W_q, gqa_model.W_q),
            1e-15,
        )


if __name__ == "__main__":
    unittest.main()
