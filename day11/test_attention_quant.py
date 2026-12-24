"""Day 11 - softmax·어텐션 오차 지표·양자화 KV 캐시 순전파 단위 테스트.

    python3 -m pytest day11 -q
    python3 -m unittest discover -s day11 -t . -v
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
    from . import experiment as exp
    from . import kvquant as kq
    from .kvquant import (
        QuantError,
        attention_metrics,
        attention_output,
        relative_frobenius_error,
        softmax,
        sqnr_db,
    )
except ImportError:  # 폴더 안에서 단독 실행될 때
    import experiment as exp  # type: ignore[no-redef]
    import kvquant as kq  # type: ignore[no-redef]
    from kvquant import (  # type: ignore[no-redef]
        QuantError,
        attention_metrics,
        attention_output,
        relative_frobenius_error,
        softmax,
        sqnr_db,
    )

from day10.gqa import GroupedQueryAttention  # type: ignore[import-not-found]
from day10.experiment import lookup_mse  # type: ignore[import-not-found]
from day05.experiment import build_lookup_eval_set  # type: ignore[import-not-found]

S8_T = {"bits": 8, "mode": "per_token", "symmetric": True}
S4_T = {"bits": 4, "mode": "per_token", "symmetric": True}
S4_C = {"bits": 4, "mode": "per_channel", "symmetric": True}


def random_matrix(seed: int, rows: int, cols: int) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def max_abs_diff(a, b) -> float:
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


class TestSoftmax(unittest.TestCase):
    def test_uniform(self):
        p = softmax([1.0, 1.0, 1.0])
        for value in p:
            self.assertAlmostEqual(value, 1.0 / 3.0, places=15)

    def test_sum_to_one_and_stable(self):
        p = softmax([2.0, 1.0, -1.0])
        self.assertAlmostEqual(sum(p), 1.0, places=15)
        self.assertTrue(all(value > 0 for value in p))
        big = softmax([1000.0, 999.0, 998.0])
        self.assertAlmostEqual(sum(big), 1.0, places=12)
        self.assertAlmostEqual(big[0] / big[1], math.e, places=9)

    def test_neg_inf_entries(self):
        p = softmax([float("-inf"), 0.0, float("-inf")])
        self.assertEqual(p, [0.0, 1.0, 0.0])

    def test_errors(self):
        with self.assertRaises(QuantError):
            softmax([])
        with self.assertRaises(QuantError):
            softmax([float("-inf"), float("-inf")])
        with self.assertRaises(QuantError):
            softmax([1.0, float("nan")])


class TestAttentionOutput(unittest.TestCase):
    def test_hand_example(self):
        Q = [[1.0, 0.0]]
        K = [[1.0, 0.0], [0.0, 1.0]]
        V = [[2.0, 3.0], [4.0, 5.0]]
        O, P = attention_output(Q, K, V, scale=1.0)
        p = math.e / (math.e + 1.0)
        self.assertAlmostEqual(P[0][0], p, places=14)
        self.assertAlmostEqual(P[0][1], 1.0 - p, places=14)
        self.assertAlmostEqual(O[0][0], p * 2.0 + (1.0 - p) * 4.0, places=14)
        self.assertAlmostEqual(O[0][1], p * 3.0 + (1.0 - p) * 5.0, places=14)

    def test_default_scale(self):
        Q = random_matrix(0, 3, 4)
        K = random_matrix(1, 5, 4)
        V = random_matrix(2, 5, 4)
        default_out, _ = attention_output(Q, K, V)
        explicit_out, _ = attention_output(Q, K, V, scale=0.5)  # 1/sqrt(4)
        self.assertLess(max_abs_diff(default_out, explicit_out), 1e-14)
        unscaled_out, _ = attention_output(Q, K, V, scale=1.0)
        self.assertGreater(max_abs_diff(default_out, unscaled_out), 1e-6)

    def test_uniform_keys_mean_value(self):
        Q = random_matrix(3, 2, 4)
        K = [[1.0, -2.0, 0.5, 3.0]] * 4
        V = random_matrix(4, 4, 5)  # d_v != d
        O, P = attention_output(Q, K, V)
        for row in P:
            for value in row:
                self.assertAlmostEqual(value, 0.25, places=14)
        means = [sum(row[j] for row in V) / 4 for j in range(5)]
        for i in range(2):
            self.assertLess(max_abs_diff([O[i]], [means]), 1e-14)

    def test_validation(self):
        with self.assertRaises(QuantError):
            attention_output([[1.0, 2.0]], [[1.0]], [[1.0]])
        with self.assertRaises(QuantError):
            attention_output([[1.0, 2.0]], [[1.0, 2.0], [1.0, 2.0]], [[1.0, 2.0]])
        with self.assertRaises(QuantError):
            attention_output([[1.0, 2.0]], [[1.0, 2.0]], [[1.0, 2.0]], scale=0.0)
        with self.assertRaises(QuantError):
            attention_output([], [[1.0, 2.0]], [[1.0, 2.0]])


class TestAttentionMetrics(unittest.TestCase):
    def setUp(self):
        self.Q = random_matrix(10, 4, 8)
        self.K = random_matrix(11, 12, 8)
        self.V = random_matrix(12, 12, 8)

    def test_identical_is_zero(self):
        metrics = attention_metrics(self.Q, self.K, self.V, self.K, self.V)
        self.assertEqual(metrics["output_relative_error"], 0.0)
        self.assertEqual(metrics["output_max_abs_error"], 0.0)
        self.assertEqual(metrics["weight_tv_distance"], 0.0)
        self.assertEqual(metrics["weight_max_abs_error"], 0.0)
        self.assertEqual(metrics["argmax_match_rate"], 1.0)

    def test_v_only_keeps_weights_exactly(self):
        V_hat = kq.quantize_dequantize(self.V, **S4_T)
        metrics = attention_metrics(self.Q, self.K, self.V, self.K, V_hat)
        self.assertEqual(metrics["weight_tv_distance"], 0.0)
        self.assertEqual(metrics["argmax_match_rate"], 1.0)
        self.assertGreater(metrics["output_relative_error"], 0.0)
        self.assertLess(metrics["output_relative_error"], 1.0)

    def test_k_only_changes_weights(self):
        K_hat = kq.quantize_dequantize(self.K, **S4_T)
        metrics = attention_metrics(self.Q, self.K, self.V, K_hat, self.V)
        self.assertGreater(metrics["weight_tv_distance"], 0.0)
        self.assertGreater(metrics["output_relative_error"], 0.0)
        self.assertGreaterEqual(metrics["argmax_match_rate"], 0.0)
        self.assertLessEqual(metrics["argmax_match_rate"], 1.0)

    def test_k_int8_smaller_error_than_int4(self):
        k8 = kq.quantize_dequantize(self.K, **S8_T)
        k4 = kq.quantize_dequantize(self.K, **S4_T)
        m8 = attention_metrics(self.Q, self.K, self.V, k8, self.V)
        m4 = attention_metrics(self.Q, self.K, self.V, k4, self.V)
        self.assertLess(m8["output_relative_error"], m4["output_relative_error"])
        self.assertLess(m8["weight_tv_distance"], m4["weight_tv_distance"])

    def test_shape_mismatch_raises(self):
        bad = [row[:4] for row in self.K]
        with self.assertRaises(QuantError):
            attention_metrics(self.Q, self.K, self.V, bad, self.V)


class TestQuantizedCacheForward(unittest.TestCase):
    def test_fp16_equals_forward_mha(self):
        model = GroupedQueryAttention(8, 2, 2, seed=0)
        X = random_matrix(20, 4, 8)
        fp_out, _ = model.forward(X)
        q_out = exp.quantized_cache_forward(model, X, None, None)
        self.assertLess(max_abs_diff(fp_out, q_out), 1e-12)

    def test_fp16_equals_forward_gqa_shared(self):
        model = GroupedQueryAttention(8, 4, 2, seed=1)  # group_size 2
        X = random_matrix(21, 4, 8)
        fp_out, _ = model.forward(X)
        q_out = exp.quantized_cache_forward(model, X, None, None)
        self.assertLess(max_abs_diff(fp_out, q_out), 1e-12)

    def test_fp16_equals_forward_mqa(self):
        model = GroupedQueryAttention(8, 4, 1, seed=2)  # MQA
        X = random_matrix(22, 4, 8)
        fp_out, _ = model.forward(X)
        q_out = exp.quantized_cache_forward(model, X, None, None)
        self.assertLess(max_abs_diff(fp_out, q_out), 1e-12)

    def test_quantized_errors_grow_int8_to_int4(self):
        model = GroupedQueryAttention(8, 2, 2, seed=3)
        X = random_matrix(23, 4, 8)
        fp_out, _ = model.forward(X)
        out8 = exp.quantized_cache_forward(model, X, S8_T, S8_T)
        out4 = exp.quantized_cache_forward(model, X, S4_C, S4_T)
        e8 = relative_frobenius_error(fp_out, out8)
        e4 = relative_frobenius_error(fp_out, out4)
        self.assertLess(e8, 0.1)
        self.assertGreater(e4, e8)
        self.assertLess(e4, 1.5)

    def test_fp16_mse_equals_lookup_mse(self):
        model = GroupedQueryAttention(8, 2, 2, seed=4)
        sequences = build_lookup_eval_set(4, 5)
        direct = lookup_mse(model, sequences)
        via = exp.quantized_cache_mse(model, sequences, None, None)
        self.assertAlmostEqual(direct, via, places=14)

    def test_quantized_cache_sqnr(self):
        model = GroupedQueryAttention(8, 2, 2, seed=5)
        sequences = build_lookup_eval_set(8, 6)
        self.assertEqual(exp.quantized_cache_sqnr(model, sequences, None, None), (None, None))
        k8, v8 = exp.quantized_cache_sqnr(model, sequences, S8_T, S8_T)
        k4, v4 = exp.quantized_cache_sqnr(model, sequences, S4_C, S4_T)
        self.assertGreater(k8, 25.0)
        self.assertGreater(v8, 25.0)
        self.assertLess(k4, k8)
        self.assertLess(v4, v8)
        k_only, v_none = exp.quantized_cache_sqnr(model, sequences, S4_C, None)
        self.assertIsNotNone(k_only)
        self.assertIsNone(v_none)

    def test_quantized_cache_mse_finite(self):
        model = GroupedQueryAttention(8, 2, 2, seed=6)
        sequences = build_lookup_eval_set(4, 7)
        mse8 = exp.quantized_cache_mse(model, sequences, S8_T, S8_T)
        mse4 = exp.quantized_cache_mse(model, sequences, S4_C, S4_T)
        self.assertTrue(math.isfinite(mse8) and mse8 >= 0.0)
        self.assertTrue(math.isfinite(mse4) and mse4 >= 0.0)


if __name__ == "__main__":
    unittest.main()
