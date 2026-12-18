"""Day 05 - Scaled Dot-Product Attention 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day05 -q
    python3 -m unittest discover -s day05 -t . -v

검증하는 것
    1) softmax의 안정성·합 보존, 마스크·causal 마스크의 의미
    2) 기본 scale=1/sqrt(d_k)와 scale 덮어쓰기, 스케일 0이면 균등 가중치
    3) 마스크된 자리가 정확히 0이고 허용된 자리만으로 다시 정규화되는지
    4) backward가 수치 미분과 일치하는지(마스크·causal·스케일 포함)
    5) 위치 인코딩의 모양과 값, 입력 검증
"""

from __future__ import annotations

import math
import unittest

try:  # 패키지로 import 될 때
    from . import attention as at
except ImportError:  # 폴더 안에서 단독 실행될 때
    import attention as at  # type: ignore[no-redef]


def _numerical_gradient(fn, matrix, h=1e-6):
    """2차원 행렬 각 원소에 대한 중심차분."""
    grads = [[0.0] * len(row) for row in matrix]
    for r in range(len(matrix)):
        for c in range(len(matrix[r])):
            original = matrix[r][c]
            matrix[r][c] = original + h
            plus = fn()
            matrix[r][c] = original - h
            minus = fn()
            matrix[r][c] = original
            grads[r][c] = (plus - minus) / (2 * h)
    return grads


class TestHelpers(unittest.TestCase):
    def test_softmax_sums_to_one(self):
        probs = at.softmax([1.0, 2.0, 3.0])
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertTrue(all(p > 0 for p in probs))

    def test_softmax_shift_invariant(self):
        base = at.softmax([0.5, -1.0, 2.0])
        shifted = at.softmax([100.5, 99.0, 102.0])
        for a, b in zip(base, shifted):
            self.assertAlmostEqual(a, b, places=12)

    def test_softmax_large_logits_stable(self):
        probs = at.softmax([1000.0, 1001.0])
        self.assertTrue(all(math.isfinite(p) for p in probs))
        expected = 1.0 / (1.0 + math.exp(1.0))
        self.assertAlmostEqual(probs[0], expected, places=12)
        self.assertAlmostEqual(probs[1], 1.0 - expected, places=12)

    def test_softmax_equal_logits_uniform(self):
        probs = at.softmax([-3.0, -3.0, -3.0, -3.0])
        for p in probs:
            self.assertAlmostEqual(p, 0.25, places=12)

    def test_softmax_rejects_bad_inputs(self):
        with self.assertRaises(at.AttentionError):
            at.softmax([])
        with self.assertRaises(at.AttentionError):
            at.softmax([1.0, float("nan")])
        with self.assertRaises(at.AttentionError):
            at.softmax([1.0, float("inf")])

    def test_check_matrix_copies_and_converts(self):
        matrix = at.check_matrix([[1, 2], [3, 4]])
        self.assertEqual(matrix, [[1.0, 2.0], [3.0, 4.0]])
        self.assertIsInstance(matrix[0][0], float)

    def test_check_matrix_rejects_bad_shapes(self):
        for bad in ([], [[]], [[1.0, 2.0], [3.0]], [["a"]]):
            with self.assertRaises(at.AttentionError):
                at.check_matrix(bad)

    def test_check_matrix_enforces_feature_count(self):
        with self.assertRaises(at.AttentionError):
            at.check_matrix([[1.0, 2.0, 3.0]], "X", num_features=2)
        self.assertEqual(len(at.check_matrix([[1.0, 2.0]], num_features=2)), 1)

    def test_check_matrix_rejects_non_finite(self):
        with self.assertRaises(at.AttentionError):
            at.check_matrix([[1.0, float("inf")]])

    def test_causal_mask_shape_and_values(self):
        mask = at.causal_mask(4)
        self.assertEqual(len(mask), 4)
        for i in range(4):
            self.assertEqual(len(mask[i]), 4)
            for j in range(4):
                self.assertEqual(mask[i][j], j <= i)
        with self.assertRaises(at.AttentionError):
            at.causal_mask(0)
        with self.assertRaises(at.AttentionError):
            at.causal_mask(True)  # type: ignore[arg-type]

    def test_sinusoidal_positional_encoding_values(self):
        pe = at.sinusoidal_positional_encoding(seq_len=4, d_model=4)
        self.assertEqual(len(pe), 4)
        self.assertEqual([round(v, 12) for v in pe[0]], [0.0, 1.0, 0.0, 1.0])
        self.assertAlmostEqual(pe[1][0], math.sin(1.0), places=12)
        self.assertAlmostEqual(pe[1][1], math.cos(1.0), places=12)
        self.assertAlmostEqual(pe[1][2], math.sin(0.01), places=12)
        self.assertAlmostEqual(pe[1][3], math.cos(0.01), places=12)

    def test_sinusoidal_positional_encoding_bounded_and_distinct(self):
        pe = at.sinusoidal_positional_encoding(seq_len=8, d_model=6)
        self.assertTrue(all(-1.0 <= value <= 1.0 for row in pe for value in row))
        self.assertEqual(len({tuple(round(v, 10) for v in row) for row in pe}), 8)

    def test_sinusoidal_positional_encoding_rejects_bad_args(self):
        with self.assertRaises(at.AttentionError):
            at.sinusoidal_positional_encoding(4, 3)  # 홀수 d_model
        with self.assertRaises(at.AttentionError):
            at.sinusoidal_positional_encoding(0, 4)
        with self.assertRaises(at.AttentionError):
            at.sinusoidal_positional_encoding(4, 0)


class TestScaledDotProductForward(unittest.TestCase):
    def test_manual_2x2_example(self):
        # Q=K=I(2), V=I(2) → 점수행렬은 단위행렬, scale=1/sqrt(2)
        Q = [[1.0, 0.0], [0.0, 1.0]]
        K = [[1.0, 0.0], [0.0, 1.0]]
        V = [[1.0, 0.0], [0.0, 1.0]]
        layer = at.ScaledDotProductAttention()
        out, weights = layer.forward(Q, K, V)
        high = math.exp(1.0 / math.sqrt(2.0))
        low = 1.0
        p = high / (high + low)
        self.assertAlmostEqual(weights[0][0], p, places=12)
        self.assertAlmostEqual(weights[0][1], 1.0 - p, places=12)
        self.assertAlmostEqual(weights[1][0], 1.0 - p, places=12)
        self.assertAlmostEqual(out[0][0], p, places=12)
        self.assertAlmostEqual(out[0][1], 1.0 - p, places=12)
        self.assertAlmostEqual(out[1][1], p, places=12)

    def test_weights_shape_and_row_sums(self):
        Q = [[0.1, 0.2, 0.3], [-0.1, 0.4, 0.2]]
        K = [[0.5, -0.2, 0.1], [0.0, 0.3, -0.4], [0.2, 0.2, 0.2], [0.1, 0.1, 0.9]]
        V = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
        out, weights = at.ScaledDotProductAttention().forward(Q, K, V)
        self.assertEqual(len(weights), 2)
        self.assertEqual(len(weights[0]), 4)
        self.assertEqual(len(out), 2)
        self.assertEqual(len(out[0]), 2)
        for row in weights:
            self.assertAlmostEqual(sum(row), 1.0, places=12)
            self.assertTrue(all(p >= 0.0 for p in row))

    def test_uniform_query_key_gives_uniform_weights(self):
        Q = [[0.0, 0.0], [0.0, 0.0]]
        K = [[1.0, 2.0], [3.0, 4.0], [-1.0, 0.5]]
        V = [[1.0], [2.0], [3.0]]
        _, weights = at.ScaledDotProductAttention().forward(Q, K, V)
        for row in weights:
            for p in row:
                self.assertAlmostEqual(p, 1.0 / 3.0, places=12)

    def test_default_scale_is_inverse_sqrt_dk(self):
        Q = [[0.3, -0.4, 0.5, 0.2]]
        K = [[0.1, 0.2, -0.3, 0.4], [-0.5, 0.1, 0.2, 0.3]]
        V = [[1.0, 0.0], [0.0, 1.0]]
        a, wa = at.ScaledDotProductAttention().forward(Q, K, V)
        b, wb = at.ScaledDotProductAttention(scale=1.0 / math.sqrt(4)).forward(Q, K, V)
        self.assertEqual(a, b)
        self.assertEqual(wa, wb)
        self.assertEqual(at.ScaledDotProductAttention().resolve_scale(16), 0.25)

    def test_scale_zero_gives_uniform_attention(self):
        Q = [[2.0, -1.0]]
        K = [[1.0, 1.0], [-1.0, 2.0], [0.5, -0.5]]
        V = [[1.0], [2.0], [3.0]]
        out, weights = at.ScaledDotProductAttention(scale=0.0).forward(Q, K, V)
        for p in weights[0]:
            self.assertAlmostEqual(p, 1.0 / 3.0, places=12)
        self.assertAlmostEqual(out[0][0], 2.0, places=12)

    def test_scale_one_sharpens_relative_to_default(self):
        Q = [[1.0, 1.0, 1.0, 1.0]]
        K = [[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]
        V = [[1.0], [0.0]]
        _, scaled_w = at.ScaledDotProductAttention().forward(Q, K, V)
        _, unscaled_w = at.ScaledDotProductAttention(scale=1.0).forward(Q, K, V)
        self.assertGreater(scaled_w[0][0], 0.5)
        self.assertGreater(unscaled_w[0][0], scaled_w[0][0])

    def test_output_is_convex_combination_of_values(self):
        Q = [[0.2, 0.4], [0.9, -0.3]]
        K = [[0.1, 0.5], [-0.2, 0.7], [0.4, -0.1]]
        V = [[1.0, -2.0], [3.0, 0.5], [0.0, 4.0]]
        out, weights = at.ScaledDotProductAttention().forward(Q, K, V)
        for i, row in enumerate(out):
            for t in range(2):
                low = min(v[t] for v in V)
                high = max(v[t] for v in V)
                self.assertGreaterEqual(row[t], low - 1e-12)
                self.assertLessEqual(row[t], high + 1e-12)
                expected = sum(weights[i][j] * V[j][t] for j in range(3))
                self.assertAlmostEqual(row[t], expected, places=12)

    def test_weights_attribute_set_after_forward(self):
        layer = at.ScaledDotProductAttention()
        self.assertIsNone(layer.weights)
        _, weights = layer.forward([[1.0, 0.0]], [[1.0, 0.0]], [[2.0]])
        self.assertEqual(layer.weights, weights)

    def test_shape_mismatch_raises(self):
        layer = at.ScaledDotProductAttention()
        with self.assertRaises(at.AttentionError):
            layer.forward([[1.0, 2.0]], [[1.0, 2.0, 3.0]], [[1.0]])  # d_k 불일치
        with self.assertRaises(at.AttentionError):
            layer.forward([[1.0, 2.0]], [[1.0, 2.0], [3.0, 4.0]], [[1.0]])  # K/V 행 수 불일치
        with self.assertRaises(at.AttentionError):
            layer.forward([], [[1.0]], [[1.0]])

    def test_bad_constructor_arguments(self):
        with self.assertRaises(at.AttentionError):
            at.ScaledDotProductAttention(causal="yes")  # type: ignore[arg-type]
        with self.assertRaises(at.AttentionError):
            at.ScaledDotProductAttention(scale=float("nan"))
        with self.assertRaises(at.AttentionError):
            at.ScaledDotProductAttention(scale=float("inf"))


class TestMasking(unittest.TestCase):
    def setUp(self):
        self.Q = [[1.0, 0.0], [0.0, 1.0]]
        self.K = [[1.0, 0.0], [0.0, 1.0], [2.0, 0.5]]
        self.V = [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]

    def test_mask_zeroes_blocked_entries_and_renormalizes(self):
        mask = [[True, False, False], [False, True, True]]
        layer = at.ScaledDotProductAttention()
        _, weights = layer.forward(self.Q, self.K, self.V, mask=mask)
        self.assertAlmostEqual(weights[0][0], 1.0, places=12)
        self.assertEqual(weights[0][1], 0.0)
        self.assertEqual(weights[0][2], 0.0)
        self.assertEqual(weights[1][0], 0.0)
        self.assertAlmostEqual(sum(weights[1][1:]), 1.0, places=12)
        self.assertGreater(weights[1][1], weights[1][2])

    def test_mask_accepts_numeric_zero_one(self):
        mask = [[1, 0, 0], [0, 1, 1]]
        _, weights_bool = at.ScaledDotProductAttention().forward(
            self.Q, self.K, self.V, mask=[[True, False, False], [False, True, True]]
        )
        _, weights_num = at.ScaledDotProductAttention().forward(
            self.Q, self.K, self.V, mask=mask
        )
        self.assertEqual(weights_bool, weights_num)

    def test_mask_rejects_bad_values_and_shape(self):
        layer = at.ScaledDotProductAttention()
        with self.assertRaises(at.AttentionError):
            layer.forward(self.Q, self.K, self.V, mask=[[True, False], [False, True]])
        with self.assertRaises(at.AttentionError):
            layer.forward(self.Q, self.K, self.V, mask=[[True, False, True], [False, True, False], [True, True, True]])
        with self.assertRaises(at.AttentionError):
            layer.forward(self.Q, self.K, self.V, mask=[[True, 0.5, True], [True, True, True]])
        with self.assertRaises(at.AttentionError):
            layer.forward(self.Q, self.K, self.V, mask="mask")  # type: ignore[arg-type]

    def test_fully_masked_row_raises(self):
        layer = at.ScaledDotProductAttention()
        with self.assertRaises(at.AttentionError):
            layer.forward(self.Q, self.K, self.V, mask=[[False, False, False], [True, True, True]])

    def test_causal_flag_zeros_future_positions(self):
        n = 4
        Q = [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0], [-0.5, 0.25]]
        K = [[0.2, 0.4], [0.6, -0.1], [-0.3, 0.8], [0.9, 0.3]]
        V = [[1.0], [2.0], [3.0], [4.0]]
        layer = at.ScaledDotProductAttention(causal=True)
        _, weights = layer.forward(Q, K, V)
        self.assertEqual(weights[0][1:], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(weights[0][0], 1.0, places=12)
        for i in range(n):
            self.assertAlmostEqual(sum(weights[i]), 1.0, places=12)
            for j in range(i + 1, n):
                self.assertEqual(weights[i][j], 0.0)

    def test_causal_flag_matches_explicit_mask(self):
        Q = [[0.3, -0.2], [0.5, 0.1], [-0.4, 0.7]]
        K = [[0.1, 0.3], [0.2, -0.5], [0.6, 0.2]]
        V = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        out_a, weights_a = at.ScaledDotProductAttention(causal=True).forward(Q, K, V)
        out_b, weights_b = at.ScaledDotProductAttention().forward(Q, K, V, mask=at.causal_mask(3))
        self.assertEqual(out_a, out_b)
        self.assertEqual(weights_a, weights_b)

    def test_causal_non_square_raises(self):
        layer = at.ScaledDotProductAttention(causal=True)
        with self.assertRaises(at.AttentionError):
            layer.forward([[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [[1.0], [2.0], [3.0]])

    def test_causal_combined_with_explicit_mask(self):
        # causal은 (1,0),(1,1)을 허용하지만 explicit이 (1,0)을 막으면 (1,1)만 남는다.
        Q = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]
        K = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        V = [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]
        mask = [[True, True, True], [False, True, True], [True, True, True]]
        layer = at.ScaledDotProductAttention(causal=True)
        _, weights = layer.forward(Q, K, V, mask=mask)
        self.assertAlmostEqual(weights[0][0], 1.0, places=12)
        self.assertAlmostEqual(weights[1][1], 1.0, places=12)
        self.assertEqual(weights[1][0], 0.0)
        # 조합 결과가 모든 행을 막으면 오류
        blocking = [[False, True, True], [True, True, True], [True, True, True]]
        with self.assertRaises(at.AttentionError):
            layer.forward(Q, K, V, mask=blocking)


class TestScaledDotProductBackward(unittest.TestCase):
    def _check_gradients(self, layer, Q, K, V, dOut, mask=None):
        def objective():
            out, _ = layer.forward(Q, K, V, mask=mask)
            return sum(
                g * value for grad_row, out_row in zip(dOut, out) for g, value in zip(grad_row, out_row)
            )

        objective()
        dQ, dK, dV = layer.backward(dOut)
        numeric_Q = _numerical_gradient(objective, Q)
        numeric_K = _numerical_gradient(objective, K)
        numeric_V = _numerical_gradient(objective, V)
        for r in range(len(Q)):
            for c in range(len(Q[0])):
                self.assertAlmostEqual(dQ[r][c], numeric_Q[r][c], delta=1e-5)
        for r in range(len(K)):
            for c in range(len(K[0])):
                self.assertAlmostEqual(dK[r][c], numeric_K[r][c], delta=1e-5)
        for r in range(len(V)):
            for c in range(len(V[0])):
                self.assertAlmostEqual(dV[r][c], numeric_V[r][c], delta=1e-5)
        return dQ, dK, dV

    def test_gradients_match_numerical_with_mask_and_different_dv(self):
        Q = [[0.4, -0.2, 0.7, 0.1], [0.0, 0.5, -0.3, 0.2], [0.8, 0.1, 0.2, -0.6]]
        K = [[0.1, 0.3, -0.2, 0.5], [0.4, -0.1, 0.6, 0.2], [-0.3, 0.2, 0.1, 0.4],
             [0.5, 0.5, -0.4, 0.0], [0.2, -0.6, 0.3, 0.1]]
        V = [[1.0, -0.5], [0.2, 0.8], [-0.4, 0.3], [0.6, 0.1], [0.0, -0.9]]
        dOut = [[0.5, -0.3], [0.2, 0.7], [-0.6, 0.1]]
        mask = [
            [True, True, False, False, True],
            [False, True, True, True, False],
            [True, False, False, True, True],
        ]
        layer = at.ScaledDotProductAttention()
        self._check_gradients(layer, Q, K, V, dOut, mask=mask)

    def test_gradients_match_numerical_unscaled(self):
        Q = [[0.4, -0.2, 0.7, 0.1], [0.0, 0.5, -0.3, 0.2], [0.8, 0.1, 0.2, -0.6]]
        K = [[0.1, 0.3, -0.2, 0.5], [0.4, -0.1, 0.6, 0.2], [-0.3, 0.2, 0.1, 0.4],
             [0.5, 0.5, -0.4, 0.0], [0.2, -0.6, 0.3, 0.1]]
        V = [[1.0, -0.5], [0.2, 0.8], [-0.4, 0.3], [0.6, 0.1], [0.0, -0.9]]
        dOut = [[0.5, -0.3], [0.2, 0.7], [-0.6, 0.1]]
        self._check_gradients(at.ScaledDotProductAttention(scale=1.0), Q, K, V, dOut)

    def test_gradients_match_numerical_causal(self):
        Q = [[0.4, -0.2, 0.7, 0.1], [0.0, 0.5, -0.3, 0.2], [0.8, 0.1, 0.2, -0.6], [0.1, 0.2, 0.3, 0.4]]
        K = [[0.1, 0.3, -0.2, 0.5], [0.4, -0.1, 0.6, 0.2], [-0.3, 0.2, 0.1, 0.4], [0.5, 0.5, -0.4, 0.0]]
        V = [[1.0, -0.5, 0.2], [0.2, 0.8, 0.1], [-0.4, 0.3, 0.6], [0.6, 0.1, -0.2]]
        dOut = [[0.5, -0.3, 0.1], [0.2, 0.7, -0.2], [-0.6, 0.1, 0.4], [0.3, 0.2, 0.5]]
        self._check_gradients(at.ScaledDotProductAttention(causal=True), Q, K, V, dOut)

    def test_fully_masked_key_column_gets_zero_gradient(self):
        Q = [[0.4, -0.2], [0.1, 0.5]]
        K = [[0.1, 0.3], [0.4, -0.1], [-0.3, 0.2]]
        V = [[1.0, 0.5], [0.2, 0.8], [-0.4, 0.3]]
        mask = [[True, False, True], [True, False, True]]
        dOut = [[0.5, -0.3], [0.2, 0.7]]
        layer = at.ScaledDotProductAttention()
        layer.forward(Q, K, V, mask=mask)
        _, dK, dV = layer.backward(dOut)
        self.assertEqual(dK[1], [0.0, 0.0])
        self.assertEqual(dV[1], [0.0, 0.0])

    def test_backward_requires_forward(self):
        layer = at.ScaledDotProductAttention()
        with self.assertRaises(at.AttentionError):
            layer.backward([[1.0]])

    def test_backward_shape_mismatch_raises(self):
        layer = at.ScaledDotProductAttention()
        layer.forward([[1.0, 0.0]], [[1.0, 0.0]], [[2.0, 3.0]])
        with self.assertRaises(at.AttentionError):
            layer.backward([[1.0], [1.0]])
        with self.assertRaises(at.AttentionError):
            layer.backward([[1.0, 2.0, 3.0]])

    def test_zero_dout_gives_zero_gradients(self):
        layer = at.ScaledDotProductAttention()
        layer.forward([[1.0, 0.5], [0.2, -0.3]], [[0.4, 0.1], [-0.2, 0.7]], [[1.0, 2.0], [3.0, 4.0]])
        dQ, dK, dV = layer.backward([[0.0, 0.0], [0.0, 0.0]])
        for matrix in (dQ, dK, dV):
            self.assertTrue(all(value == 0.0 for row in matrix for value in row))

    def test_gradients_are_linear_in_dout(self):
        Q = [[0.4, -0.2], [0.0, 0.5]]
        K = [[0.1, 0.3], [0.4, -0.1], [-0.3, 0.2]]
        V = [[1.0, -0.5], [0.2, 0.8], [-0.4, 0.3]]
        dOut = [[0.5, -0.3], [0.2, 0.7]]
        layer = at.ScaledDotProductAttention()
        layer.forward(Q, K, V)
        first = layer.backward(dOut)
        layer.forward(Q, K, V)
        doubled = layer.backward([[2.0 * value for value in row] for row in dOut])
        for a, b in zip(first, doubled):
            for row_a, row_b in zip(a, b):
                for value_a, value_b in zip(row_a, row_b):
                    self.assertAlmostEqual(value_b, 2.0 * value_a, places=12)


if __name__ == "__main__":
    unittest.main()
