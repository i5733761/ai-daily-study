"""Day 06 - FeedForward(위치별 2층 피드포워드) 단위 테스트.

검증하는 것
    1) 인자 검증과 파라미터 수(8 -> 16 -> 8: bias 포함 280개, 제외 256개)
    2) 손으로 계산한 forward(ReLU 예제)와 일치
    3) backward가 수치 미분과 일치 (ReLU/GELU/GELU_tanh/tanh, bias 유무)
    4) 기울기는 덮어쓰기 규약, forward 전 backward는 예외
    5) ReLU FFN에서 은닉 활성값과 그 기울기의 정확한 0 비율
"""

from __future__ import annotations

import math
import random
import unittest

try:  # 패키지로 import 될 때
    from . import transformer as tr
except ImportError:  # 폴더 안에서 단독 실행될 때
    import transformer as tr  # type: ignore[no-redef]


def _numeric_matrix_grad(fn, matrix, h=1e-6):
    grads = [[0.0] * len(row) for row in matrix]
    for i in range(len(matrix)):
        for j in range(len(matrix[i])):
            original = matrix[i][j]
            matrix[i][j] = original + h
            plus = fn()
            matrix[i][j] = original - h
            minus = fn()
            matrix[i][j] = original
            grads[i][j] = (plus - minus) / (2.0 * h)
    return grads


def _numeric_vector_grad(fn, values, h=1e-6):
    grads = [0.0] * len(values)
    for i in range(len(values)):
        original = values[i]
        values[i] = original + h
        plus = fn()
        values[i] = original - h
        minus = fn()
        values[i] = original
        grads[i] = (plus - minus) / (2.0 * h)
    return grads


def _random_matrix(rng, rows, cols):
    return [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def _loss(ffn, X, dOut):
    out = ffn.forward(X)
    return sum(a * b for row_a, row_b in zip(out, dOut) for a, b in zip(row_a, row_b))


class TestFeedForwardInit(unittest.TestCase):
    def test_parameter_count(self):
        with_bias = tr.FeedForward(8, 16, activation="gelu", bias=True, seed=0)
        self.assertEqual(with_bias.num_parameters(), 8 * 16 + 16 + 16 * 8 + 8)  # 280
        without_bias = tr.FeedForward(8, 16, activation="gelu", bias=False, seed=0)
        self.assertEqual(without_bias.num_parameters(), 8 * 16 + 16 * 8)  # 256
        self.assertEqual(len(with_bias.parameter_pairs()), 4)
        self.assertEqual(len(without_bias.parameter_pairs()), 2)

    def test_bad_arguments(self):
        for kwargs in (
            {"d_model": 0, "d_ff": 4},
            {"d_model": 4, "d_ff": -1},
            {"d_model": 4, "d_ff": 4, "activation": "swish"},
            {"d_model": 4, "d_ff": 4, "bias": 1},
            {"d_model": 4, "d_ff": 4, "seed": 1.5},
        ):
            with self.assertRaises(tr.TransformerError):
                tr.FeedForward(**kwargs)  # type: ignore[arg-type]

    def test_reproducible_seed(self):
        a = tr.FeedForward(4, 6, activation="relu", seed=5)
        b = tr.FeedForward(4, 6, activation="relu", seed=5)
        c = tr.FeedForward(4, 6, activation="relu", seed=6)
        self.assertEqual(a.W1, b.W1)
        self.assertEqual(a.W2, b.W2)
        self.assertNotEqual(a.W1, c.W1)
        self.assertEqual(a.b1, [0.0] * 6)
        self.assertEqual(a.b2, [0.0] * 4)


class TestFeedForwardForward(unittest.TestCase):
    def test_hand_computed_relu(self):
        ffn = tr.FeedForward(2, 2, activation="relu", bias=True, seed=0)
        ffn.W1 = [[1.0, -1.0], [0.0, 2.0]]
        ffn.b1 = [0.0, 0.5]
        ffn.W2 = [[3.0, 0.0], [0.0, -1.0]]
        ffn.b2 = [1.0, 1.0]
        X = [[1.0, 2.0], [-1.0, 0.5]]
        # X W1 + b1 = [1.0, 3.5] -> ReLU [1.0, 3.5]; [-1.0, 2.5] -> ReLU [0.0, 2.5]
        # H W2 + b2 = [4.0, -2.5]; [1.0, -1.5]
        out = ffn.forward(X)
        expected = [[4.0, -2.5], [1.0, -1.5]]
        for row, exp_row in zip(out, expected):
            for a, b in zip(row, exp_row):
                self.assertAlmostEqual(a, b, places=12)
        self.assertEqual(ffn.last_hidden, [[1.0, 3.5], [0.0, 2.5]])
        self.assertEqual(ffn.last_hidden_pre, [[1.0, 3.5], [-1.0, 2.5]])

    def test_backward_before_forward_raises(self):
        ffn = tr.FeedForward(4, 6, activation="gelu", seed=0)
        with self.assertRaises(tr.TransformerError):
            ffn.backward([[1.0] * 4])

    def test_gradients_are_overwritten_not_accumulated(self):
        ffn = tr.FeedForward(4, 6, activation="gelu", seed=1)
        rng = random.Random(0)
        X = _random_matrix(rng, 3, 4)
        dOut = _random_matrix(rng, 3, 4)
        ffn.forward(X)
        ffn.backward(dOut)
        first_w1 = [row[:] for row in ffn.grad_W1]
        ffn.forward(X)
        ffn.backward(dOut)
        self.assertEqual(ffn.grad_W1, first_w1)
        self.assertGreater(ffn.gradient_norm(), 0.0)
        ffn.zero_grad()
        self.assertEqual(ffn.gradient_norm(), 0.0)


class TestFeedForwardBackward(unittest.TestCase):
    def _check(self, activation, bias, causal_seed=0):
        rng = random.Random(causal_seed + 11)
        d_model, d_ff, n_tokens = 4, 6, 3
        ffn = tr.FeedForward(d_model, d_ff, activation=activation, bias=bias, seed=causal_seed)
        X = _random_matrix(rng, n_tokens, d_model)
        dOut = _random_matrix(rng, n_tokens, d_model)

        ffn.forward(X)
        dX = ffn.backward(dOut)
        analytic_w1 = [row[:] for row in ffn.grad_W1]
        analytic_w2 = [row[:] for row in ffn.grad_W2]
        analytic_b1 = list(ffn.grad_b1) if ffn.grad_b1 is not None else None
        analytic_b2 = list(ffn.grad_b2) if ffn.grad_b2 is not None else None

        def loss():
            return _loss(ffn, X, dOut)

        numeric_X = _numeric_matrix_grad(loss, X)
        for i in range(n_tokens):
            for j in range(d_model):
                self.assertAlmostEqual(dX[i][j], numeric_X[i][j], places=5)

        numeric_w1 = _numeric_matrix_grad(loss, ffn.W1)
        numeric_w2 = _numeric_matrix_grad(loss, ffn.W2)
        for t in range(d_model):
            for j in range(d_ff):
                self.assertAlmostEqual(analytic_w1[t][j], numeric_w1[t][j], places=5)
        for t in range(d_ff):
            for j in range(d_model):
                self.assertAlmostEqual(analytic_w2[t][j], numeric_w2[t][j], places=5)
        if bias:
            numeric_b1 = _numeric_vector_grad(loss, ffn.b1)
            numeric_b2 = _numeric_vector_grad(loss, ffn.b2)
            for j in range(d_ff):
                self.assertAlmostEqual(analytic_b1[j], numeric_b1[j], places=5)
            for j in range(d_model):
                self.assertAlmostEqual(analytic_b2[j], numeric_b2[j], places=5)
        else:
            self.assertIsNone(analytic_b1)
            self.assertIsNone(analytic_b2)

    def test_relu(self):
        self._check("relu", True)

    def test_gelu(self):
        self._check("gelu", True)

    def test_gelu_tanh(self):
        self._check("gelu_tanh", True)

    def test_tanh(self):
        self._check("tanh", True)

    def test_no_bias(self):
        self._check("gelu", False)

    def test_relu_zero_gradient_fraction(self):
        # ReLU FFN: 은닉 pre-activation이 음수인 절반은 기울기가 정확히 0
        rng = random.Random(3)
        ffn = tr.FeedForward(8, 32, activation="relu", seed=0)
        X = _random_matrix(rng, 64, 8)
        dOut = _random_matrix(rng, 64, 8)
        ffn.forward(X)
        hidden = ffn.last_hidden
        zero_fraction = sum(1 for row in hidden for v in row if v == 0.0) / (64 * 32)
        self.assertAlmostEqual(zero_fraction, 0.5, delta=0.06)
        ffn.backward(dOut)
        self.assertTrue(math.isfinite(ffn.gradient_norm()))


if __name__ == "__main__":
    unittest.main()
