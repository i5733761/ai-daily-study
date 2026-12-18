"""Day 05 - Multi-Head Attention 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day05 -q
    python3 -m unittest discover -s day05 -t . -v

검증하는 것
    1) 생성자 검증, d_k = d_model / num_heads, seed 재현성
    2) 파라미터 수가 head 수와 무관하다는 것(4*d^2 + 4*d)
    3) head 분할·이어 붙이기·출력 투영이 손 계산과 정확히 같은지
    4) causal 마스크: 가중치·출력·기울기가 미래로 흐르지 않는지
    5) 마스크 없음에서는 토큰 순서를 바꿔도 출력이 같이 바뀌는지(순서 등변성),
       위치 인코딩을 더하면 그 성질이 깨지는지
    6) backward가 수치 미분과 일치하는지(bias·causal 포함), zero_grad·step 동작
"""

from __future__ import annotations

import math
import random
import unittest

try:  # 패키지로 import 될 때
    from . import attention as at
except ImportError:  # 폴더 안에서 단독 실행될 때
    import attention as at  # type: ignore[no-redef]


def _linear(X, W, b):
    n = len(X)
    d_in = len(X[0])
    d_out = len(W[0])
    out = []
    for i in range(n):
        row = []
        for j in range(d_out):
            total = b[j] if b is not None else 0.0
            for t in range(d_in):
                total += X[i][t] * W[t][j]
            row.append(total)
        out.append(row)
    return out


def _manual_mha(model, X, mask=None):
    Q = _linear(X, model.W_q, model.b_q)
    K = _linear(X, model.W_k, model.b_k)
    V = _linear(X, model.W_v, model.b_v)
    d_k = model.d_k
    outs = []
    weights = []
    for h in range(model.num_heads):
        start = h * d_k
        end = start + d_k
        Qh = [row[start:end] for row in Q]
        Kh = [row[start:end] for row in K]
        Vh = [row[start:end] for row in V]
        layer = at.ScaledDotProductAttention(scale=model.scale, causal=model.causal)
        oh, wh = layer.forward(Qh, Kh, Vh, mask=mask)
        outs.append(oh)
        weights.append(wh)
    concat = []
    for i in range(len(X)):
        row = []
        for h in range(model.num_heads):
            row.extend(outs[h][i])
        concat.append(row)
    return _linear(concat, model.W_o, model.b_o), weights


def _numerical_gradient_matrix(fn, matrix, h=1e-6):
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


def _numerical_gradient_vector(fn, vector, h=1e-6):
    grads = [0.0] * len(vector)
    for i in range(len(vector)):
        original = vector[i]
        vector[i] = original + h
        plus = fn()
        vector[i] = original - h
        minus = fn()
        vector[i] = original
        grads[i] = (plus - minus) / (2 * h)
    return grads


class TestConstruction(unittest.TestCase):
    def test_bad_constructor_arguments(self):
        bad_kwargs = (
            {"d_model": 0, "num_heads": 1},
            {"d_model": 8, "num_heads": 0},
            {"d_model": 8, "num_heads": 3},  # 나누어떨어지지 않음
            {"d_model": 8, "num_heads": 2, "causal": "yes"},
            {"d_model": 8, "num_heads": 2, "bias": "yes"},
            {"d_model": 8, "num_heads": 2, "seed": True},
            {"d_model": 8, "num_heads": 2, "scale": float("nan")},
            {"d_model": 8.0, "num_heads": 2},
        )
        for kwargs in bad_kwargs:
            with self.assertRaises(at.AttentionError):
                at.MultiHeadAttention(**kwargs)  # type: ignore[arg-type]

    def test_describe_and_d_k(self):
        model = at.MultiHeadAttention(d_model=8, num_heads=2, seed=0)
        self.assertEqual(model.d_k, 4)
        info = model.describe()
        self.assertEqual(info["d_model"], 8)
        self.assertEqual(info["num_heads"], 2)
        self.assertEqual(info["d_k"], 4)
        self.assertEqual(info["num_parameters"], 288)
        self.assertEqual(model.num_parameters(), 288)

    def test_reproducible_with_seed(self):
        a = at.MultiHeadAttention(4, 2, seed=11)
        b = at.MultiHeadAttention(4, 2, seed=11)
        c = at.MultiHeadAttention(4, 2, seed=12)
        self.assertEqual(a.W_q, b.W_q)
        self.assertEqual(a.W_o, b.W_o)
        self.assertNotEqual(a.W_q, c.W_q)

    def test_parameter_count_independent_of_heads(self):
        counts = [at.MultiHeadAttention(8, heads, seed=0).num_parameters() for heads in (1, 2, 4, 8)]
        self.assertEqual(counts, [288, 288, 288, 288])
        no_bias = [at.MultiHeadAttention(8, heads, bias=False, seed=0).num_parameters() for heads in (1, 2, 4)]
        self.assertEqual(no_bias, [256, 256, 256])

    def test_parameter_pairs_shapes(self):
        model = at.MultiHeadAttention(4, 2, bias=True, seed=0)
        pairs = model.parameter_pairs()
        self.assertEqual(len(pairs), 8)
        self.assertEqual(len(model.parameter_pairs()[0][0]), 4)
        self.assertEqual(len(model.parameter_pairs()[0][0][0]), 4)
        for values, grads in pairs:
            if isinstance(values[0], list):
                self.assertEqual(len(grads), len(values))
                self.assertTrue(all(g == 0.0 for row in grads for g in row))
            else:
                self.assertEqual(len(grads), len(values))
                self.assertTrue(all(g == 0.0 for g in grads))
        no_bias = at.MultiHeadAttention(4, 2, bias=False, seed=0)
        self.assertEqual(len(no_bias.parameter_pairs()), 4)

    def test_bias_initialized_zero(self):
        model = at.MultiHeadAttention(4, 2, seed=0)
        self.assertEqual(model.b_q, [0.0] * 4)
        self.assertEqual(model.b_o, [0.0] * 4)
        no_bias = at.MultiHeadAttention(4, 2, bias=False, seed=0)
        self.assertIsNone(no_bias.b_q)


class TestForward(unittest.TestCase):
    def setUp(self):
        rng = random.Random(5)
        self.X = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(3)]

    def test_output_and_weight_shapes(self):
        model = at.MultiHeadAttention(4, 2, seed=1)
        out, weights = model.forward(self.X)
        self.assertEqual(len(out), 3)
        self.assertEqual(len(out[0]), 4)
        self.assertEqual(len(weights), 2)
        for head_weights in weights:
            self.assertEqual(len(head_weights), 3)
            self.assertEqual(len(head_weights[0]), 3)
            for row in head_weights:
                self.assertAlmostEqual(sum(row), 1.0, places=12)

    def test_num_heads_one_matches_manual(self):
        model = at.MultiHeadAttention(4, 1, seed=2)
        model.b_q = [0.1, -0.2, 0.3, 0.0]
        model.b_k = [0.0, 0.05, -0.1, 0.2]
        model.b_v = [-0.1, 0.0, 0.1, 0.05]
        model.b_o = [0.2, -0.1, 0.0, 0.3]
        out, weights = model.forward(self.X)
        expected_out, expected_weights = _manual_mha(model, self.X)
        for r in range(3):
            for c in range(4):
                self.assertAlmostEqual(out[r][c], expected_out[r][c], places=12)
        for r in range(3):
            for c in range(3):
                self.assertAlmostEqual(weights[0][r][c], expected_weights[0][r][c], places=12)

    def test_num_heads_two_matches_manual_split(self):
        model = at.MultiHeadAttention(4, 2, seed=3)
        out, weights = model.forward(self.X)
        expected_out, expected_weights = _manual_mha(model, self.X)
        for r in range(3):
            for c in range(4):
                self.assertAlmostEqual(out[r][c], expected_out[r][c], places=12)
        for h in range(2):
            for r in range(3):
                for c in range(3):
                    self.assertAlmostEqual(weights[h][r][c], expected_weights[h][r][c], places=12)

    def test_heads_have_different_weights(self):
        model = at.MultiHeadAttention(4, 2, seed=4)
        _, weights = model.forward(self.X)
        self.assertNotEqual(weights[0], weights[1])

    def test_bias_false_matches_manual(self):
        model = at.MultiHeadAttention(4, 2, bias=False, seed=5)
        out, weights = model.forward(self.X)
        expected_out, expected_weights = _manual_mha(model, self.X)
        self.assertEqual(out, expected_out)
        self.assertEqual(weights, expected_weights)

    def test_scale_override_matches_manual(self):
        model = at.MultiHeadAttention(4, 2, scale=1.0, seed=6)
        out, _ = model.forward(self.X)
        expected_out, _ = _manual_mha(model, self.X)
        for r in range(3):
            for c in range(4):
                self.assertAlmostEqual(out[r][c], expected_out[r][c], places=12)

    def test_d_k_one_still_works(self):
        model = at.MultiHeadAttention(4, 4, seed=7)
        out, weights = model.forward(self.X)
        self.assertEqual(len(weights), 4)
        self.assertEqual(len(out[0]), 4)

    def test_forward_shape_mismatch_raises(self):
        model = at.MultiHeadAttention(4, 2, seed=0)
        with self.assertRaises(at.AttentionError):
            model.forward([[1.0, 2.0, 3.0]])


class TestMasksAndOrder(unittest.TestCase):
    def setUp(self):
        rng = random.Random(9)
        self.X = [[rng.gauss(0.0, 1.0) for _ in range(8)] for _ in range(4)]

    def test_causal_mask_zeroes_future_in_every_head(self):
        model = at.MultiHeadAttention(8, 2, causal=True, seed=1)
        _, weights = model.forward(self.X)
        for head_weights in weights:
            for i in range(4):
                self.assertAlmostEqual(sum(head_weights[i]), 1.0, places=12)
                for j in range(i + 1, 4):
                    self.assertEqual(head_weights[i][j], 0.0)

    def test_causal_output_independent_of_future_tokens(self):
        model = at.MultiHeadAttention(8, 2, causal=True, seed=1)
        base, _ = model.forward(self.X)
        perturbed = [list(row) for row in self.X]
        perturbed[3] = [value + 1.5 for value in perturbed[3]]
        changed, _ = model.forward(perturbed)
        for i in range(3):
            for t in range(8):
                self.assertEqual(changed[i][t], base[i][t])
        self.assertTrue(any(changed[3][t] != base[3][t] for t in range(8)))

    def test_full_attention_depends_on_future_tokens(self):
        model = at.MultiHeadAttention(8, 2, causal=False, seed=1)
        base, _ = model.forward(self.X)
        perturbed = [list(row) for row in self.X]
        perturbed[3] = [value + 1.5 for value in perturbed[3]]
        changed, _ = model.forward(perturbed)
        self.assertTrue(any(abs(changed[0][t] - base[0][t]) > 1e-6 for t in range(8)))

    def test_explicit_mask_blocks_keys(self):
        model = at.MultiHeadAttention(8, 2, causal=False, seed=1)
        mask = [[True, True, True, False] for _ in range(4)]
        _, weights = model.forward(self.X, mask=mask)
        for head_weights in weights:
            for row in head_weights:
                self.assertEqual(row[3], 0.0)
                self.assertAlmostEqual(sum(row), 1.0, places=12)

    def test_permutation_equivariance(self):
        model = at.MultiHeadAttention(8, 2, seed=2)
        base, base_weights = model.forward(self.X)
        perm = [2, 0, 3, 1]
        X_perm = [list(self.X[perm[i]]) for i in range(4)]
        out_perm, weights_perm = model.forward(X_perm)
        for i in range(4):
            for t in range(8):
                self.assertAlmostEqual(out_perm[i][t], base[perm[i]][t], places=12)
        for h in range(2):
            for i in range(4):
                for j in range(4):
                    self.assertAlmostEqual(
                        weights_perm[h][i][j], base_weights[h][perm[i]][perm[j]], places=12
                    )

    def test_positional_encoding_breaks_permutation_equivariance(self):
        model = at.MultiHeadAttention(8, 2, seed=2)
        pe = at.sinusoidal_positional_encoding(4, 8)
        X_pe = [[self.X[i][t] + pe[i][t] for t in range(8)] for i in range(4)]
        perm = [2, 0, 3, 1]
        X_pe_perm = [[self.X[perm[i]][t] + pe[i][t] for t in range(8)] for i in range(4)]
        out_pe, _ = model.forward(X_pe)
        out_pe_perm, _ = model.forward(X_pe_perm)
        difference = max(
            abs(out_pe_perm[i][t] - out_pe[perm[i]][t]) for i in range(4) for t in range(8)
        )
        self.assertGreater(difference, 1e-3)


class TestBackward(unittest.TestCase):
    def _check_all_gradients(self, model, X, dY):
        def objective():
            out, _ = model.forward(X)
            return sum(
                g * value for grad_row, out_row in zip(dY, out) for g, value in zip(grad_row, out_row)
            )

        objective()
        dX = model.backward(dY)
        analytic = [(values, [row[:] if isinstance(row, list) else row for row in grads]) for values, grads in model.parameter_pairs()]
        # 파라미터 기울기를 복사해 둔 뒤 수치 미분과 비교한다.
        saved = []
        for values, grads in model.parameter_pairs():
            if isinstance(values[0], list):
                saved.append([row[:] for row in grads])
            else:
                saved.append(list(grads))

        numeric_X = _numerical_gradient_matrix(objective, X)
        for r in range(len(X)):
            for c in range(len(X[0])):
                self.assertAlmostEqual(dX[r][c], numeric_X[r][c], delta=1e-5)

        for (values, _), saved_grads in zip(analytic, saved):
            if isinstance(values[0], list):
                numeric = _numerical_gradient_matrix(objective, values)
                for r in range(len(values)):
                    for c in range(len(values[0])):
                        self.assertAlmostEqual(saved_grads[r][c], numeric[r][c], delta=1e-5)
            else:
                numeric = _numerical_gradient_vector(objective, values)
                for i in range(len(values)):
                    self.assertAlmostEqual(saved_grads[i], numeric[i], delta=1e-5)

    def setUp(self):
        rng = random.Random(17)
        self.X = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(3)]
        self.dY = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(3)]

    def test_gradients_match_numerical_bias_true(self):
        model = at.MultiHeadAttention(4, 2, bias=True, seed=1)
        self._check_all_gradients(model, self.X, self.dY)

    def test_gradients_match_numerical_bias_false(self):
        model = at.MultiHeadAttention(4, 2, bias=False, seed=1)
        self._check_all_gradients(model, self.X, self.dY)

    def test_gradients_match_numerical_causal(self):
        rng = random.Random(18)
        X = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(4)]
        dY = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(4)]
        model = at.MultiHeadAttention(4, 2, causal=True, bias=True, seed=1)
        self._check_all_gradients(model, X, dY)

    def test_gradients_match_numerical_scale_override(self):
        model = at.MultiHeadAttention(4, 2, scale=1.0, bias=True, seed=1)
        self._check_all_gradients(model, self.X, self.dY)

    def test_backward_requires_forward(self):
        model = at.MultiHeadAttention(4, 2, seed=0)
        with self.assertRaises(at.AttentionError):
            model.backward(self.dY)

    def test_backward_shape_mismatch_raises(self):
        model = at.MultiHeadAttention(4, 2, seed=0)
        model.forward(self.X)
        with self.assertRaises(at.AttentionError):
            model.backward([[1.0] * 4])
        with self.assertRaises(at.AttentionError):
            model.backward([[1.0] * 3])

    def test_causal_gradient_leakage_zero(self):
        rng = random.Random(19)
        X = [[rng.gauss(0.0, 1.0) for _ in range(6)] for _ in range(4)]
        dY = [[1.0 if i == 0 else 0.0 for _ in range(6)] for i in range(4)]
        causal = at.MultiHeadAttention(6, 2, causal=True, seed=3)
        causal.forward(X)
        dX_causal = causal.backward(dY)
        for i in range(1, 4):
            self.assertEqual(dX_causal[i], [0.0] * 6)
        self.assertTrue(any(value != 0.0 for value in dX_causal[0]))

        full = at.MultiHeadAttention(6, 2, causal=False, seed=3)
        full.forward(X)
        dX_full = full.backward(dY)
        self.assertTrue(any(abs(value) > 1e-12 for i in range(1, 4) for value in dX_full[i]))

    def test_zero_dout_gives_zero_gradients(self):
        model = at.MultiHeadAttention(4, 2, seed=1)
        model.forward(self.X)
        dX = model.backward([[0.0] * 4 for _ in range(3)])
        self.assertTrue(all(value == 0.0 for row in dX for value in row))
        self.assertEqual(model.gradient_norm(), 0.0)

    def test_zero_grad_resets_and_gradient_norm(self):
        model = at.MultiHeadAttention(4, 2, seed=1)
        model.zero_grad()
        self.assertEqual(model.gradient_norm(), 0.0)
        model.forward(self.X)
        model.backward(self.dY)
        self.assertGreater(model.gradient_norm(), 0.0)
        model.zero_grad()
        self.assertEqual(model.gradient_norm(), 0.0)

    def test_gradients_linear_in_dout(self):
        model = at.MultiHeadAttention(4, 2, seed=1)
        model.forward(self.X)
        dX1 = model.backward(self.dY)
        grads1 = [list(g) if not isinstance(g[0], list) else [row[:] for row in g] for _, g in model.parameter_pairs()]
        model.forward(self.X)
        dX2 = model.backward([[2.0 * value for value in row] for row in self.dY])
        grads2 = [g for _, g in model.parameter_pairs()]
        for a, b in zip(dX1, dX2):
            for x, y in zip(a, b):
                self.assertAlmostEqual(y, 2.0 * x, places=10)
        for g1, g2 in zip(grads1, grads2):
            if isinstance(g1[0], list):
                for row1, row2 in zip(g1, g2):
                    for x, y in zip(row1, row2):
                        self.assertAlmostEqual(y, 2.0 * x, places=10)
            else:
                for x, y in zip(g1, g2):
                    self.assertAlmostEqual(y, 2.0 * x, places=10)

    def test_gradients_are_deterministic(self):
        a = at.MultiHeadAttention(4, 2, seed=1)
        b = at.MultiHeadAttention(4, 2, seed=1)
        a.forward(self.X)
        b.forward(self.X)
        a.backward(self.dY)
        b.backward(self.dY)
        for (_, ga), (_, gb) in zip(a.parameter_pairs(), b.parameter_pairs()):
            self.assertEqual(ga, gb)

    def test_step_reduces_loss(self):
        rng = random.Random(23)
        X = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(3)]
        Y = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(3)]
        model = at.MultiHeadAttention(4, 2, seed=4)

        def loss():
            out, _ = model.forward(X)
            return sum((a - b) ** 2 for r1, r2 in zip(out, Y) for a, b in zip(r1, r2)) / 12

        before = loss()
        for _ in range(40):
            out, _ = model.forward(X)
            dY = [[2.0 * (out[i][j] - Y[i][j]) / 12 for j in range(4)] for i in range(3)]
            model.backward(dY)
            model.step(0.1)
        after = loss()
        self.assertLess(after, before)

    def test_step_rejects_bad_learning_rate(self):
        model = at.MultiHeadAttention(4, 2, seed=0)
        for bad in (0.0, -0.1, float("nan"), float("inf")):
            with self.assertRaises(at.AttentionError):
                model.step(bad)


if __name__ == "__main__":
    unittest.main()
