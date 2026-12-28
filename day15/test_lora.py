"""Day 15 - LoRA 핵심 구현 테스트: 검증 · 행렬 도우미 · LoRALinear 순/역전파 · 병합 · 저랭크 생성.

    python3 -m pytest day15 -q
    python3 -m unittest discover -s day15 -t . -v
"""

from __future__ import annotations

import math
import random
import unittest

try:  # 패키지로 import 될 때
    from . import lora as lr
except ImportError:  # 폴더 안에서 단독 실행될 때
    import lora as lr  # type: ignore[no-redef]


def _randn(rows: int, cols: int, seed: int, scale: float = 1.0) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) * scale for _ in range(cols)] for _ in range(rows)]


def _fill_adapter(layer: lr.LoRALinear, seed: int, scale: float = 0.4) -> None:
    rng = random.Random(seed)
    assert layer.A is not None and layer.B is not None
    for i in range(len(layer.A)):
        for j in range(len(layer.A[0])):
            layer.A[i][j] = rng.gauss(0.0, scale)
    for i in range(len(layer.B)):
        for j in range(len(layer.B[0])):
            layer.B[i][j] = rng.gauss(0.0, scale)


class TestMatrixHelpers(unittest.TestCase):
    def test_zeros_and_copy(self):
        m = lr.zeros_matrix(2, 3)
        self.assertEqual(m, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        m[0][0] = 5.0
        self.assertEqual(m[1][0], 0.0)
        v = lr.zeros_vector(3)
        self.assertEqual(v, [0.0, 0.0, 0.0])
        for bad in (0, -1, 1.5, True):
            with self.assertRaises(lr.LoRAError):
                lr.zeros_matrix(bad, 2)  # type: ignore[arg-type]
            with self.assertRaises(lr.LoRAError):
                lr.zeros_vector(bad)  # type: ignore[arg-type]
        original = [[1, 2], [3, 4]]
        copied = lr.copy_matrix(original)
        self.assertEqual(copied, [[1.0, 2.0], [3.0, 4.0]])
        copied[0][0] = 99.0
        self.assertEqual(original[0][0], 1)

    def test_check_matrix_valid_and_errors(self):
        self.assertEqual(lr.check_matrix([[1, 2], [3, 4]]), [[1.0, 2.0], [3.0, 4.0]])
        for bad in ([], [[]], [[1, 2], [3]], [["a"]], [[True]], [[float("nan")]], [[float("inf")]], "abc"):
            with self.assertRaises(lr.LoRAError):
                lr.check_matrix(bad)
        with self.assertRaises(lr.LoRAError):
            lr._as_vector([], "v")
        with self.assertRaises(lr.LoRAError):
            lr._as_vector([1.0, "x"], "v")
        with self.assertRaises(lr.LoRAError):
            lr._as_vector([1.0, float("inf")], "v")
        self.assertEqual(lr._as_vector([1, 2]), [1.0, 2.0])

    def test_transpose_matmul_matvec(self):
        a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        self.assertEqual(lr.transpose(a), [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
        b = [[1.0, 0.0], [0.0, 1.0], [2.0, -1.0]]
        out = lr.matmul(a, b)
        self.assertEqual(len(out), 2)
        self.assertEqual(len(out[0]), 2)
        self.assertAlmostEqual(out[0][0], 1 * 1 + 2 * 0 + 3 * 2, places=12)
        self.assertAlmostEqual(out[1][1], 4 * 0 + 5 * 1 + 6 * -1, places=12)
        self.assertEqual(lr.matvec([[2.0, 0.0], [0.0, 3.0]], [4.0, 5.0]), [8.0, 15.0])
        with self.assertRaises(lr.LoRAError):
            lr.matmul([[1.0, 2.0]], [[1.0, 2.0]])  # 안쪽 차원 2 vs 1
        with self.assertRaises(lr.LoRAError):
            lr.matvec([[1.0, 2.0]], [1.0])
        with self.assertRaises(lr.LoRAError):
            lr.transpose([])

    def test_add_sub_scale_norms(self):
        a = [[1.0, 2.0], [3.0, 4.0]]
        b = [[10.0, 20.0], [30.0, 40.0]]
        self.assertEqual(lr.add_matrices(a, b), [[11.0, 22.0], [33.0, 44.0]])
        self.assertEqual(lr.sub_matrices(b, a), [[9.0, 18.0], [27.0, 36.0]])
        self.assertEqual(lr.scale_matrix(a, 2.0), [[2.0, 4.0], [6.0, 8.0]])
        self.assertEqual(lr.frobenius_norm([[3.0, 0.0], [0.0, 4.0]]), 5.0)
        self.assertEqual(lr.max_abs_difference(a, b), 36.0)
        self.assertAlmostEqual(lr.relative_l2_difference(a, a), 0.0, places=15)
        self.assertAlmostEqual(lr.relative_l2_difference([[0.0]], [[3.0]]), 1.0, places=15)
        with self.assertRaises(lr.LoRAError):
            lr.add_matrices(a, [[1.0]])
        with self.assertRaises(lr.LoRAError):
            lr.sub_matrices(a, [[1.0]])
        with self.assertRaises(lr.LoRAError):
            lr.scale_matrix(a, True)  # type: ignore[arg-type]
        target = [[1.0, 2.0]]
        lr.add_inplace(target, [[3.0, 4.0]])
        self.assertEqual(target, [[4.0, 6.0]])
        with self.assertRaises(lr.LoRAError):
            lr.add_inplace(target, [[1.0]])
        vec = [1.0, 2.0]
        lr.add_vector_inplace(vec, [3.0, 4.0])
        self.assertEqual(vec, [4.0, 6.0])
        with self.assertRaises(lr.LoRAError):
            lr.add_vector_inplace(vec, [1.0])

    def test_lora_scaling(self):
        self.assertEqual(lr.lora_scaling(None, None), 1.0)
        with self.assertRaises(lr.LoRAError):
            lr.lora_scaling(None, 4.0)
        self.assertEqual(lr.lora_scaling(4, None), 1.0)
        self.assertEqual(lr.lora_scaling(4, 8), 2.0)
        self.assertEqual(lr.lora_scaling(4, 0), 0.0)
        with self.assertRaises(lr.LoRAError):
            lr.lora_scaling(4, -1.0)
        with self.assertRaises(lr.LoRAError):
            lr.lora_scaling(4, float("nan"))
        with self.assertRaises(lr.LoRAError):
            lr.lora_scaling(0, 4.0)


class TestLoRALinearInit(unittest.TestCase):
    def test_invalid_arguments(self):
        with self.assertRaises(lr.LoRAError):
            lr.LoRALinear(0, 4)
        with self.assertRaises(lr.LoRAError):
            lr.LoRALinear(4, -1)
        with self.assertRaises(lr.LoRAError):
            lr.LoRALinear(4, 4, rank=0)
        with self.assertRaises(lr.LoRAError):
            lr.LoRALinear(4, 4, rank=True)  # type: ignore[arg-type]
        with self.assertRaises(lr.LoRAError):
            lr.LoRALinear(4, 4, rank=2, alpha=-1.0)
        with self.assertRaises(lr.LoRAError):
            lr.LoRALinear(4, 4, rank=None, alpha=2.0)
        with self.assertRaises(lr.LoRAError):
            lr.LoRALinear(4, 4, rank=2, frozen=True)
        with self.assertRaises(lr.LoRAError):
            lr.LoRALinear(4, 4, bias="yes")  # type: ignore[arg-type]
        with self.assertRaises(lr.LoRAError):
            lr.LoRALinear(4, 4, frozen="no")  # type: ignore[arg-type]
        with self.assertRaises(lr.LoRAError):
            lr.LoRALinear(4, 4, seed=1.5)  # type: ignore[arg-type]
        with self.assertRaises(lr.LoRAError):
            lr.LoRALinear(4, 4, base_weight=[[1.0, 2.0]])  # 모양 (4,4) 아님
        with self.assertRaises(lr.LoRAError):
            lr.LoRALinear(4, 4, base_bias=[1.0, 2.0])  # 길이 4 아님
        with self.assertRaises(lr.LoRAError):
            lr.LoRALinear(4, 4, bias=False, base_bias=[1.0, 2.0, 3.0, 4.0])

    def test_default_init_b_zero_and_deterministic(self):
        layer = lr.LoRALinear(8, 4, rank=2, seed=11)
        assert layer.A is not None and layer.B is not None
        self.assertTrue(all(v == 0.0 for row in layer.B for v in row))
        self.assertEqual(layer.scaling, 1.0)
        self.assertEqual(layer.alpha, 2.0)
        bound = 1.0 / math.sqrt(8)
        self.assertTrue(all(abs(v) <= bound + 1e-15 for row in layer.A for v in row))
        self.assertEqual(lr.frobenius_norm(layer.delta_weight()), 0.0)
        other = lr.LoRALinear(8, 4, rank=2, seed=11)
        self.assertEqual(layer.W, other.W)
        self.assertEqual(layer.A, other.A)
        self.assertEqual(layer.B, other.B)
        different = lr.LoRALinear(8, 4, rank=2, seed=12)
        self.assertNotEqual(layer.W, different.W)
        self.assertNotEqual(layer.A, different.A)
        self.assertEqual(layer.b, [0.0, 0.0, 0.0, 0.0])
        no_bias = lr.LoRALinear(8, 4, rank=2, bias=False, seed=11)
        self.assertIsNone(no_bias.b)
        self.assertIsNone(no_bias.grad_b)

    def test_base_weight_copied(self):
        w = [[1.0, 2.0], [3.0, 4.0]]
        b = [0.5, -0.5]
        layer = lr.LoRALinear(2, 2, rank=1, base_weight=w, base_bias=b)
        layer.W[0][0] = 99.0
        layer.b[0] = 99.0  # type: ignore[index]
        self.assertEqual(w[0][0], 1.0)
        self.assertEqual(b[0], 0.5)

    def test_parameter_counts_and_pairs(self):
        lora = lr.LoRALinear(24, 16, rank=4, alpha=8.0)
        self.assertEqual(lora.num_base_parameters(), 24 * 16 + 16)
        self.assertEqual(lora.num_adapter_parameters(), 4 * (24 + 16))
        self.assertEqual(lora.num_trainable_parameters(), 160)
        pairs = lora.parameter_pairs()
        self.assertEqual(len(pairs), 2)
        self.assertIs(pairs[0][0], lora.A)
        self.assertIs(pairs[1][0], lora.B)
        self.assertIs(pairs[0][1], lora.grad_A)
        self.assertIs(pairs[1][1], lora.grad_B)

        full = lr.LoRALinear(24, 16, rank=None, seed=1)
        self.assertEqual(full.num_adapter_parameters(), 0)
        self.assertEqual(full.num_trainable_parameters(), 24 * 16 + 16)
        pairs_full = full.parameter_pairs()
        self.assertEqual(len(pairs_full), 2)
        self.assertIs(pairs_full[0][0], full.W)
        self.assertIs(pairs_full[1][0], full.b)
        full_nb = lr.LoRALinear(24, 16, rank=None, bias=False, seed=1)
        self.assertEqual(len(full_nb.parameter_pairs()), 1)
        self.assertEqual(full_nb.num_trainable_parameters(), 24 * 16)

        frozen = lr.LoRALinear(24, 16, rank=None, frozen=True, seed=1)
        self.assertEqual(frozen.num_trainable_parameters(), 0)
        self.assertEqual(frozen.parameter_pairs(), [])
        self.assertEqual(frozen.num_base_parameters(), 24 * 16 + 16)

    def test_describe(self):
        layer = lr.LoRALinear(24, 16, rank=4, alpha=8.0)
        d = layer.describe()
        self.assertEqual(d["in_features"], 24)
        self.assertEqual(d["out_features"], 16)
        self.assertEqual(d["rank"], 4)
        self.assertEqual(d["alpha"], 8.0)
        self.assertEqual(d["scaling"], 2.0)
        self.assertTrue(d["bias"])
        self.assertFalse(d["frozen"])
        self.assertEqual(d["base_parameters"], 400)
        self.assertEqual(d["adapter_parameters"], 160)
        self.assertEqual(d["trainable_parameters"], 160)
        self.assertTrue(layer.is_lora())
        self.assertFalse(lr.LoRALinear(4, 4).is_lora())


class TestLoRALinearForward(unittest.TestCase):
    def _tiny(self) -> lr.LoRALinear:
        layer = lr.LoRALinear(2, 2, rank=1, alpha=2.0, bias=False, seed=0)
        layer.W = [[1.0, 2.0], [3.0, 4.0]]
        layer.A = [[0.5, -1.0]]
        layer.B = [[2.0], [1.0]]
        return layer

    def test_forward_manual_tiny(self):
        layer = self._tiny()
        # 기저: xWᵀ = [5, 11], 어댑터: (α/r)(xAᵀ)Bᵀ = 2·[-1.5]·[2, 1] = [-6, -3] → [-1, 8]
        self.assertEqual(layer.forward([[1.0, 2.0]]), [[-1.0, 8.0]])
        self.assertEqual(layer.forward_merged([[1.0, 2.0]]), [[-1.0, 8.0]])
        self.assertEqual(layer.predict([[1.0, 2.0]]), [[-1.0, 8.0]])

    def test_forward_with_bias(self):
        layer = lr.LoRALinear(2, 2, rank=1, alpha=2.0, bias=True, seed=0,
                              base_weight=[[1.0, 2.0], [3.0, 4.0]], base_bias=[0.5, -0.5])
        assert layer.A is not None and layer.B is not None
        layer.A = [[0.5, -1.0]]
        layer.B = [[2.0], [1.0]]
        self.assertEqual(layer.forward([[1.0, 2.0]]), [[-0.5, 7.5]])
        self.assertEqual(layer.forward_merged([[1.0, 2.0]]), [[-0.5, 7.5]])

    def test_forward_equals_base_at_init(self):
        seed = 5
        layer = lr.LoRALinear(6, 4, rank=2, alpha=4.0, seed=seed)
        base = lr.LoRALinear(6, 4, rank=None, frozen=True, seed=seed,
                             base_weight=layer.W, base_bias=layer.b)
        x = _randn(5, 6, 9)
        self.assertEqual(lr.max_abs_difference(layer.forward(x), base.forward(x)), 0.0)
        self.assertEqual(lr.max_abs_difference(layer.forward_merged(x), base.forward(x)), 0.0)

    def test_forward_validation(self):
        layer = lr.LoRALinear(4, 3, rank=2, seed=1)
        with self.assertRaises(lr.LoRAError):
            layer.forward([[1.0, 2.0, 3.0]])  # 특징 3 vs 4
        with self.assertRaises(lr.LoRAError):
            layer.forward([])
        with self.assertRaises(lr.LoRAError):
            layer.forward_merged([[1.0, 2.0, 3.0]])
        with self.assertRaises(lr.LoRAError):
            lr.LoRALinear(4, 3, seed=1).forward_merged([[1.0, 2.0, 3.0, 4.0]])  # LoRA 아님

    def test_alpha_zero_removes_adapter(self):
        layer = lr.LoRALinear(6, 4, rank=2, alpha=0.0, seed=3)
        _fill_adapter(layer, 7)
        base = lr.LoRALinear(6, 4, rank=None, frozen=True, seed=3,
                             base_weight=layer.W, base_bias=layer.b)
        x = _randn(4, 6, 2)
        self.assertEqual(lr.max_abs_difference(layer.forward(x), base.forward(x)), 0.0)

    def test_full_and_frozen_mode_forward(self):
        w = [[1.0, 2.0], [3.0, 4.0]]
        b = [1.0, 1.0]
        x = [[1.0, 2.0]]
        full = lr.LoRALinear(2, 2, rank=None, base_weight=w, base_bias=b)
        self.assertEqual(full.forward(x), [[6.0, 12.0]])
        self.assertEqual(full.predict(x), [[6.0, 12.0]])
        frozen = lr.LoRALinear(2, 2, rank=None, frozen=True, base_weight=w, base_bias=b)
        self.assertEqual(frozen.forward(x), [[6.0, 12.0]])
        with self.assertRaises(lr.LoRAError):
            full.forward_merged(x)
        with self.assertRaises(lr.LoRAError):
            full.delta_weight()
        with self.assertRaises(lr.LoRAError):
            full.merged_weight()

    def test_predict_matches_forward_lora(self):
        layer = lr.LoRALinear(8, 5, rank=3, alpha=6.0, seed=4)
        _fill_adapter(layer, 8)
        x = _randn(4, 8, 1)
        self.assertLess(lr.max_abs_difference(layer.predict(x), layer.forward(x)), 1e-12)


class TestLoRALinearBackward(unittest.TestCase):
    def test_backward_errors(self):
        layer = lr.LoRALinear(4, 3, rank=2, seed=1)
        with self.assertRaises(lr.LoRAError):
            layer.backward([[1.0, 1.0, 1.0]])
        x = _randn(2, 4, 1)
        layer.forward(x)
        with self.assertRaises(lr.LoRAError):
            layer.backward([[1.0, 1.0]])  # 아웃 특징 2 vs 3
        with self.assertRaises(lr.LoRAError):
            layer.backward([[1.0, 1.0, 1.0]])  # 배치 1 vs 2

    def test_numerical_gradients_lora(self):
        layer = lr.LoRALinear(4, 3, rank=2, alpha=4.0, seed=7)
        _fill_adapter(layer, 3)
        x = _randn(2, 4, 5)
        c = _randn(2, 3, 6)
        eps = 1e-6

        def loss() -> float:
            y = layer.forward(x)
            return sum(c[i][j] * y[i][j] for i in range(2) for j in range(3))

        layer.zero_grad()
        layer.forward(x)
        dx = layer.backward(c)
        analytic_a = [row[:] for row in layer.grad_A]  # type: ignore[index]
        analytic_b = [row[:] for row in layer.grad_B]  # type: ignore[index]

        def numeric(params: list[list[float]]) -> list[list[float]]:
            grads = [[0.0] * len(params[0]) for _ in range(len(params))]
            for i in range(len(params)):
                for j in range(len(params[0])):
                    old = params[i][j]
                    params[i][j] = old + eps
                    plus = loss()
                    params[i][j] = old - eps
                    minus = loss()
                    params[i][j] = old
                    grads[i][j] = (plus - minus) / (2 * eps)
            return grads

        self.assertLess(lr.max_abs_difference(numeric(layer.A), analytic_a), 1e-6)  # type: ignore[arg-type]
        self.assertLess(lr.max_abs_difference(numeric(layer.B), analytic_b), 1e-6)  # type: ignore[arg-type]
        self.assertLess(lr.max_abs_difference(numeric(x), dx), 1e-6)

    def test_base_grad_zero_in_lora_mode(self):
        layer = lr.LoRALinear(6, 4, rank=2, alpha=4.0, seed=7)
        _fill_adapter(layer, 3)
        x = _randn(3, 6, 2)
        layer.zero_grad()
        layer.forward(x)
        layer.backward(_randn(3, 4, 4))
        self.assertTrue(all(v == 0.0 for row in layer.grad_W for v in row))
        self.assertTrue(all(v == 0.0 for v in layer.grad_b))  # type: ignore[union-attr]

    def test_numerical_gradients_full(self):
        layer = lr.LoRALinear(3, 2, rank=None, seed=5)
        x = _randn(2, 3, 8)
        c = _randn(2, 2, 9)
        eps = 1e-6

        def loss() -> float:
            y = layer.forward(x)
            return sum(c[i][j] * y[i][j] for i in range(2) for j in range(2))

        layer.zero_grad()
        layer.forward(x)
        dx = layer.backward(c)

        def numeric(params: list[list[float]]) -> list[list[float]]:
            grads = [[0.0] * len(params[0]) for _ in range(len(params))]
            for i in range(len(params)):
                for j in range(len(params[0])):
                    old = params[i][j]
                    params[i][j] = old + eps
                    plus = loss()
                    params[i][j] = old - eps
                    minus = loss()
                    params[i][j] = old
                    grads[i][j] = (plus - minus) / (2 * eps)
            return grads

        self.assertLess(lr.max_abs_difference(numeric(layer.W), layer.grad_W), 1e-6)
        num_b = numeric([layer.b])[0]  # type: ignore[arg-type]
        for j in range(2):
            self.assertLess(abs(num_b[j] - layer.grad_b[j]), 1e-6)  # type: ignore[index]
        self.assertLess(lr.max_abs_difference(numeric(x), dx), 1e-6)

    def test_frozen_mode_gradients(self):
        layer = lr.LoRALinear(3, 2, rank=None, frozen=True, seed=5)
        x = _randn(2, 3, 8)
        c = _randn(2, 2, 9)
        layer.zero_grad()
        layer.forward(x)
        dx = layer.backward(c)
        self.assertTrue(all(v == 0.0 for row in layer.grad_W for v in row))
        self.assertTrue(all(v == 0.0 for v in layer.grad_b))  # type: ignore[union-attr]
        eps = 1e-6
        num = [[0.0] * 3 for _ in range(2)]
        for i in range(2):
            for j in range(3):
                old = x[i][j]
                x[i][j] = old + eps
                y1 = layer.forward(x)
                x[i][j] = old - eps
                y2 = layer.forward(x)
                x[i][j] = old
                num[i][j] = (sum(c[a][b] * (y1[a][b] - y2[a][b]) for a in range(2) for b in range(2))) / (2 * eps)
        self.assertLess(lr.max_abs_difference(num, dx), 1e-6)

    def test_gradient_accumulation_and_zero_grad(self):
        layer = lr.LoRALinear(4, 3, rank=2, seed=2)
        _fill_adapter(layer, 3)
        x = _randn(2, 4, 1)
        c = _randn(2, 3, 2)
        layer.zero_grad()
        layer.forward(x)
        layer.backward(c)
        first_a = [row[:] for row in layer.grad_A]  # type: ignore[index]
        layer.forward(x)
        layer.backward(c)
        for i in range(len(layer.grad_A)):  # type: ignore[arg-type]
            for j in range(len(layer.grad_A[0])):  # type: ignore[index]
                self.assertAlmostEqual(layer.grad_A[i][j], 2.0 * first_a[i][j], places=12)  # type: ignore[index]
        layer.zero_grad()
        self.assertTrue(all(v == 0.0 for row in layer.grad_A for v in row))  # type: ignore[union-attr]
        self.assertTrue(all(v == 0.0 for row in layer.grad_B for v in row))  # type: ignore[union-attr]

    def test_first_step_a_grad_zero_then_nonzero(self):
        layer = lr.LoRALinear(6, 4, rank=2, alpha=4.0, seed=9)
        x = _randn(3, 6, 1)
        c = _randn(3, 4, 2)
        layer.zero_grad()
        layer.forward(x)
        layer.backward(c)
        self.assertEqual(lr.frobenius_norm(layer.grad_A), 0.0)  # type: ignore[arg-type]
        self.assertGreater(lr.frobenius_norm(layer.grad_B), 0.0)  # type: ignore[arg-type]
        assert layer.B is not None and layer.grad_B is not None
        for i in range(len(layer.B)):
            for j in range(len(layer.B[0])):
                layer.B[i][j] -= 0.1 * layer.grad_B[i][j]
        layer.zero_grad()
        layer.forward(x)
        layer.backward(c)
        self.assertGreater(lr.frobenius_norm(layer.grad_A), 0.0)  # type: ignore[arg-type]


class TestLoRALinearMerge(unittest.TestCase):
    def test_delta_and_merged_weight(self):
        layer = lr.LoRALinear(4, 3, rank=2, alpha=4.0, bias=False, seed=1)
        _fill_adapter(layer, 5)
        delta = lr.scale_matrix(lr.matmul(layer.B, layer.A), layer.scaling)  # type: ignore[arg-type]
        self.assertEqual(lr.max_abs_difference(layer.delta_weight(), delta), 0.0)
        self.assertEqual(lr.max_abs_difference(layer.merged_weight(), lr.add_matrices(layer.W, delta)), 0.0)
        self.assertEqual(layer.scaling, 2.0)

    def test_forward_merged_equals_unmerged(self):
        layer = lr.LoRALinear(12, 8, rank=3, alpha=6.0, seed=4)
        _fill_adapter(layer, 8)
        x = _randn(5, 12, 3)
        self.assertLess(lr.max_abs_difference(layer.forward(x), layer.forward_merged(x)), 1e-12)
        self.assertLess(lr.max_abs_difference(layer.predict(x), layer.forward(x)), 1e-12)

    def test_merge_unmerge_roundtrip(self):
        layer = lr.LoRALinear(8, 6, rank=2, alpha=4.0, seed=4)
        _fill_adapter(layer, 8)
        x = _randn(3, 8, 1)
        before = layer.forward(x)
        w_before = lr.copy_matrix(layer.W)
        layer.merge()
        self.assertTrue(layer.is_merged)
        merged_out = layer.forward(x)
        self.assertLess(lr.max_abs_difference(merged_out, before), 1e-12)
        self.assertLess(lr.max_abs_difference(layer.predict(x), before), 1e-12)
        self.assertEqual(layer.W, w_before)
        layer.unmerge()
        self.assertFalse(layer.is_merged)
        self.assertEqual(lr.max_abs_difference(layer.forward(x), before), 0.0)

    def test_merge_errors(self):
        layer = lr.LoRALinear(4, 3, rank=1, alpha=2.0, seed=1)
        _fill_adapter(layer, 2)
        with self.assertRaises(lr.LoRAError):
            layer.unmerge()
        layer.forward(_randn(2, 4, 1))
        layer.merge()
        with self.assertRaises(lr.LoRAError):
            layer.merge()
        with self.assertRaises(lr.LoRAError):
            layer.backward(_randn(2, 3, 1))
        full = lr.LoRALinear(4, 3, rank=None, seed=1)
        with self.assertRaises(lr.LoRAError):
            full.merge()

    def test_rescaling_invariance_and_alpha_linearity(self):
        base = lr.LoRALinear(8, 6, rank=2, alpha=4.0, seed=3)
        _fill_adapter(base, 4)
        delta = base.delta_weight()
        rescaled = lr.LoRALinear(8, 6, rank=2, alpha=4.0, seed=3, base_weight=base.W, base_bias=base.b)
        rescaled.A = lr.scale_matrix(base.A, 3.0)  # type: ignore[arg-type]
        rescaled.B = lr.scale_matrix(base.B, 1.0 / 3.0)  # type: ignore[arg-type]
        self.assertLess(lr.max_abs_difference(rescaled.delta_weight(), delta), 1e-12)

        norms = []
        for alpha in (2.0, 4.0, 8.0, 16.0):
            layer = lr.LoRALinear(8, 6, rank=2, alpha=alpha, seed=3, base_weight=base.W, base_bias=base.b)
            layer.A = [row[:] for row in base.A]  # type: ignore[union-attr,index]
            layer.B = [row[:] for row in base.B]  # type: ignore[union-attr,index]
            norms.append(lr.frobenius_norm(layer.delta_weight()) / layer.scaling)
        for value in norms:
            self.assertAlmostEqual(value, norms[0], places=12)

    def test_effective_weight_modes(self):
        lora = lr.LoRALinear(4, 3, rank=1, seed=1)
        self.assertEqual(lr.max_abs_difference(lora.effective_weight(), lora.merged_weight()), 0.0)
        full = lr.LoRALinear(4, 3, rank=None, seed=1)
        eff = full.effective_weight()
        self.assertEqual(lr.max_abs_difference(eff, full.W), 0.0)
        eff[0][0] = 99.0
        self.assertNotEqual(full.W[0][0], 99.0)


class TestLowRankGenerators(unittest.TestCase):
    def test_make_low_rank_matrix(self):
        delta = lr.make_low_rank_matrix(10, 8, 2, random.Random(5), target_norm=1.5)
        self.assertEqual(len(delta), 10)
        self.assertEqual(len(delta[0]), 8)
        self.assertAlmostEqual(lr.frobenius_norm(delta), 1.5, places=12)
        sigmas = lr.singular_values(delta)
        self.assertEqual(len(sigmas), 8)
        for i in range(2):
            self.assertAlmostEqual(sigmas[i], 1.5 / math.sqrt(2), places=6)
        for i in range(2, 8):
            self.assertLess(sigmas[i], 1e-8)
        self.assertAlmostEqual(lr.best_rank_r_relative_error(sigmas, 1), math.sqrt(0.5), places=5)
        self.assertLess(lr.best_rank_r_relative_error(sigmas, 2), 1e-6)

    def test_make_low_rank_matrix_errors(self):
        rng = random.Random(1)
        with self.assertRaises(lr.LoRAError):
            lr.make_low_rank_matrix(4, 4, 5, rng)
        with self.assertRaises(lr.LoRAError):
            lr.make_low_rank_matrix(4, 4, 0, rng)
        with self.assertRaises(lr.LoRAError):
            lr.make_low_rank_matrix(4, 4, 2, rng, target_norm=0.0)
        with self.assertRaises(lr.LoRAError):
            lr.make_low_rank_matrix(0, 4, 1, rng)

    def test_random_matrix_with_norm(self):
        m = lr.random_matrix_with_norm(6, 5, random.Random(2), target_norm=2.5)
        self.assertEqual(len(m), 6)
        self.assertEqual(len(m[0]), 5)
        self.assertAlmostEqual(lr.frobenius_norm(m), 2.5, places=12)
        with self.assertRaises(lr.LoRAError):
            lr.random_matrix_with_norm(4, 4, random.Random(1), target_norm=-1.0)


if __name__ == "__main__":
    unittest.main()
