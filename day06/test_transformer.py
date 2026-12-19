"""Day 06 - 활성화 함수(ReLU·GELU·GELU_tanh·tanh)와 도우미 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day06 -q
    python3 -m unittest discover -s day06 -t . -v

검증하는 것
    1) ReLU/GELU/GELU_tanh/tanh의 값과 대칭 성질(GELU(x) - GELU(-x) = x)
    2) 모든 활성화의 미분이 수치 미분과 일치
    3) GELU 미분은 음수 구간(-0.129 근처)이 있지만 0이 되는 곳이 없음
    4) GELU_tanh가 정확한 GELU를 5e-4 안에서 근사
    5) 잘못된 이름·인자에 대한 예외, frobenius_norm/rms 도우미
"""

from __future__ import annotations

import math
import unittest

try:  # 패키지로 import 될 때
    from . import transformer as tr
except ImportError:  # 폴더 안에서 단독 실행될 때
    import transformer as tr  # type: ignore[no-redef]


def _numeric_derivative(fn, x: float, h: float = 1e-6) -> float:
    return (fn(x + h) - fn(x - h)) / (2.0 * h)


class TestReLU(unittest.TestCase):
    def test_values_and_grad(self):
        self.assertEqual(tr.relu(2.0), 2.0)
        self.assertEqual(tr.relu(0.0), 0.0)
        self.assertEqual(tr.relu(-3.5), 0.0)
        self.assertEqual(tr.relu_grad(2.0), 1.0)
        self.assertEqual(tr.relu_grad(0.0), 0.0)  # x=0은 관례적으로 0
        self.assertEqual(tr.relu_grad(-1.0), 0.0)

    def test_half_of_symmetric_input_is_zero(self):
        # 표준정규분포처럼 0에 대해 대칭이면 정확히 절반이 0이 된다
        xs = [-0.001 - 0.01 * i for i in range(500)] + [0.001 + 0.01 * i for i in range(500)]
        zero_fraction = sum(1 for x in xs if tr.relu(x) == 0.0) / len(xs)
        self.assertAlmostEqual(zero_fraction, 0.5)


class TestGELU(unittest.TestCase):
    def test_values(self):
        self.assertEqual(tr.gelu(0.0), 0.0)
        self.assertAlmostEqual(tr.gelu(1.0), 0.8413447460685429, places=12)
        self.assertAlmostEqual(tr.gelu(-1.0), -0.15865525393145707, places=12)
        self.assertAlmostEqual(tr.gelu(2.0), 2.0 * 0.9772498680518208, places=12)

    def test_symmetry_identity(self):
        # GELU(x) - GELU(-x) = x  (Phi(x) + Phi(-x) = 1)
        for x in (-3.0, -1.0, -0.25, 0.3, 1.5, 4.0):
            self.assertAlmostEqual(tr.gelu(x) - tr.gelu(-x), x, places=12)

    def test_limit_behaviour(self):
        # 큰 양수에서는 x에 가깝고, 큰 음수에서는 0에 가깝다
        self.assertAlmostEqual(tr.gelu(8.0), 8.0, places=10)
        self.assertLess(abs(tr.gelu(-8.0)), 1e-10)

    def test_derivative_matches_numeric(self):
        for x in (-2.5, -0.75, -0.2, 0.0, 0.4, 1.0, 2.5):
            self.assertAlmostEqual(tr.gelu_grad(x), _numeric_derivative(tr.gelu, x), places=6)

    def test_derivative_properties(self):
        self.assertAlmostEqual(tr.gelu_grad(0.0), 0.5, places=12)
        # GELU 미분은 x ≈ -0.75에서 음수가 되고 최솟값은 약 -0.129
        values = [tr.gelu_grad(-3.0 + 0.001 * i) for i in range(6001)]
        self.assertLess(min(values), -0.12)
        self.assertGreater(min(values), -0.14)
        # 하지만 정확히 0이 되는 곳은 없다 (ReLU와 다른 점)
        self.assertTrue(all(value != 0.0 for value in values))
        # 최댓값은 1을 넘고 1.2 아래 (x ≈ +0.75)
        self.assertGreater(max(values), 1.1)
        self.assertLess(max(values), 1.2)

    def test_tanh_approx_close(self):
        max_diff = 0.0
        for i in range(-6000, 6001):
            x = i * 0.001
            max_diff = max(max_diff, abs(tr.gelu(x) - tr.gelu_tanh(x)))
        self.assertLess(max_diff, 5e-4)
        self.assertGreater(max_diff, 4e-4)

    def test_tanh_approx_derivative_matches_numeric(self):
        for x in (-2.0, -0.75, 0.0, 0.7, 1.8):
            self.assertAlmostEqual(
                tr.gelu_tanh_grad(x), _numeric_derivative(tr.gelu_tanh, x), places=6
            )


class TestTanhAndRegistry(unittest.TestCase):
    def test_tanh_derivative(self):
        for x in (-2.0, -0.3, 0.0, 0.8, 2.0):
            self.assertAlmostEqual(tr.tanh_grad(x), _numeric_derivative(tr.tanh_act, x), places=6)
        self.assertAlmostEqual(tr.tanh_grad(0.0), 1.0, places=12)

    def test_activate_and_grad_by_name(self):
        self.assertAlmostEqual(tr.activate("gelu", 1.0), tr.gelu(1.0), places=12)
        self.assertAlmostEqual(tr.activation_grad("relu", 1.0), tr.relu_grad(1.0), places=12)
        self.assertEqual(set(tr.ACTIVATIONS), {"relu", "gelu", "gelu_tanh", "tanh"})
        for name in tr.ACTIVATIONS:
            self.assertTrue(math.isfinite(tr.activate(name, 0.3)))
            self.assertTrue(math.isfinite(tr.activation_grad(name, 0.3)))

    def test_unknown_activation_raises(self):
        with self.assertRaises(tr.TransformerError):
            tr.activate("swish", 1.0)
        with self.assertRaises(tr.TransformerError):
            tr.activation_grad("swish", 1.0)


class TestHelpers(unittest.TestCase):
    def test_frobenius_norm_and_rms(self):
        matrix = [[3.0, 0.0], [0.0, 4.0]]
        self.assertAlmostEqual(tr.frobenius_norm(matrix), 5.0, places=12)
        self.assertAlmostEqual(tr.rms([[1.0, -1.0], [1.0, -1.0]]), 1.0, places=12)
        with self.assertRaises(ValueError):
            tr.rms([])

    def test_recursive_param_helpers(self):
        matrix = [[1.0, 2.0], [3.0, 4.5]]
        zeros = tr._zeros_like(matrix)
        self.assertEqual(zeros, [[0.0, 0.0], [0.0, 0.0]])
        self.assertEqual(tr._count_values(matrix), 4)
        self.assertAlmostEqual(tr._sum_squares(matrix), 1 + 4 + 9 + 20.25, places=12)
        tr._zero_values(zeros)
        self.assertEqual(zeros, [[0.0, 0.0], [0.0, 0.0]])

        vector = [1.0, -2.0, 3.0]
        self.assertEqual(tr._zeros_like(vector), [0.0, 0.0, 0.0])
        self.assertEqual(tr._count_values(vector), 3)
        self.assertAlmostEqual(tr._sum_squares(vector), 14.0, places=12)

    def test_positive_int_and_norm_checks(self):
        self.assertEqual(tr._check_positive_int(3, "depth"), 3)
        for bad in (0, -1, True, 2.5, "3"):
            with self.assertRaises(tr.TransformerError):
                tr._check_positive_int(bad, "depth")
        self.assertEqual(tr._check_norm("pre"), "pre")
        with self.assertRaises(tr.TransformerError):
            tr._check_norm("postln")
        self.assertIs(tr._check_bool(False, "residual"), False)
        with self.assertRaises(tr.TransformerError):
            tr._check_bool(1, "residual")


if __name__ == "__main__":
    unittest.main()
