"""Day 04 - 드롭아웃(Inverted / Classic) 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day04 -q
    python3 -m unittest discover -s day04 -t . -v

검증하는 것
    1) Inverted dropout: 학습 때 1/(1-p) 스케일, 추론 때 항등, 기댓값 보존
    2) Classic dropout: 학습 때 스케일 없음, 추론 때 (1-p) 스케일
    3) 마스크는 0/1이고 0의 비율이 p 근처, seed로 재현되는지
    4) 역전파가 학습 때 쓴 마스크를 그대로 되돌리는지
    5) 인자 검증과 상태(마스크) 초기화
"""

from __future__ import annotations

import math
import unittest

try:  # 패키지로 import 될 때
    from . import dropout as dr
except ImportError:  # 폴더 안에서 단독 실행될 때
    import dropout as dr  # type: ignore[no-redef]


def _means_and_vars(matrix):
    width = len(matrix[0])
    means = [sum(row[i] for row in matrix) / len(matrix) for i in range(width)]
    variances = [
        sum((row[i] - means[i]) ** 2 for row in matrix) / len(matrix) for i in range(width)
    ]
    return means, variances


class TestModes(unittest.TestCase):
    def test_zero_p_is_identity(self):
        layer = dr.Dropout(0.0)
        X = [[1.0, -2.0], [3.0, 4.0]]
        self.assertEqual(layer.forward(X, training=True), X)
        self.assertEqual(layer.forward(X, training=False), X)
        self.assertIsNone(layer.mask)

    def test_eval_mode_inverted_is_identity(self):
        layer = dr.Dropout(0.5, seed=1)
        X = [[1.0, -2.0], [3.0, 4.0]]
        self.assertEqual(layer.forward(X, training=False), X)
        self.assertEqual(layer.eval_scale, 1.0)

    def test_eval_mode_classic_scales_by_keep_prob(self):
        layer = dr.Dropout(0.25, inverted=False)
        out = layer.forward([[1.0, -2.0]], training=False)
        self.assertEqual(out, [[0.75, -1.5]])
        self.assertAlmostEqual(layer.eval_scale, 0.75)

    def test_train_scale(self):
        self.assertAlmostEqual(dr.Dropout(0.5).train_scale, 2.0)
        self.assertAlmostEqual(dr.Dropout(0.8).train_scale, 5.0)
        self.assertAlmostEqual(dr.Dropout(0.5, inverted=False).train_scale, 1.0)


class TestMask(unittest.TestCase):
    def test_mask_entries_are_zero_or_one_and_output_scaled(self):
        layer = dr.Dropout(0.5, seed=3)
        X = [[2.0, 4.0, -1.0]]
        out = layer.forward(X, training=True)
        mask = layer.mask
        self.assertIsNotNone(mask)
        for m in mask[0]:
            self.assertIn(m, (0.0, 1.0))
        for value, m, produced in zip(X[0], mask[0], out[0]):
            self.assertAlmostEqual(produced, value * m * 2.0, places=12)

    def test_drop_fraction_is_near_p(self):
        layer = dr.Dropout(0.3, seed=11)
        X = [[1.0] for _ in range(20000)]
        layer.forward(X, training=True)
        dropped = sum(1 for row in layer.mask if row[0] == 0.0) / len(layer.mask)
        self.assertAlmostEqual(dropped, 0.3, delta=0.02)

    def test_same_seed_reproduces_masks(self):
        X = [[1.0, 2.0, 3.0] for _ in range(20)]
        a = dr.Dropout(0.5, seed=5).forward(X, training=True)
        b = dr.Dropout(0.5, seed=5).forward(X, training=True)
        self.assertEqual(a, b)

    def test_different_seeds_differ(self):
        X = [[1.0, 2.0, 3.0] for _ in range(20)]
        a = dr.Dropout(0.5, seed=5).forward(X, training=True)
        b = dr.Dropout(0.5, seed=6).forward(X, training=True)
        self.assertNotEqual(a, b)

    def test_reset_reproduces_the_same_sequence(self):
        layer = dr.Dropout(0.5, seed=9)
        X = [[1.0, 2.0] for _ in range(10)]
        first = layer.forward(X, training=True)
        layer.reset()
        second = layer.forward(X, training=True)
        self.assertEqual(first, second)

    def test_eval_mode_clears_mask(self):
        layer = dr.Dropout(0.5, seed=1)
        layer.forward([[1.0]], training=True)
        layer.forward([[1.0]], training=False)
        self.assertIsNone(layer.mask)


class TestExpectation(unittest.TestCase):
    def test_inverted_preserves_expectation(self):
        x = 2.0
        trials = 20000
        layer = dr.Dropout(0.5, seed=17)
        out = layer.forward([[x]] * trials, training=True)
        average = sum(row[0] for row in out) / trials
        self.assertAlmostEqual(average, x, delta=0.08)

    def test_inverted_variance_formula(self):
        x = 2.0
        p = 0.5
        trials = 20000
        layer = dr.Dropout(p, seed=19)
        out = layer.forward([[x]] * trials, training=True)
        _, variances = _means_and_vars(out)
        self.assertAlmostEqual(variances[0], x * x * p / (1 - p), delta=0.25)

    def test_classic_expectation_is_keep_prob_times_input(self):
        x = 2.0
        p = 0.4
        trials = 20000
        layer = dr.Dropout(p, seed=23, inverted=False)
        out = layer.forward([[x]] * trials, training=True)
        average = sum(row[0] for row in out) / trials
        self.assertAlmostEqual(average, x * (1 - p), delta=0.08)

    def test_classic_variance_formula(self):
        x = 2.0
        p = 0.4
        trials = 20000
        layer = dr.Dropout(p, seed=29, inverted=False)
        out = layer.forward([[x]] * trials, training=True)
        _, variances = _means_and_vars(out)
        self.assertAlmostEqual(variances[0], x * x * p * (1 - p), delta=0.1)


class TestBackward(unittest.TestCase):
    def test_backward_uses_the_forward_mask(self):
        layer = dr.Dropout(0.5, seed=13)
        X = [[1.0, 1.0, 1.0]]
        layer.forward(X, training=True)
        dY = [[1.0, 1.0, 1.0]]
        dX = layer.backward(dY)
        for i, m in enumerate(layer.mask[0]):
            self.assertAlmostEqual(dX[0][i], m * 2.0, places=12)

    def test_backward_without_mask_passes_gradient(self):
        layer = dr.Dropout(0.5, seed=13)
        layer.forward([[1.0, 2.0]], training=False)
        self.assertEqual(layer.backward([[3.0, 4.0]]), [[3.0, 4.0]])

    def test_backward_drops_exactly_what_forward_dropped(self):
        layer = dr.Dropout(0.5, seed=31)
        layer.forward([[1.0, 2.0, 3.0, 4.0] for _ in range(5)], training=True)
        dX = layer.backward([[1.0, 1.0, 1.0, 1.0] for _ in range(5)])
        for mask_row, grad_row in zip(layer.mask, dX):
            for m, g in zip(mask_row, grad_row):
                self.assertEqual(g, 0.0 if m == 0.0 else 2.0)


class TestValidation(unittest.TestCase):
    def test_p_out_of_range(self):
        for p in (-0.1, 1.0, 1.5, float("nan")):
            with self.assertRaises(dr.DropoutError):
                dr.Dropout(p)

    def test_bad_seed_and_flags(self):
        with self.assertRaises(dr.DropoutError):
            dr.Dropout(0.5, seed=1.5)
        with self.assertRaises(dr.DropoutError):
            dr.Dropout(0.5, inverted="yes")

    def test_bad_input(self):
        layer = dr.Dropout(0.5)
        for bad in ([], [[]], [[1.0, 2.0], [3.0]], [["a"]]):
            with self.assertRaises(dr.DropoutError):
                layer.forward(bad)
        with self.assertRaises(dr.DropoutError):
            layer.forward([[1.0]], training=1)

    def test_no_parameters_and_config(self):
        layer = dr.Dropout(0.3, seed=2, inverted=False)
        self.assertEqual(layer.parameter_pairs(), [])
        self.assertEqual(layer.config, {"p": 0.3, "inverted": False, "seed": 2})
        self.assertAlmostEqual(layer.keep_prob, 0.7)


if __name__ == "__main__":
    unittest.main()
