"""Day 04 - BatchNorm1d / LayerNorm 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day04 -q
    python3 -m unittest discover -s day04 -t . -v

검증하는 것
    1) BatchNorm 학습 모드 = 배치 통계(특징별 평균 0, 분산 1), 추론 모드 = running 통계
    2) running 통계가 지수이동평균으로 쌓이고, 배치가 1이면 정규화가 정보를 지우는지
    3) LayerNorm = 샘플 단위 정규화(배치 독립, 학습/추론 동일, 이동·스케일 불변)
    4) 역전파가 수치 미분과 일치하는지(합이 0인 성질 포함)
    5) 입력 검증과 상태(state) 기록이 약속대로인지
"""

from __future__ import annotations

import math
import unittest

try:  # 패키지로 import 될 때
    from . import normalization as nz
except ImportError:  # 폴더 안에서 단독 실행될 때
    import normalization as nz  # type: ignore[no-redef]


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
    def test_check_matrix_copies_and_converts(self):
        matrix = nz.check_matrix([[1, 2], [3, 4]])
        self.assertEqual(matrix, [[1.0, 2.0], [3.0, 4.0]])
        self.assertIsInstance(matrix[0][0], float)

    def test_check_matrix_rejects_bad_shapes(self):
        for bad in ([], [[]], [[1.0, 2.0], [3.0]], [["a"]]):
            with self.assertRaises(nz.NormError):
                nz.check_matrix(bad)

    def test_check_matrix_enforces_feature_count(self):
        with self.assertRaises(nz.NormError):
            nz.check_matrix([[1.0, 2.0, 3.0]], "X", num_features=2)
        self.assertEqual(len(nz.check_matrix([[1.0, 2.0]], num_features=2)), 1)

    def test_check_matrix_rejects_non_finite(self):
        with self.assertRaises(nz.NormError):
            nz.check_matrix([[1.0, float("inf")]])

    def test_mean_and_variance(self):
        self.assertAlmostEqual(nz.mean([1.0, 2.0, 3.0]), 2.0)
        self.assertAlmostEqual(nz.variance([1.0, 2.0, 3.0]), 2.0 / 3.0)
        self.assertAlmostEqual(nz.variance([1.0, 2.0, 3.0], ddof=1), 1.0)

    def test_variance_rejects_bad_ddof(self):
        with self.assertRaises(nz.NormError):
            nz.variance([], ddof=0)
        with self.assertRaises(nz.NormError):
            nz.variance([1.0], ddof=1)
        with self.assertRaises(nz.NormError):
            nz.variance([1.0, 2.0], ddof=1.5)

    def test_column_stats_by_hand(self):
        means, variances = nz.column_stats([[1.0, 0.0], [3.0, 2.0], [5.0, 4.0]])
        self.assertEqual(means, [3.0, 2.0])
        self.assertAlmostEqual(variances[0], ((2.0**2 + 0.0 + 2.0**2) / 3))
        self.assertAlmostEqual(variances[1], ((2.0**2 + 0.0 + 2.0**2) / 3))


class TestBatchNormTrainMode(unittest.TestCase):
    def test_output_has_zero_mean_unit_variance_per_feature(self):
        X = [[1.0, 10.0], [3.0, 12.0], [5.0, 14.0], [7.0, 16.0]]
        norm = nz.BatchNorm1d(2, eps=0.0, affine=False)
        out = norm.forward(X, training=True)
        means, variances = nz.column_stats(out)
        for value in means:
            self.assertAlmostEqual(value, 0.0, places=12)
        for value in variances:
            self.assertAlmostEqual(value, 1.0, places=12)

    def test_affine_applies_gamma_and_beta(self):
        X = [[1.0, 2.0], [3.0, 4.0]]
        norm = nz.BatchNorm1d(2, eps=0.0)
        norm.gamma = [2.0, 3.0]
        norm.beta = [1.0, -1.0]
        out = norm.forward(X, training=True)
        plain = nz.BatchNorm1d(2, eps=0.0, affine=False)
        expected = plain.forward(X, training=True)
        for r in range(2):
            for c in range(2):
                self.assertAlmostEqual(out[r][c], expected[r][c] * norm.gamma[c] + norm.beta[c], places=12)

    def test_eps_keeps_output_finite_for_constant_feature(self):
        X = [[5.0, 1.0], [5.0, 3.0], [5.0, 5.0]]
        out = nz.BatchNorm1d(2, eps=1e-3).forward(X, training=True)
        for row in out:
            self.assertTrue(math.isfinite(row[0]))
            self.assertAlmostEqual(row[0], 0.0, places=12)

    def test_running_stats_are_ema_of_batch_stats(self):
        X = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        norm = nz.BatchNorm1d(2, momentum=1.0)
        norm.forward(X, training=True)
        means, variances = nz.column_stats(X)
        for i in range(2):
            self.assertAlmostEqual(norm.running_mean[i], means[i], places=12)
            # running_var에는 비편향(n-1) 분산이 들어간다
            self.assertAlmostEqual(norm.running_var[i], variances[i] * 3 / 2, places=12)
        self.assertEqual(norm.num_batches_tracked, 1)

    def test_momentum_half_moves_running_mean_halfway(self):
        norm = nz.BatchNorm1d(1, momentum=0.5)
        norm.running_mean = [4.0]
        norm.forward([[10.0], [12.0]], training=True)  # 배치 평균 11
        self.assertAlmostEqual(norm.running_mean[0], 0.5 * 4.0 + 0.5 * 11.0, places=12)

    def test_batch_size_one_erases_information(self):
        norm = nz.BatchNorm1d(2, eps=1e-5)  # gamma=1, beta=0
        out = norm.forward([[3.0, -7.0]], training=True)
        self.assertEqual(out, [[0.0, 0.0]])

    def test_batch_size_one_keeps_running_var(self):
        norm = nz.BatchNorm1d(1, momentum=0.5)
        norm.forward([[3.0]], training=True)
        self.assertEqual(norm.running_var[0], 1.0)  # 비편향 분산을 정의할 수 없어 그대로
        self.assertAlmostEqual(norm.running_mean[0], 1.5)


class TestBatchNormEvalMode(unittest.TestCase):
    def test_eval_uses_running_stats_and_differs_from_train(self):
        X = [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [10.0, 10.0]]
        norm = nz.BatchNorm1d(2)
        train_out = norm.forward(X, training=True)
        norm.running_mean = [0.0, 0.0]
        norm.running_var = [1.0, 1.0]
        eval_out = norm.forward(X, training=False)
        self.assertNotEqual(train_out, eval_out)
        for r, row in enumerate(X):
            for c, value in enumerate(row):
                self.assertAlmostEqual(eval_out[r][c], value / math.sqrt(1.0 + norm.eps), places=10)

    def test_eval_mode_is_independent_of_batch_composition(self):
        norm = nz.BatchNorm1d(2)
        norm.running_mean = [1.0, -1.0]
        norm.running_var = [4.0, 9.0]
        alone = norm.forward([[2.0, 5.0]], training=False)
        together = norm.forward([[7.0, 7.0], [2.0, 5.0]], training=False)
        for c in range(2):
            self.assertAlmostEqual(alone[0][c], together[1][c], places=12)

    def test_train_mode_depends_on_batch_composition(self):
        norm = nz.BatchNorm1d(2, eps=1e-6)
        first = norm.forward([[2.0, 5.0], [4.0, 5.0]], training=True)
        norm2 = nz.BatchNorm1d(2, eps=1e-6)
        second = norm2.forward([[2.0, 5.0], [4.0, 5.0], [9.0, 5.0]], training=True)
        self.assertNotAlmostEqual(first[0][0], second[0][0], places=6)


class TestBatchNormBackward(unittest.TestCase):
    def test_gradients_match_numerical_train_mode(self):
        X = [[1.0, 2.0, -1.0], [3.0, 0.5, 2.0], [-2.0, 1.5, 4.0]]
        weights = [[0.5, -1.0, 2.0], [-0.5, 1.5, 0.25], [1.0, -0.75, -1.5]]
        norm = nz.BatchNorm1d(3, momentum=0.0)
        norm.gamma = [1.2, 0.8, -0.5]
        norm.beta = [0.1, -0.2, 0.3]

        def objective():
            out = norm.forward(X, training=True)
            return sum(
                w * value for row, wrow in zip(out, weights) for value, w in zip(row, wrow)
            )

        # 해석적 기울기를 먼저 받고, 그 다음 같은 목적함수를 수치 미분한다.
        norm.forward(X, training=True)
        analytic_dx = norm.backward(weights)
        analytic_gamma = list(norm.grad_gamma)
        analytic_beta = list(norm.grad_beta)

        numeric_dx = _numerical_gradient(objective, X)
        numeric_gamma = _numerical_gradient(objective, [norm.gamma])
        numeric_beta = _numerical_gradient(objective, [norm.beta])
        for r in range(3):
            for c in range(3):
                self.assertAlmostEqual(analytic_dx[r][c], numeric_dx[r][c], delta=1e-5)
        for c in range(3):
            self.assertAlmostEqual(analytic_gamma[c], numeric_gamma[0][c], delta=1e-5)
            self.assertAlmostEqual(analytic_beta[c], numeric_beta[0][c], delta=1e-5)

    def test_eval_mode_gradient_is_pure_rescale(self):
        X = [[1.0, 2.0], [3.0, 4.0]]
        norm = nz.BatchNorm1d(2)
        norm.gamma = [2.0, 0.5]
        norm.running_mean = [0.0, 0.0]
        norm.running_var = [4.0, 1.0]
        norm.forward(X, training=False)
        dY = [[1.0, 1.0], [0.5, -1.0]]
        dX = norm.backward(dY)
        for r in range(2):
            for c in range(2):
                expected = dY[r][c] * norm.gamma[c] / math.sqrt([4.0, 1.0][c] + norm.eps)
                self.assertAlmostEqual(dX[r][c], expected, places=10)

    def test_backward_requires_forward_and_matching_batch(self):
        norm = nz.BatchNorm1d(2)
        with self.assertRaises(nz.NormError):
            norm.backward([[1.0, 1.0]])
        norm.forward([[1.0, 2.0]], training=True)
        with self.assertRaises(nz.NormError):
            norm.backward([[1.0, 2.0], [1.0, 2.0]])


class TestBatchNormValidation(unittest.TestCase):
    def test_bad_arguments(self):
        for kwargs in (
            {"num_features": 0},
            {"num_features": 2.0},
            {"momentum": -0.1},
            {"momentum": 1.5},
            {"eps": -1e-5},
            {"affine": "yes"},
        ):
            base = {"num_features": 2}
            base.update(kwargs)
            with self.assertRaises(nz.NormError):
                nz.BatchNorm1d(**base)

    def test_training_flag_must_be_bool(self):
        norm = nz.BatchNorm1d(2)
        with self.assertRaises(nz.NormError):
            norm.forward([[1.0, 2.0]], training="yes")

    def test_state_reports_running_stats(self):
        norm = nz.BatchNorm1d(2)
        norm.forward([[1.0, 2.0], [3.0, 4.0]], training=True)
        state = norm.state()
        self.assertEqual(state["num_batches_tracked"], 1)
        self.assertEqual(len(state["running_mean"]), 2)
        self.assertIn("momentum", norm.config)


class TestLayerNorm(unittest.TestCase):
    def test_output_has_zero_mean_unit_variance_per_sample(self):
        X = [[1.0, 10.0, 4.0], [5.0, -1.0, 2.5]]
        norm = nz.LayerNorm(3, eps=0.0, affine=False)
        out = norm.forward(X, training=True)
        for row in out:
            self.assertAlmostEqual(sum(row) / 3, 0.0, places=12)
            self.assertAlmostEqual(sum(v * v for v in row) / 3, 1.0, places=12)

    def test_constant_row_becomes_zero(self):
        out = nz.LayerNorm(2, eps=1e-5).forward([[3.0, 3.0]], training=True)
        self.assertEqual(out, [[0.0, 0.0]])

    def test_train_and_eval_outputs_are_identical(self):
        X = [[1.0, 2.0, 3.0], [-1.0, 0.0, 8.0]]
        norm = nz.LayerNorm(3)
        self.assertEqual(norm.forward(X, training=True), norm.forward(X, training=False))

    def test_same_sample_gives_same_output_in_any_batch(self):
        norm = nz.LayerNorm(3)
        alone = norm.forward([[1.0, 2.0, 3.0]])
        together = norm.forward([[-4.0, 9.0, 0.0], [1.0, 2.0, 3.0]])
        self.assertEqual(alone[0], together[1])

    def test_shift_and_scale_invariance(self):
        norm = nz.LayerNorm(3, eps=1e-8, affine=False)
        X = [[1.0, -2.0, 0.5]]
        base = norm.forward(X, training=True)[0]
        for a, b in ((2.0, 5.0), (0.1, -3.0)):
            moved = norm.forward([[a * value + b for value in X[0]]], training=True)[0]
            for got, expected in zip(moved, base):
                self.assertAlmostEqual(got, expected, places=6)

    def test_affine_scales_each_feature(self):
        norm = nz.LayerNorm(2, eps=0.0)
        norm.gamma = [3.0, -1.0]
        norm.beta = [1.0, 2.0]
        plain = nz.LayerNorm(2, eps=0.0, affine=False)
        X = [[1.0, 3.0], [0.0, 2.0]]
        out = norm.forward(X, training=True)
        expected = plain.forward(X, training=True)
        for r in range(2):
            for c in range(2):
                self.assertAlmostEqual(out[r][c], expected[r][c] * norm.gamma[c] + norm.beta[c], places=12)

    def test_state_is_empty(self):
        self.assertEqual(nz.LayerNorm(4).state(), {})

    def test_bad_arguments(self):
        for kwargs in ({"num_features": 0}, {"num_features": True}, {"eps": -1.0}, {"affine": 1}):
            base = {"num_features": 3}
            base.update(kwargs)
            with self.assertRaises(nz.NormError):
                nz.LayerNorm(**base)


class TestLayerNormBackward(unittest.TestCase):
    def test_input_gradient_matches_numerical(self):
        X = [[1.0, 2.0, -1.0], [0.5, -2.0, 4.0]]
        weights = [[1.0, -0.5, 0.25], [-1.0, 2.0, 0.75]]
        norm = nz.LayerNorm(3, eps=1e-6)
        norm.gamma = [0.7, 1.3, -2.0]

        def objective():
            out = norm.forward(X, training=True)
            return sum(
                w * value for row, wrow in zip(out, weights) for value, w in zip(row, wrow)
            )

        norm.forward(X, training=True)
        analytic = norm.backward(weights)
        numeric = _numerical_gradient(objective, X)
        for r in range(2):
            for c in range(3):
                self.assertAlmostEqual(analytic[r][c], numeric[r][c], delta=1e-5)

    def test_parameter_gradients_match_numerical(self):
        X = [[1.0, 2.0, -1.0], [0.5, -2.0, 4.0]]
        weights = [[1.0, -0.5, 0.25], [-1.0, 2.0, 0.75]]
        norm = nz.LayerNorm(3, eps=1e-6)
        norm.gamma = [0.7, 1.3, -2.0]
        norm.beta = [0.2, -0.4, 0.1]

        def objective():
            out = norm.forward(X, training=True)
            return sum(
                w * value for row, wrow in zip(out, weights) for value, w in zip(row, wrow)
            )

        norm.forward(X, training=True)
        norm.backward(weights)
        analytic_gamma = list(norm.grad_gamma)
        analytic_beta = list(norm.grad_beta)
        numeric_gamma = _numerical_gradient(objective, [norm.gamma])
        numeric_beta = _numerical_gradient(objective, [norm.beta])
        for c in range(3):
            self.assertAlmostEqual(analytic_gamma[c], numeric_gamma[0][c], delta=1e-5)
            self.assertAlmostEqual(analytic_beta[c], numeric_beta[0][c], delta=1e-5)

    def test_input_gradient_sums_to_zero_per_sample(self):
        """정규화는 각 샘플의 평균·분산을 고정하므로 입력 기울기의 합이 0이다."""
        norm = nz.LayerNorm(4, eps=1e-6)
        X = [[1.0, 2.0, 3.0, 4.0]]
        norm.forward(X, training=True)
        dX = norm.backward([[-1.0, 0.5, 2.0, -1.5]])
        self.assertAlmostEqual(sum(dX[0]), 0.0, places=10)

    def test_backward_requires_forward(self):
        with self.assertRaises(nz.NormError):
            nz.LayerNorm(2).backward([[1.0, 1.0]])

    def test_no_affine_means_no_parameters(self):
        self.assertEqual(nz.LayerNorm(3, affine=False).parameter_pairs(), [])
        self.assertEqual(nz.BatchNorm1d(3, affine=False).parameter_pairs(), [])
        self.assertEqual(len(nz.LayerNorm(3).parameter_pairs()), 2)


if __name__ == "__main__":
    unittest.main()
