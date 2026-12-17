"""Day 04 - Linear/Tanh/MLP와 학습 루프 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day04 -q
    python3 -m unittest discover -s day04 -t . -v

검증하는 것
    1) Linear·Tanh의 순전파/역전파를 손으로 계산한 값과 비교
    2) 정규화 없음·BatchNorm·LayerNorm 세 구성 모두에서 MLP 전체 기울기가 수치 미분과 일치
    3) 학습·추론 모드 차이(BatchNorm은 다름, LayerNorm·NoNorm은 같음)
    4) 학습 루프의 재현성·기록·입력 검증
"""

from __future__ import annotations

import math
import random
import unittest

try:  # 패키지로 import 될 때
    from . import mlp as M
except ImportError:  # 폴더 안에서 단독 실행될 때
    import mlp as M  # type: ignore[no-redef]


def _training_loss(model, X, y):
    pred = model.forward(X, training=True)
    return sum((row[0] - t) ** 2 for row, t in zip(pred, y)) / len(y)


def _numerical_gradients(model, X, y, h=1e-6):
    """모든 파라미터에 대한 중심차분. (학습 모드 손실 기준)"""
    out = []
    for values, _ in model.parameter_pairs():
        grads = [0.0] * len(values)
        for i in range(len(values)):
            original = values[i]
            values[i] = original + h
            plus = _training_loss(model, X, y)
            values[i] = original - h
            minus = _training_loss(model, X, y)
            values[i] = original
            grads[i] = (plus - minus) / (2 * h)
        out.append(grads)
    return out


def _analytic_gradients(model, X, y):
    pred = model.forward(X, training=True)
    batch = len(y)
    d_pred = [[2.0 * (row[0] - t) / batch] for row, t in zip(pred, y)]
    model.backward(d_pred)
    return [list(grads) for _, grads in model.parameter_pairs()]


def _small_dataset():
    rng = random.Random(4)
    X = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(5)]
    y = [0.5 * row[0] - 1.2 * row[1] + 0.3 * row[3] for row in X]
    return X, y


class TestLinear(unittest.TestCase):
    def test_forward_by_hand(self):
        layer = M.Linear(2, 2, random.Random(0))
        layer.weight = [1.0, 2.0, 3.0, 4.0]  # 출력 j=0: (1, 2), j=1: (3, 4)
        layer.bias = [0.5, -0.5]
        out = layer.forward([[1.0, 1.0], [2.0, 0.0]])
        self.assertEqual(out, [[3.5, 6.5], [2.5, 5.5]])

    def test_backward_by_hand(self):
        layer = M.Linear(2, 2, random.Random(0))
        layer.weight = [1.0, 2.0, 3.0, 4.0]
        layer.bias = [0.0, 0.0]
        layer.forward([[1.0, 2.0]])
        dX = layer.backward([[1.0, 0.5]])
        self.assertEqual(layer.grad_bias, [1.0, 0.5])
        self.assertEqual(layer.grad_weight, [1.0, 2.0, 0.5, 1.0])
        self.assertEqual(dX, [[1.0 + 1.5, 2.0 + 2.0]])

    def test_rejects_shape_mismatch(self):
        layer = M.Linear(2, 1, random.Random(0))
        with self.assertRaises(M.NormError):
            layer.forward([[1.0, 2.0, 3.0]])

    def test_backward_before_forward_raises(self):
        layer = M.Linear(2, 1, random.Random(0))
        with self.assertRaises(M.MLPError):
            layer.backward([[1.0]])


class TestTanh(unittest.TestCase):
    def test_forward_and_backward(self):
        layer = M.Tanh()
        out = layer.forward([[0.0, 1.0]])
        self.assertAlmostEqual(out[0][0], 0.0)
        self.assertAlmostEqual(out[0][1], math.tanh(1.0))
        dX = layer.backward([[1.0, 1.0]])
        self.assertAlmostEqual(dX[0][0], 1.0)
        self.assertAlmostEqual(dX[0][1], 1.0 - math.tanh(1.0) ** 2)

    def test_backward_before_forward_raises(self):
        with self.assertRaises(M.MLPError):
            M.Tanh().backward([[1.0]])


class TestMLPGradients(unittest.TestCase):
    def test_gradients_match_numerical_for_every_norm(self):
        X, y = _small_dataset()
        for norm in M.NORM_KINDS:
            with self.subTest(norm=norm):
                model = M.MLP(4, hidden=3, norm=norm, seed=2)
                analytic = _analytic_gradients(model, X, y)
                numeric = _numerical_gradients(model, X, y)
                self.assertEqual(len(analytic), len(numeric))
                for group_a, group_n in zip(analytic, numeric):
                    self.assertEqual(len(group_a), len(group_n))
                    for a, n in zip(group_a, group_n):
                        self.assertAlmostEqual(a, n, delta=2e-5)

    def test_parameter_count(self):
        # 4->3: 12+3, 3->1: 3+1 = 19
        self.assertEqual(M.MLP(4, hidden=3, norm="none").num_parameters(), 19)
        # 정규화 층의 gamma/beta 3+3 = 6 추가
        self.assertEqual(M.MLP(4, hidden=3, norm="layer").num_parameters(), 25)
        self.assertEqual(M.MLP(4, hidden=3, norm="batch").num_parameters(), 25)

    def test_zero_grad_and_gradient_norm(self):
        X, y = _small_dataset()
        model = M.MLP(4, hidden=3, seed=1)
        _analytic_gradients(model, X, y)
        self.assertGreater(model.gradient_norm(), 0.0)
        model.zero_grad()
        self.assertEqual(model.gradient_norm(), 0.0)

    def test_bad_norm_name(self):
        with self.assertRaises(M.MLPError):
            M.MLP(4, norm="instance")


class TestModes(unittest.TestCase):
    def _trained(self, norm, steps=60):
        X, y = _small_dataset()
        model = M.MLP(4, hidden=3, norm=norm, seed=3)
        M.train_regression(model, X, y, steps=steps, learning_rate=0.05, batch_size=2, seed=1, eval_every=steps)
        return model, X

    def test_predict_equals_eval_mode_forward(self):
        X, y = _small_dataset()
        model = M.MLP(4, hidden=3, seed=5)
        self.assertEqual(
            model.predict(X), [row[0] for row in model.forward(X, training=False)]
        )

    def test_batchnorm_has_mode_gap_layernorm_has_none(self):
        batch_model, X = self._trained("batch")
        layer_model, _ = self._trained("layer")
        self.assertGreater(M.prediction_gap(batch_model, X), 0.0)
        self.assertEqual(M.prediction_gap(layer_model, X), 0.0)

    def test_dropout_only_active_in_training_mode(self):
        X, y = _small_dataset()
        model = M.MLP(4, hidden=6, norm="none", dropout=0.5, seed=1)
        first = model.predict(X)
        second = model.predict(X)
        self.assertEqual(first, second)  # 추론 모드는 결정적
        train_a = model.forward(X, training=True)
        train_b = model.forward(X, training=True)
        self.assertNotEqual(train_a, train_b)  # 학습 모드는 매번 다른 마스크

    def test_describe_reports_dropout_and_norm(self):
        model = M.MLP(4, hidden=5, norm="batch", dropout=0.3, seed=1)
        info = model.describe()
        self.assertEqual(info["norm"], "batch")
        self.assertAlmostEqual(info["dropout"], 0.3)
        self.assertEqual(info["num_parameters"], 4 * 5 + 5 + 5 + 1 + 5 + 5)


class TestTrainingLoop(unittest.TestCase):
    def test_loss_decreases(self):
        X, y = _small_dataset()
        model = M.MLP(4, hidden=4, norm="none", seed=0)
        log = M.train_regression(model, X, y, steps=200, learning_rate=0.05, batch_size=5, seed=0, eval_every=50)
        self.assertLess(log.train_losses[-1], log.train_losses[0])
        self.assertEqual(len(log.record_steps), len(log.train_losses))

    def test_same_seed_reproduces_run(self):
        X, y = _small_dataset()
        first = M.MLP(4, hidden=4, seed=8)
        second = M.MLP(4, hidden=4, seed=8)
        log_a = M.train_regression(first, X, y, steps=40, batch_size=2, seed=3, eval_every=20)
        log_b = M.train_regression(second, X, y, steps=40, batch_size=2, seed=3, eval_every=20)
        self.assertEqual(log_a.batch_losses, log_b.batch_losses)
        self.assertEqual(log_a.train_losses, log_b.train_losses)
        self.assertEqual(log_a.first_step_gradient_norm, log_b.first_step_gradient_norm)

    def test_eval_loss_recorded_when_eval_set_given(self):
        X, y = _small_dataset()
        model = M.MLP(4, hidden=3, seed=0)
        log = M.train_regression(
            model, X, y, steps=20, batch_size=5, seed=0, eval_every=10, X_eval=X, y_eval=y
        )
        self.assertEqual(len(log.eval_losses), len(log.train_losses))
        self.assertEqual(log.steps, 20)

    def test_full_batch_when_batch_size_is_none(self):
        X, y = _small_dataset()
        model = M.MLP(4, hidden=2, seed=0)
        log = M.train_regression(model, X, y, steps=3, batch_size=None, seed=0, eval_every=3)
        self.assertEqual(len(log.batch_losses), 3)

    def test_input_validation(self):
        X, y = _small_dataset()
        model = M.MLP(4, hidden=2, seed=0)
        with self.assertRaises(M.MLPError):
            M.train_regression(model, X, y, steps=0)
        with self.assertRaises(M.MLPError):
            M.train_regression(model, [], [])
        with self.assertRaises(M.MLPError):
            M.train_regression(model, X, y[:-1])
        with self.assertRaises(M.MLPError):
            M.train_regression(model, X, y, steps=2, X_eval=X, y_eval=y[:-1])

    def test_step_validation(self):
        model = M.MLP(4, hidden=2, seed=0)
        for bad in (0.0, -0.1, float("nan")):
            with self.assertRaises(M.MLPError):
                model.step(bad)

    def test_loss_rejects_mismatch(self):
        X, y = _small_dataset()
        model = M.MLP(4, hidden=2, seed=0)
        with self.assertRaises(M.MLPError):
            model.loss(X, y[:-1])


if __name__ == "__main__":
    unittest.main()
