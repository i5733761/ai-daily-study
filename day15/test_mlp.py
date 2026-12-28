"""Day 15 - LoRAMLP 테스트: 상태 복사 · 모드별 파라미터 수 · 수치 미분 · Adam 학습 · apply_linear.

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

from day05.experiment import Adam  # type: ignore[import-not-found]  # Day 05의 Adam 재사용


def _randn(rows: int, cols: int, seed: int, scale: float = 1.0) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) * scale for _ in range(cols)] for _ in range(rows)]


def _tiny_mlp(**kwargs) -> lr.LoRAMLP:
    state = {
        "W1": [[0.5, -0.5], [0.0, 1.0]],     # hidden 2 × in 2
        "b1": [0.0, 0.5],
        "W2": [[1.0, -1.0]],                 # out 1 × hidden 2
        "b2": [0.25],
    }
    return lr.LoRAMLP(2, 2, 1, base_state=state, **kwargs)


class TestLoRAMLPInit(unittest.TestCase):
    def test_state_dict_roundtrip(self):
        base = lr.LoRAMLP(4, 6, 3, seed=7)
        state = base.state_dict()
        clone = lr.LoRAMLP(4, 6, 3, layer1="frozen", layer2="frozen", base_state=state)
        x = _randn(5, 4, 1)
        self.assertEqual(lr.max_abs_difference(base.predict(x), clone.predict(x)), 0.0)
        for key in ("W1", "b1", "W2", "b2"):
            self.assertIn(key, state)

    def test_state_dict_is_independent_copy(self):
        model = lr.LoRAMLP(3, 4, 2, seed=1)
        state = model.state_dict()
        before = state["W1"][0][0]  # type: ignore[index]
        model.layer1.W[0][0] = before + 10.0
        self.assertEqual(state["W1"][0][0], before)  # type: ignore[index]
        state2 = model.state_dict()
        self.assertEqual(state2["W1"][0][0], before + 10.0)  # type: ignore[index]

    def test_invalid_arguments(self):
        with self.assertRaises(lr.LoRAError):
            lr.LoRAMLP(4, 6, 3, layer1="bad")
        with self.assertRaises(lr.LoRAError):
            lr.LoRAMLP(0, 6, 3)
        with self.assertRaises(lr.LoRAError):
            lr.LoRAMLP(4, 6, 3, seed=1.5)  # type: ignore[arg-type]
        with self.assertRaises(lr.LoRAError):
            lr.LoRAMLP(4, 6, 3, base_state={"W1": [[0.0]]})  # 키 부족
        with self.assertRaises(lr.LoRAError):
            lr.LoRAMLP(4, 6, 3, base_state=[1, 2, 3])  # type: ignore[arg-type]
        state = lr.LoRAMLP(4, 6, 3, seed=1).state_dict()
        state["W1"] = [[0.0, 0.0, 0.0, 0.0]]  # 모양 (1,4) vs (6,4)
        with self.assertRaises(lr.LoRAError):
            lr.LoRAMLP(4, 6, 3, base_state=state)

    def test_trainable_counts_by_mode(self):
        in_f, hid, out_f = 16, 32, 6
        full_base = in_f * hid + hid + hid * out_f + out_f
        cases = {
            ("full", "full"): full_base,
            ("frozen", "frozen"): 0,
            ("lora", "lora"): 2 * (in_f + hid) + 2 * (hid + out_f),
            ("lora", "frozen"): 2 * (in_f + hid),
            ("frozen", "lora"): 2 * (hid + out_f),
        }
        for (m1, m2), expected in cases.items():
            model = lr.LoRAMLP(in_f, hid, out_f, layer1=m1, layer2=m2, rank1=2, rank2=2, seed=1)
            self.assertEqual(model.num_base_parameters(), full_base)
            self.assertEqual(model.num_trainable_parameters(), expected, msg=f"{m1}/{m2}")
        model = lr.LoRAMLP(16, 32, 6, layer1="lora", layer2="lora", rank1=4, rank2=4, seed=1)
        self.assertEqual(model.num_trainable_parameters(), 4 * (16 + 32) + 4 * (32 + 6))

    def test_parameter_pairs_match_trainable_count(self):
        for m1, m2 in (("full", "full"), ("lora", "lora"), ("lora", "frozen"), ("frozen", "lora"), ("frozen", "frozen")):
            model = lr.LoRAMLP(6, 8, 4, layer1=m1, layer2=m2, rank1=2, rank2=2, seed=2)
            total = 0
            for values, grads in model.parameter_pairs():
                if values and isinstance(values[0], list):
                    self.assertEqual(len(values), len(grads))
                    total += sum(len(row) for row in values)  # type: ignore[arg-type]
                else:
                    total += len(values)
            self.assertEqual(total, model.num_trainable_parameters(), msg=f"{m1}/{m2}")

    def test_describe(self):
        model = lr.LoRAMLP(16, 32, 6, layer1="lora", layer2="frozen", rank1=2, rank2=2, seed=1)
        d = model.describe()
        self.assertEqual(d["in_features"], 16)
        self.assertEqual(d["hidden"], 32)
        self.assertEqual(d["out_features"], 6)
        self.assertEqual(d["base_parameters"], 742)
        self.assertEqual(d["trainable_parameters"], 96)
        self.assertAlmostEqual(d["trainable_fraction"], 96 / 742, places=12)
        self.assertEqual(d["layer1"]["rank"], 2)  # type: ignore[index]
        self.assertTrue(d["layer2"]["frozen"])  # type: ignore[index]


class TestLoRAMLPForwardBackward(unittest.TestCase):
    def test_forward_manual_tiny(self):
        model = _tiny_mlp(layer1="full", layer2="full")
        x = [[1.0, 2.0]]
        # pre1 = [0.5*1 - 0.5*2, 0*1 + 1*2] + b1 = [-0.5, 2.5]
        # h = tanh([-0.5, 2.5]); out = 1*h0 - 1*h1 + 0.25
        h0 = math.tanh(-0.5)
        h1 = math.tanh(2.5)
        expected = [[h0 - h1 + 0.25]]
        out = model.forward(x)
        self.assertAlmostEqual(out[0][0], expected[0][0], places=12)
        self.assertAlmostEqual(model.predict(x)[0][0], expected[0][0], places=12)
        self.assertAlmostEqual(model.mse(x, expected), 0.0, places=24)

    def test_forward_validation(self):
        model = _tiny_mlp(layer1="full", layer2="full")
        with self.assertRaises(lr.LoRAError):
            model.forward([[1.0, 2.0, 3.0]])
        with self.assertRaises(lr.LoRAError):
            model.predict([[1.0, 2.0, 3.0]])
        with self.assertRaises(lr.LoRAError):
            model.backward([[1.0]])
        with self.assertRaises(lr.LoRAError):
            model.mse([[1.0, 2.0]], [[1.0, 2.0]])

    def test_numerical_gradients_full(self):
        model = lr.LoRAMLP(4, 5, 3, layer1="full", layer2="full", seed=3)
        x = _randn(3, 4, 11)
        c = _randn(3, 3, 12)
        eps = 1e-6

        def loss() -> float:
            y = model.forward(x)
            return sum(c[i][j] * y[i][j] for i in range(3) for j in range(3))

        model.zero_grad()
        model.forward(x)
        dx = model.backward(c)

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

        self.assertLess(lr.max_abs_difference(numeric(model.layer1.W), model.layer1.grad_W), 1e-6)
        self.assertLess(lr.max_abs_difference(numeric(model.layer2.W), model.layer2.grad_W), 1e-6)
        b1_num = numeric([model.layer1.b])[0]  # type: ignore[arg-type]
        for j in range(5):
            self.assertLess(abs(b1_num[j] - model.layer1.grad_b[j]), 1e-6)  # type: ignore[index]
        self.assertLess(lr.max_abs_difference(numeric(x), dx), 1e-6)

    def test_numerical_gradients_lora(self):
        model = lr.LoRAMLP(4, 5, 3, layer1="lora", layer2="lora", rank1=2, rank2=2, alpha1=2.0, alpha2=2.0, seed=3)
        rng = random.Random(5)
        for layer in (model.layer1, model.layer2):
            assert layer.A is not None and layer.B is not None
            for row in layer.A:
                for j in range(len(row)):
                    row[j] = rng.gauss(0.0, 0.4)
            for row in layer.B:
                for j in range(len(row)):
                    row[j] = rng.gauss(0.0, 0.4)
        x = _randn(2, 4, 11)
        c = _randn(2, 3, 12)
        eps = 1e-6

        def loss() -> float:
            y = model.forward(x)
            return sum(c[i][j] * y[i][j] for i in range(2) for j in range(3))

        model.zero_grad()
        model.forward(x)
        dx = model.backward(c)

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

        self.assertLess(lr.max_abs_difference(numeric(model.layer1.A), model.layer1.grad_A), 1e-6)  # type: ignore[arg-type]
        self.assertLess(lr.max_abs_difference(numeric(model.layer1.B), model.layer1.grad_B), 1e-6)  # type: ignore[arg-type]
        self.assertLess(lr.max_abs_difference(numeric(model.layer2.A), model.layer2.grad_A), 1e-6)  # type: ignore[arg-type]
        self.assertLess(lr.max_abs_difference(numeric(model.layer2.B), model.layer2.grad_B), 1e-6)  # type: ignore[arg-type]
        self.assertLess(lr.max_abs_difference(numeric(x), dx), 1e-6)
        # 기저 가중치 기울기는 0
        self.assertTrue(all(v == 0.0 for row in model.layer1.grad_W for v in row))
        self.assertTrue(all(v == 0.0 for row in model.layer2.grad_W for v in row))

    def test_frozen_layers_do_not_move(self):
        model = lr.LoRAMLP(4, 5, 3, layer1="frozen", layer2="lora", rank2=2, seed=3)
        w1_before = lr.copy_matrix(model.layer1.W)
        x = _randn(2, 4, 1)
        c = _randn(2, 3, 2)
        model.zero_grad()
        model.forward(x)
        model.backward(c)
        self.assertTrue(all(v == 0.0 for row in model.layer1.grad_W for v in row))
        self.assertEqual(model.layer1.W, w1_before)
        self.assertTrue(all(v == 0.0 for row in model.layer2.grad_W for v in row))
        # 첫 스텝: B=0 초기화라 grad_A는 0, grad_B는 0이 아니다
        self.assertEqual(lr.frobenius_norm(model.layer2.grad_A), 0.0)  # type: ignore[arg-type]
        self.assertGreater(lr.frobenius_norm(model.layer2.grad_B), 0.0)  # type: ignore[arg-type]

    def test_zero_grad_resets_all(self):
        model = lr.LoRAMLP(4, 5, 3, layer1="lora", layer2="lora", rank1=2, rank2=2, seed=3)
        x = _randn(2, 4, 1)
        model.forward(x)
        model.backward(_randn(2, 3, 2))
        model.zero_grad()
        for layer in (model.layer1, model.layer2):
            self.assertTrue(all(v == 0.0 for row in layer.grad_A for v in row))  # type: ignore[union-attr]
            self.assertTrue(all(v == 0.0 for row in layer.grad_B for v in row))  # type: ignore[union-attr]

    def test_predict_does_not_break_forward_cache(self):
        model = lr.LoRAMLP(4, 5, 3, layer1="lora", layer2="lora", rank1=2, rank2=2, seed=3)
        x = _randn(2, 4, 1)
        c = _randn(2, 3, 2)
        model.zero_grad()
        model.forward(x)
        _ = model.predict(x)
        dx = model.backward(c)
        self.assertEqual(len(dx), 2)
        self.assertEqual(len(dx[0]), 4)


class TestLoRAMLPWithAdam(unittest.TestCase):
    def test_adam_training_reduces_loss_full_and_lora(self):
        xs = _randn(32, 4, 2)
        teacher = lr.LoRAMLP(4, 6, 2, layer1="full", layer2="full", seed=5)
        ys = teacher.predict(xs)
        for mode in ("full", "lora"):
            kwargs = {"layer1": mode, "layer2": mode}
            if mode == "lora":
                kwargs.update({"rank1": 2, "rank2": 2})
            model = lr.LoRAMLP(4, 6, 2, seed=9, **kwargs)
            before = model.mse(xs, ys)
            optimizer = Adam(model, learning_rate=0.05)
            for step in range(60):
                xb = [xs[(step * 3 + i) % len(xs)] for i in range(8)]
                yb = [ys[(step * 3 + i) % len(xs)] for i in range(8)]
                pred = model.forward(xb)
                d = len(yb[0])
                n = len(xb)
                d_pred = [[2.0 * (pred[i][j] - yb[i][j]) / (n * d) for j in range(d)] for i in range(n)]
                model.zero_grad()
                model.backward(d_pred)
                optimizer.step()
            after = model.mse(xs, ys)
            self.assertLess(after, before * 0.5, msg=f"mode={mode}: {before} -> {after}")

    def test_apply_linear_matches_forward(self):
        layer = lr.LoRALinear(5, 4, rank=2, alpha=4.0, seed=2)
        rng = random.Random(4)
        for row in layer.A:  # type: ignore[union-attr]
            for j in range(len(row)):
                row[j] = rng.gauss(0.0, 0.3)
        for row in layer.B:  # type: ignore[union-attr]
            for j in range(len(row)):
                row[j] = rng.gauss(0.0, 0.3)
        x = _randn(3, 5, 7)
        self.assertLess(lr.max_abs_difference(lr.apply_linear(layer, x), layer.forward(x)), 1e-12)
        with self.assertRaises(lr.LoRAError):
            lr.apply_linear(layer, [[1.0, 2.0]])
        full = lr.LoRALinear(5, 4, rank=None, seed=2)
        self.assertLess(lr.max_abs_difference(lr.apply_linear(full, x), full.forward(x)), 1e-12)


if __name__ == "__main__":
    unittest.main()
