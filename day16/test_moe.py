"""Day 16 - Expert · MoELayer 테스트: 순/역전파, 수치 미분, 동결 gate, capacity 버리기.

    python3 -m pytest day16 -q
    python3 -m unittest discover -s day16 -t . -v
"""

from __future__ import annotations

import math
import random
import unittest

try:  # 패키지로 import 될 때
    from . import moe
except ImportError:  # 폴더 안에서 단독 실행될 때
    import moe  # type: ignore[no-redef]


def _iter_params(model: object) -> list[tuple[list[float], int, list[float], int]]:
    """parameter_pairs()를 (값 리스트, 인덱스, 기울기 리스트, 인덱스) 목록으로 편다."""
    out: list[tuple[list[float], int, list[float], int]] = []
    for values, grads in model.parameter_pairs():  # type: ignore[attr-defined]
        if values and isinstance(values[0], list):
            for row, grow in zip(values, grads):
                for i in range(len(row)):
                    out.append((row, i, grow, i))
        else:
            for i in range(len(values)):
                out.append((values, i, grads, i))
    return out


class TestExpert(unittest.TestCase):
    def test_forward_shape_and_manual_value(self):
        expert = moe.Expert(2, 2, 2, rng=random.Random(0))
        expert.W1 = [[1.0, 0.0], [0.0, 1.0]]
        expert.W2 = [[1.0, 0.0], [0.0, 1.0]]
        expert.b1 = [0.0, 0.0]
        expert.b2 = [0.0, 0.0]
        out, cache = expert.forward([0.5, -1.0])
        self.assertAlmostEqual(out[0], math.tanh(0.5), places=15)
        self.assertAlmostEqual(out[1], math.tanh(-1.0), places=15)
        self.assertEqual(len(cache), 2)

    def test_deterministic_init_and_parameter_count(self):
        a = moe.Expert(3, 4, 2, rng=random.Random(7))
        b = moe.Expert(3, 4, 2, rng=random.Random(7))
        c = moe.Expert(3, 4, 2, rng=random.Random(8))
        self.assertEqual(a.W1, b.W1)
        self.assertEqual(a.W2, b.W2)
        self.assertNotEqual(a.W1, c.W1)
        self.assertEqual(a.num_parameters(), 3 * 4 + 4 + 4 * 2 + 2)
        self.assertEqual(len(a.parameter_pairs()), 4)

    def test_invalid_dims(self):
        with self.assertRaises(moe.MoEError):
            moe.Expert(0, 2)
        with self.assertRaises(moe.MoEError):
            moe.Expert(2, -1)
        with self.assertRaises(moe.MoEError):
            moe.Expert(2, 2, 0)

    def test_backward_manual_identity_weights(self):
        expert = moe.Expert(2, 2, 2, rng=random.Random(1))
        expert.W1 = [[1.0, 0.0], [0.0, 1.0]]
        expert.W2 = [[1.0, 0.0], [0.0, 1.0]]
        expert.b1 = [0.0, 0.0]
        expert.b2 = [0.0, 0.0]
        out, cache = expert.forward([0.5, -1.0])
        grad_x = expert.backward([1.0, 1.0], cache)
        self.assertAlmostEqual(grad_x[0], 1.0 - math.tanh(0.5) ** 2, places=14)
        self.assertAlmostEqual(grad_x[1], 1.0 - math.tanh(-1.0) ** 2, places=14)
        # W2[k][j] += grad_out[k] * hidden[j]
        self.assertAlmostEqual(expert.grad_W2[0][0], math.tanh(0.5), places=14)
        self.assertAlmostEqual(expert.grad_b2[1], 1.0, places=14)

    def test_backward_matches_finite_difference(self):
        rng = random.Random(3)
        expert = moe.Expert(3, 2, 2, rng=random.Random(4))
        x = [rng.gauss(0.0, 1.0) for _ in range(3)]
        grad_out = [rng.gauss(0.0, 1.0) for _ in range(2)]

        def loss() -> float:
            out, _ = expert.forward(x)
            return sum(g * o for g, o in zip(grad_out, out))

        expert.zero_grad()
        _out, cache = expert.forward(x)
        grad_x = expert.backward(grad_out, cache)
        analytic = [gr[gi] for (_row, _i, gr, gi) in _iter_params(expert)]
        items = _iter_params(expert)
        eps = 1e-6
        for n, (vals, idx, _gr, _gi) in enumerate(items):
            orig = vals[idx]
            vals[idx] = orig + eps
            lp = loss()
            vals[idx] = orig - eps
            lm = loss()
            vals[idx] = orig
            self.assertAlmostEqual((lp - lm) / (2 * eps), analytic[n], places=6)
        for i in range(3):
            orig = x[i]
            x[i] = orig + eps
            lp = loss()
            x[i] = orig - eps
            lm = loss()
            x[i] = orig
            self.assertAlmostEqual((lp - lm) / (2 * eps), grad_x[i], places=6)

    def test_zero_grad(self):
        expert = moe.Expert(2, 2, 2, rng=random.Random(0))
        out, cache = expert.forward([1.0, 2.0])
        expert.backward([1.0, -1.0], cache)
        expert.zero_grad()
        for values, grads in expert.parameter_pairs():
            if values and isinstance(values[0], list):
                for grow in grads:
                    self.assertTrue(all(g == 0.0 for g in grow))
            else:
                self.assertTrue(all(g == 0.0 for g in grads))

    def test_forward_invalid_input(self):
        expert = moe.Expert(2, 2, 2, rng=random.Random(0))
        with self.assertRaises(moe.MoEError):
            expert.forward([1.0])
        with self.assertRaises(moe.MoEError):
            expert.forward([1.0, float("nan")])
        with self.assertRaises(moe.MoEError):
            expert.backward([1.0], ([1.0, 1.0], [0.0, 0.0]))


class TestMoELayerBasics(unittest.TestCase):
    def test_constructor_validation(self):
        with self.assertRaises(moe.MoEError):
            moe.MoELayer(4, 2, 2, top_k=3)
        with self.assertRaises(moe.MoEError):
            moe.MoELayer(4, 2, 2, aux_alpha=-0.1)
        with self.assertRaises(moe.MoEError):
            moe.MoELayer(4, 2, 2, gate_init_std=-1.0)
        with self.assertRaises(moe.MoEError):
            moe.MoELayer(0, 2, 2)
        with self.assertRaises(moe.MoEError):
            moe.MoELayer(4, 2, 0)

    def test_parameter_counts(self):
        layer = moe.MoELayer(4, 3, 2, top_k=1, seed=0)
        expert_params = 4 * 3 + 3 + 3 * 4 + 4
        self.assertEqual(layer.expert_parameters(), expert_params)
        self.assertEqual(layer.num_parameters(), 4 * 2 + 2 * expert_params)
        self.assertEqual(layer.active_parameters_per_token(), 4 * 2 + expert_params)
        layer2 = moe.MoELayer(4, 3, 2, top_k=2, seed=0)
        self.assertEqual(layer2.active_parameters_per_token(), 4 * 2 + 2 * expert_params)
        self.assertEqual(len(layer.parameter_pairs()), 1 + 2 * 4)

    def test_determinism_and_seed(self):
        X = [[0.5, -0.2, 0.1, 0.3], [-0.4, 0.2, 0.6, -0.1]]
        a = moe.MoELayer(4, 3, 2, top_k=1, seed=11)
        b = moe.MoELayer(4, 3, 2, top_k=1, seed=11)
        c = moe.MoELayer(4, 3, 2, top_k=1, seed=12)
        out_a = a.forward(X)
        out_b = b.forward(X)
        out_c = c.forward(X)
        self.assertEqual(out_a, out_b)
        self.assertNotEqual(out_a, out_c)

    def test_forward_matches_manual_top1(self):
        layer = moe.MoELayer(2, 2, 2, top_k=1, renormalize=False, seed=0)
        layer.gate = [[5.0, 0.0], [0.0, 0.0]]
        X = [[1.0, 0.0], [-1.0, 0.0]]
        out = layer.forward(X)
        probs = layer.last["probs"]
        indices = layer.last["indices"]
        self.assertEqual(indices, [[0], [1]])
        for t in range(2):
            e = indices[t][0]
            w = probs[t][e]
            e_out, _ = layer.experts[e].forward(X[t])
            for i in range(2):
                self.assertAlmostEqual(out[t][i], w * e_out[i], places=14)

    def test_forward_invalid_X(self):
        layer = moe.MoELayer(4, 3, 2, top_k=1, seed=0)
        with self.assertRaises(moe.MoEError):
            layer.forward([])
        with self.assertRaises(moe.MoEError):
            layer.forward([[1.0, 2.0]])
        with self.assertRaises(moe.MoEError):
            layer.forward([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0]])

    def test_topk_weight_sums(self):
        X = [[random.Random(t).gauss(0.0, 1.0) for _ in range(4)] for t in range(8)]
        raw = moe.MoELayer(4, 3, 3, top_k=2, renormalize=False, seed=3)
        ren = moe.MoELayer(4, 3, 3, top_k=2, renormalize=True, seed=3)
        raw.forward(X)
        ren.forward(X)
        for row in ren.last["weights"]:
            self.assertAlmostEqual(sum(row), 1.0, places=14)
        for t, row in enumerate(raw.last["weights"]):
            self.assertLessEqual(sum(row), 1.0 + 1e-15)
            self.assertGreater(sum(row), 0.0)
        self.assertEqual(ren.last["assignments_total"], 16)

    def test_last_fields_without_capacity(self):
        X = [[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]]
        layer = moe.MoELayer(4, 3, 4, top_k=1, aux_alpha=0.05, seed=5)
        layer.forward(X)
        last = layer.last
        self.assertIsNone(last["capacity"])
        self.assertEqual(last["drop_total"], 0)
        self.assertEqual(last["kept_total"], 2)
        self.assertEqual(sum(last["kept_counts"]), 2)
        self.assertEqual(sum(last["route_counts"]), 2)
        self.assertAlmostEqual(
            last["aux_loss"], moe.load_balancing_aux(last["probs"], last["indices"], 0.05), places=12
        )

    def test_aux_alpha_override(self):
        X = [[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]]
        layer = moe.MoELayer(4, 3, 4, top_k=1, aux_alpha=0.05, seed=5)
        layer.forward(X, aux_alpha=0.0)
        self.assertEqual(layer.last["aux_loss"], 0.0)
        self.assertEqual(layer.last["aux_alpha"], 0.0)

    def test_backward_requires_forward(self):
        layer = moe.MoELayer(4, 3, 2, top_k=1, seed=0)
        with self.assertRaises(moe.MoEError):
            layer.backward([[1.0, 1.0, 1.0, 1.0]])

    def test_backward_invalid_grad_shape(self):
        layer = moe.MoELayer(4, 3, 2, top_k=1, seed=0)
        layer.forward([[0.1, 0.2, 0.3, 0.4]])
        with self.assertRaises(moe.MoEError):
            layer.backward([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
        with self.assertRaises(moe.MoEError):
            layer.backward([[1.0, 1.0]])

    def test_zero_grad(self):
        layer = moe.MoELayer(4, 3, 2, top_k=1, aux_alpha=0.1, seed=0)
        X = [[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]]
        layer.forward(X)
        layer.backward([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        layer.zero_grad()
        for values, grads in layer.parameter_pairs():
            if values and isinstance(values[0], list):
                for grow in grads:
                    self.assertTrue(all(g == 0.0 for g in grow))
            else:
                self.assertTrue(all(g == 0.0 for g in grads))

    def test_gradient_accumulates_linearly(self):
        X = [[0.1, 0.2, 0.3], [0.4, -0.3, 0.2], [-0.2, 0.5, 0.1]]
        gy = [[1.0, -0.5, 0.2], [0.3, 0.8, -0.4], [-0.1, 0.2, 0.9]]
        layer = moe.MoELayer(3, 2, 3, top_k=2, renormalize=True, aux_alpha=0.0, seed=8)
        layer.forward(X)
        layer.backward(gy)
        first = [gr[gi] for (_r, _i, gr, gi) in _iter_params(layer)]
        layer.forward(X)
        layer.backward([[2.0 * v for v in row] for row in gy])
        second = [gr[gi] for (_r, _i, gr, gi) in _iter_params(layer)]
        for a, b in zip(first, second):
            self.assertAlmostEqual(b, 3.0 * a, places=9)


class TestMoELayerGradients(unittest.TestCase):
    def _check_gradients(
        self,
        top_k: int,
        renormalize: bool,
        aux_alpha: float,
        capacity_factor: float | None,
        drop_policy: str = "first",
    ) -> None:
        rng = random.Random(5)
        layer = moe.MoELayer(
            3,
            2,
            2,
            top_k=top_k,
            renormalize=renormalize,
            aux_alpha=aux_alpha,
            seed=9,
        )
        X = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(4)]
        gy = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(4)]
        kwargs: dict[str, object] = {}
        if capacity_factor is not None:
            kwargs["capacity_factor"] = capacity_factor
            kwargs["drop_policy"] = drop_policy

        def loss() -> float:
            out = layer.forward(X, **kwargs)  # type: ignore[arg-type]
            linear = sum(
                gy[t][i] * out[t][i] for t in range(len(X)) for i in range(3)
            )
            return linear + float(layer.last["aux_loss"])

        layer.zero_grad()
        layer.forward(X, **kwargs)  # type: ignore[arg-type]
        grad_x = layer.backward(gy)
        items = _iter_params(layer)
        analytic = [gr[gi] for (_row, _i, gr, gi) in items]
        eps = 1e-6
        for n, (vals, idx, _gr, _gi) in enumerate(items):
            orig = vals[idx]
            vals[idx] = orig + eps
            lp = loss()
            vals[idx] = orig - eps
            lm = loss()
            vals[idx] = orig
            self.assertAlmostEqual((lp - lm) / (2 * eps), analytic[n], places=5)

        for t in range(len(X)):
            for i in range(3):
                orig = X[t][i]
                X[t][i] = orig + eps
                lp = loss()
                X[t][i] = orig - eps
                lm = loss()
                X[t][i] = orig
                self.assertAlmostEqual((lp - lm) / (2 * eps), grad_x[t][i], places=5)

    def test_gradients_top1_raw(self):
        self._check_gradients(top_k=1, renormalize=False, aux_alpha=0.0, capacity_factor=None)

    def test_gradients_top1_raw_with_aux(self):
        self._check_gradients(top_k=1, renormalize=False, aux_alpha=0.7, capacity_factor=None)

    def test_gradients_top1_renormalized_with_aux(self):
        self._check_gradients(top_k=1, renormalize=True, aux_alpha=0.7, capacity_factor=None)

    def test_gradients_top2_raw_with_aux(self):
        self._check_gradients(top_k=2, renormalize=False, aux_alpha=0.7, capacity_factor=None)

    def test_gradients_top2_renormalized_with_aux(self):
        self._check_gradients(top_k=2, renormalize=True, aux_alpha=0.7, capacity_factor=None)

    def test_gradients_with_capacity_drop_first(self):
        self._check_gradients(
            top_k=1, renormalize=False, aux_alpha=0.7, capacity_factor=0.5, drop_policy="first"
        )

    def test_gradients_with_capacity_drop_highest_prob_top2(self):
        self._check_gradients(
            top_k=2,
            renormalize=True,
            aux_alpha=0.7,
            capacity_factor=0.5,
            drop_policy="highest_prob",
        )


class TestMoELayerGateGradientAndCapacity(unittest.TestCase):
    def test_renormalized_top1_has_no_task_gradient_on_gate(self):
        X = [[0.5, -0.2, 0.1, 0.3], [-0.4, 0.2, 0.6, -0.1], [0.2, 0.2, -0.5, 0.4]]
        gy = [[1.0, -0.5, 0.2, 0.3], [0.4, 0.1, -0.2, 0.7], [-0.3, 0.6, 0.2, -0.1]]
        ren = moe.MoELayer(4, 3, 3, top_k=1, renormalize=True, aux_alpha=0.0, seed=2)
        ren.zero_grad()
        ren.forward(X)
        ren.backward(gy)
        self.assertTrue(all(v == 0.0 for row in ren.grad_gate for v in row))
        self.assertTrue(
            any(abs(g) > 0.0 for expert in ren.experts for row in expert.grad_W2 for g in row)
        )

        raw = moe.MoELayer(4, 3, 3, top_k=1, renormalize=False, aux_alpha=0.0, seed=2)
        raw.zero_grad()
        raw.forward(X)
        raw.backward(gy)
        self.assertTrue(any(abs(v) > 1e-12 for row in raw.grad_gate for v in row))

    def test_renormalized_top1_aux_still_reaches_gate(self):
        X = [[0.5, -0.2, 0.1, 0.3], [-0.4, 0.2, 0.6, -0.1], [0.2, 0.2, -0.5, 0.4]]
        gy = [[0.0] * 4 for _ in range(3)]
        ren = moe.MoELayer(4, 3, 3, top_k=1, renormalize=True, aux_alpha=1.0, seed=2)
        ren.zero_grad()
        ren.forward(X)
        ren.backward(gy)
        self.assertTrue(any(abs(v) > 1e-12 for row in ren.grad_gate for v in row))

    def test_capacity_dropping_outputs_zero_for_dropped_tokens(self):
        layer = moe.MoELayer(2, 1, 2, top_k=1, renormalize=False, aux_alpha=0.0, seed=4)
        layer.gate = [[1.0, 0.0], [0.0, 0.0]]
        X = [[1.0, 0.0]] * 4  # 모두 expert 0 (로짓 [1,0])
        out = layer.forward(X, capacity_factor=0.4)  # C = ceil(0.4·4/2) = 1
        self.assertEqual(layer.last["capacity"], 1)
        self.assertEqual(layer.last["kept"], [[True], [False], [False], [False]])
        self.assertEqual(layer.last["drop_total"], 3)
        self.assertEqual(layer.last["tokens_fully_dropped"], 3)
        self.assertAlmostEqual(layer.last["drop_rate"], 0.75, places=12)
        p0 = layer.last["probs"][0][0]
        e_out, _ = layer.experts[0].forward(X[0])
        for i in range(2):
            self.assertAlmostEqual(out[0][i], p0 * e_out[i], places=14)
            for t in range(1, 4):
                self.assertEqual(out[t][i], 0.0)

        # 버려진 토큰의 grad_y는 expert로 흐르지 않는다
        layer.zero_grad()
        layer.forward(X, capacity_factor=0.4)
        grad_x = layer.backward([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
        for t in range(1, 4):
            self.assertEqual(grad_x[t], [0.0, 0.0])
        for grow in layer.experts[1].grad_W1:
            self.assertTrue(all(g == 0.0 for g in grow))
        self.assertTrue(any(abs(g) > 1e-12 for row in layer.experts[0].grad_W2 for g in row))

    def test_capacity_drop_highest_prob_keeps_confident_tokens(self):
        layer = moe.MoELayer(2, 1, 2, top_k=1, renormalize=False, aux_alpha=0.0, seed=4)
        # token 0,1: expert 0로 가되 token 1의 로짓이 더 큼 → highest_prob면 token 1이 남는다
        X = [[1.0, 0.0], [3.0, 0.0]]
        out_first = layer.forward(X, capacity_factor=0.5, drop_policy="first")  # C = ceil(0.5·2/2)=1
        self.assertEqual(layer.last["kept"], [[True], [False]])
        out_high = layer.forward(X, capacity_factor=0.5, drop_policy="highest_prob")
        self.assertEqual(layer.last["kept"], [[False], [True]])
        self.assertTrue(all(v == 0.0 for v in out_high[0]))
        self.assertTrue(any(abs(v) > 0.0 for v in out_first[0]))
        self.assertTrue(any(abs(v) > 0.0 for v in out_high[1]))

    def test_capacity_zero_drops(self):
        layer = moe.MoELayer(2, 1, 2, top_k=1, seed=4)
        X = [[1.0, 0.0], [0.0, 1.0]] * 4
        layer.forward(X, capacity_factor=10.0)
        self.assertEqual(layer.last["drop_total"], 0)
        self.assertEqual(layer.last["kept_total"], 8)

    def test_capacity_dispatch_random_requires_rng(self):
        layer = moe.MoELayer(2, 1, 2, top_k=1, seed=4)
        X = [[1.0, 0.0], [0.0, 1.0]] * 4
        with self.assertRaises(moe.MoEError):
            layer.forward(X, capacity_factor=1.0, drop_policy="random")

    def test_capacity_kept_counts_match_last(self):
        layer = moe.MoELayer(4, 3, 3, top_k=2, renormalize=True, seed=1)
        X = [[random.Random(t).gauss(0.0, 1.0) for _ in range(4)] for t in range(10)]
        layer.forward(X, capacity_factor=0.8)
        last = layer.last
        kept_total = sum(sum(1 for flag in row if flag) for row in last["kept"])
        self.assertEqual(last["kept_total"], kept_total)
        self.assertEqual(sum(last["kept_counts"]), kept_total)
        self.assertEqual(last["drop_total"], last["assignments_total"] - kept_total)


if __name__ == "__main__":
    unittest.main()
