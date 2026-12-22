"""Day 09 - 위치 전용 attention head(probe)와 Adam 단위 테스트.

    python3 -m pytest day09 -q
    python3 -m unittest discover -s day09 -t . -v
"""

from __future__ import annotations

import math
import unittest

try:  # 패키지로 import 될 때
    from . import probe as pb
    from .probe import SCHEMES, Adam, PositionOnlyHead, ProbeError, score_kernel, train_head
except ImportError:  # 폴더 안에서 단독 실행될 때
    import probe as pb  # type: ignore[no-redef]
    from probe import SCHEMES, Adam, PositionOnlyHead, ProbeError, score_kernel, train_head  # type: ignore[no-redef]


def _collect_leaves(values, grads, out):
    """중첩 리스트 파라미터에서 (값 리스트, 인덱스, 기울기 리스트, 인덱스)를 모은다."""
    if isinstance(values[0], list):
        for v, g in zip(values, grads):
            _collect_leaves(v, g, out)
    else:
        for idx in range(len(values)):
            out.append((values, idx, grads, idx))


class TestPositionOnlyHeadStructure(unittest.TestCase):
    def test_unknown_scheme_raises(self):
        with self.assertRaises(ProbeError):
            PositionOnlyHead("unknown", 8, 4)

    def test_constructor_validation(self):
        with self.assertRaises(ProbeError):
            PositionOnlyHead("rope", 0, 4)
        with self.assertRaises(ProbeError):
            PositionOnlyHead("rope", 4, 0)
        with self.assertRaises(ProbeError):
            PositionOnlyHead("rope", 5, 4)  # 홀수 d_model
        with self.assertRaises(ProbeError):
            PositionOnlyHead("rope", 4, 4, seed=True)  # type: ignore[arg-type]
        with self.assertRaises(ProbeError):
            PositionOnlyHead("rope", 4, 4, base=0.0)
        with self.assertRaises(ProbeError):
            PositionOnlyHead("sinusoidal_block", 5, 4)

    def test_parameter_counts(self):
        d, length = 6, 4
        expected = {
            "none": 2 * d,
            "learned_absolute": 2 * length * d,
            "sinusoidal": 2 * d * d,
            "sinusoidal_block": 2 * (d // 2) * 4,
            "rope": 2 * d,
        }
        for scheme, count in expected.items():
            head = PositionOnlyHead(scheme, d, length, seed=0)
            self.assertEqual(head.num_parameters(), count, scheme)

    def test_parameter_pairs_match_shapes(self):
        head = PositionOnlyHead("sinusoidal_block", 8, 4, seed=0)
        pairs = head.parameter_pairs()
        self.assertEqual(len(pairs), 2)
        for values, grads in pairs:
            self.assertEqual(len(values), 4)
            self.assertEqual(len(values[0]), 4)
            self.assertEqual(len(grads), 4)
            self.assertTrue(all(g == 0.0 for row in grads for g in row))

    def test_causal_scores_shape(self):
        head = PositionOnlyHead("rope", 4, 4, seed=0)
        scores = head.causal_scores(4)
        self.assertEqual([len(row) for row in scores], [1, 2, 3, 4])
        self.assertTrue(all(isinstance(v, float) for row in scores for v in row))

    def test_causal_scores_length_validation(self):
        head = PositionOnlyHead("rope", 4, 4, seed=0)
        with self.assertRaises(ProbeError):
            head.causal_scores(0)
        with self.assertRaises(ProbeError):
            head.causal_scores(True)  # type: ignore[arg-type]

    def test_learned_absolute_cannot_extend(self):
        head = PositionOnlyHead("learned_absolute", 4, 5, seed=0)
        self.assertEqual(len(head.causal_scores(5)), 5)
        with self.assertRaises(ProbeError):
            head.causal_scores(6)
        with self.assertRaises(ProbeError):
            head.evaluate(6, 2)
        with self.assertRaises(ProbeError):
            head.loss_and_backward(6, 2)

    def test_offset_validation(self):
        head = PositionOnlyHead("rope", 4, 5, seed=0)
        for offset in (0, 5, -1, 1.5, True):
            with self.assertRaises(ProbeError):
                head.evaluate(5, offset)  # type: ignore[arg-type]
        with self.assertRaises(ProbeError):
            head.loss_and_backward(5, 0)


class TestPositionOnlyHeadValues(unittest.TestCase):
    def test_none_scheme_is_uniform(self):
        head = PositionOnlyHead("none", 4, 6, seed=0)
        scores = head.causal_scores(6)
        for row in scores:
            for value in row:
                self.assertAlmostEqual(value, row[0], places=14)
        result = head.evaluate(6, 2)
        # 점수가 모두 같으면 softmax는 균일, argmax는 첫 키(0) → 정답은 i=2에서만 1개
        self.assertAlmostEqual(result["accuracy"], 1.0 / 4.0, places=12)
        uniform_ce = sum(math.log(i + 1) for i in range(2, 6)) / 4.0
        self.assertAlmostEqual(result["ce"], uniform_ce, places=12)

    def test_evaluate_per_position(self):
        head = PositionOnlyHead("rope", 4, 5, seed=1)
        result = head.evaluate(5, 2)
        self.assertEqual(len(result["per_position"]), 3)
        self.assertEqual([row["query_position"] for row in result["per_position"]], [2, 3, 4])
        self.assertEqual([row["target"] for row in result["per_position"]], [0, 1, 2])
        mean_weight = sum(row["weight_on_target"] for row in result["per_position"]) / 3.0
        self.assertAlmostEqual(result["mean_target_weight"], mean_weight, places=12)
        self.assertGreaterEqual(result["ce"], 0.0)
        self.assertLessEqual(result["accuracy"], 1.0)

    def test_rope_scores_are_shift_invariant(self):
        head = PositionOnlyHead("rope", 8, 6, seed=3)
        scores = head.causal_scores(6)
        # 같은 delta = i - j의 점수가 모든 절대 위치에서 같다
        for delta in range(6):
            values = [scores[i][i - delta] for i in range(delta, 6)]
            for value in values[1:]:
                self.assertAlmostEqual(value, values[0], places=11)

    def test_sinusoidal_scores_are_not_shift_invariant(self):
        head = PositionOnlyHead("sinusoidal", 8, 6, seed=0)
        scores = head.causal_scores(6)
        # delta = 1의 점수 score(i, i-1)가 절대 위치 i에 따라 달라진다
        values = [scores[i][i - 1] for i in range(1, 6)]
        spread = max(values) - min(values)
        self.assertGreater(spread, 1e-3)

    def test_rope_head_with_trained_small_case(self):
        result = train_head("rope", d_model=4, train_length=4, offset=1, seed=0,
                            steps=120, learning_rate=0.1, eval_every=60)
        head = result["head"]
        history = result["history"]
        self.assertEqual([row["step"] for row in history], [0, 60, 120])
        self.assertLess(history[-1]["ce"], history[0]["ce"] * 0.1)
        self.assertEqual(history[-1]["accuracy"], 1.0)
        # 더 긴 길이에서도 같은 상대 오프셋을 본다
        evaluation = head.evaluate(8, 1)
        self.assertEqual(evaluation["accuracy"], 1.0)

    def test_train_head_history_steps_with_remainder(self):
        result = train_head("none", d_model=4, train_length=4, offset=1, seed=0,
                            steps=30, learning_rate=0.05, eval_every=20)
        self.assertEqual([row["step"] for row in result["history"]], [0, 20, 30])


class TestGradients(unittest.TestCase):
    def _numeric_check(self, scheme):
        d_model, length, offset = 4, 4, 1
        head = PositionOnlyHead(scheme, d_model, length, seed=5)
        head.zero_grad()
        result = head.loss_and_backward(length, offset)
        analytic_ce = result["ce"]
        self.assertAlmostEqual(analytic_ce, head.evaluate(length, offset)["ce"], places=12)

        leaves = []
        for values, grads in head.parameter_pairs():
            _collect_leaves(values, grads, leaves)
        self.assertGreater(len(leaves), 0)

        eps = 1e-6
        for values, idx, grads, gidx in leaves:
            original = values[idx]
            values[idx] = original + eps
            ce_plus = head.evaluate(length, offset)["ce"]
            values[idx] = original - eps
            ce_minus = head.evaluate(length, offset)["ce"]
            values[idx] = original
            numeric = (ce_plus - ce_minus) / (2.0 * eps)
            analytic = grads[gidx]
            self.assertLessEqual(
                abs(numeric - analytic),
                1e-6 + 1e-4 * max(abs(numeric), abs(analytic)),
                f"{scheme}: index {idx} numeric={numeric} analytic={analytic}",
            )

    def test_gradient_none(self):
        self._numeric_check("none")

    def test_gradient_learned_absolute(self):
        self._numeric_check("learned_absolute")

    def test_gradient_sinusoidal(self):
        self._numeric_check("sinusoidal")

    def test_gradient_sinusoidal_block(self):
        self._numeric_check("sinusoidal_block")

    def test_gradient_rope(self):
        self._numeric_check("rope")

    def test_zero_grad_and_gradient_norm(self):
        head = PositionOnlyHead("rope", 4, 4, seed=0)
        head.zero_grad()
        self.assertEqual(head.gradient_norm(), 0.0)
        head.loss_and_backward(4, 1)
        self.assertGreater(head.gradient_norm(), 0.0)
        head.zero_grad()
        self.assertEqual(head.gradient_norm(), 0.0)

    def test_loss_and_backward_does_not_change_parameters(self):
        head = PositionOnlyHead("rope", 4, 4, seed=0)
        before = [list(head.u), list(head.v)]
        head.zero_grad()
        head.loss_and_backward(4, 1)
        self.assertEqual([head.u, head.v], before)


class TestAdam(unittest.TestCase):
    def test_adam_validation(self):
        head = PositionOnlyHead("rope", 4, 4, seed=0)
        with self.assertRaises(ProbeError):
            Adam(head, learning_rate=0.0)
        with self.assertRaises(ProbeError):
            Adam(head, learning_rate=float("nan"))
        with self.assertRaises(ProbeError):
            Adam(head, beta1=1.0)
        with self.assertRaises(ProbeError):
            Adam(head, eps=0.0)

    def test_adam_step_decreases_loss(self):
        head = PositionOnlyHead("rope", 4, 4, seed=0)
        before = head.evaluate(4, 1)["ce"]
        optimizer = Adam(head, learning_rate=0.1)
        for _ in range(20):
            head.zero_grad()
            head.loss_and_backward(4, 1)
            optimizer.step()
        after = head.evaluate(4, 1)["ce"]
        self.assertLess(after, before)
        self.assertEqual(optimizer.step_count, 20)

    def test_adam_updates_nested_block_parameters(self):
        head = PositionOnlyHead("sinusoidal_block", 4, 4, seed=0)
        before = [list(row) for row in head.Wq]
        optimizer = Adam(head, learning_rate=0.05)
        head.zero_grad()
        head.loss_and_backward(4, 1)
        optimizer.step()
        self.assertNotEqual(head.Wq, before)

    def test_training_is_deterministic_for_same_seed(self):
        first = train_head("rope", d_model=4, train_length=4, offset=1, seed=2,
                           steps=40, learning_rate=0.05, eval_every=20)
        second = train_head("rope", d_model=4, train_length=4, offset=1, seed=2,
                            steps=40, learning_rate=0.05, eval_every=20)
        self.assertEqual(first["history"], second["history"])


class TestScoreKernel(unittest.TestCase):
    def test_kernel_rows_and_counts(self):
        head = PositionOnlyHead("rope", 4, 4, seed=0)
        kernel = score_kernel(head, 8, 2)
        self.assertEqual([row["delta"] for row in kernel], list(range(8)))
        self.assertEqual(kernel[0]["count"], 6)
        self.assertEqual(kernel[7]["count"], 1)
        for row in kernel:
            self.assertLessEqual(row["min"], row["mean"])
            self.assertLessEqual(row["mean"], row["max"])
            self.assertGreaterEqual(row["std"], 0.0)

    def test_rope_kernel_has_zero_spread(self):
        head = PositionOnlyHead("rope", 8, 5, seed=1)
        kernel = score_kernel(head, 12, 2)
        for row in kernel:
            self.assertLess(row["spread"], 1e-9, f"delta={row['delta']}")

    def test_sinusoidal_kernel_has_nonzero_spread(self):
        head = PositionOnlyHead("sinusoidal", 8, 5, seed=0)
        kernel = score_kernel(head, 12, 2)
        self.assertGreater(max(row["spread"] for row in kernel), 1e-3)

    def test_kernel_validation(self):
        head = PositionOnlyHead("rope", 4, 4, seed=0)
        with self.assertRaises(ProbeError):
            score_kernel(head, 4, 0)
        with self.assertRaises(ProbeError):
            score_kernel(head, 0, 1)


if __name__ == "__main__":
    unittest.main()
