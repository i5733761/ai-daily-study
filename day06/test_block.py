"""Day 06 - TransformerBlock과 TransformerStack 단위 테스트.

검증하는 것
    1) 파라미터 수(블록 600개: 어텐션 288 + FFN 280 + LN 32, Pre-LN 스택 depth 3은 마지막 LN 포함 1816개)
    2) Post-LN 블록 출력은 토큰마다 평균 0·분산 1로 정규화
    3) 잔차 연결: 어텐션·FFN 가중치를 0으로 두면 Pre-LN 블록은 y = x (항등), 잔차를 끄면 0
    4) backward가 수치 미분과 일치 (Pre/Post × 잔차 유무 × causal 유무)
    5) TransformerStack의 층별 기울기 기록, causal 마스크의 미래 누수 0
"""

from __future__ import annotations

import copy
import math
import random
import unittest

try:  # 패키지로 import 될 때
    from . import transformer as tr
except ImportError:  # 폴더 안에서 단독 실행될 때
    import transformer as tr  # type: ignore[no-redef]


def _random_matrix(rng, rows, cols):
    return [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def _loss(model, X, dOut):
    out = model.forward(X)
    return sum(a * b for row_a, row_b in zip(out, dOut) for a, b in zip(row_a, row_b))


def _param_slots(pairs):
    for pair_index, (values, _) in enumerate(pairs):
        if values and isinstance(values[0], list):
            for r in range(len(values)):
                for c in range(len(values[r])):
                    yield pair_index, r, c
        else:
            for i in range(len(values)):
                yield pair_index, i, None


def _get_slot(values, r, c):
    return values[r][c] if c is not None else values[r]


def _set_slot(values, r, c, value):
    if c is not None:
        values[r][c] = value
    else:
        values[r] = value


def _assert_gradients_match(testcase, model, X, dOut, h=1e-6, stride=1):
    """모델의 dX와 파라미터 기울기를 중심차분과 비교한다."""
    model.forward(X)
    dX = model.backward(dOut)
    pairs = model.parameter_pairs()
    analytic = [copy.deepcopy(grads) for _, grads in pairs]

    def loss():
        return _loss(model, X, dOut)

    # dX 수치 미분
    for i in range(len(X)):
        for j in range(len(X[i])):
            original = X[i][j]
            X[i][j] = original + h
            plus = loss()
            X[i][j] = original - h
            minus = loss()
            X[i][j] = original
            numeric = (plus - minus) / (2.0 * h)
            testcase.assertAlmostEqual(dX[i][j], numeric, places=4)

    # 파라미터 수치 미분 (stride로 솎아 볼 수 있다)
    slots = list(_param_slots(pairs))
    for index, (pair_index, r, c) in enumerate(slots):
        if index % stride != 0:
            continue
        values = pairs[pair_index][0]
        original = _get_slot(values, r, c)
        _set_slot(values, r, c, original + h)
        plus = loss()
        _set_slot(values, r, c, original - h)
        minus = loss()
        _set_slot(values, r, c, original)
        numeric = (plus - minus) / (2.0 * h)
        analytic_value = _get_slot(analytic[pair_index], r, c)
        testcase.assertAlmostEqual(analytic_value, numeric, places=4)


def _zero_sublayers(block):
    """어텐션·FFN의 가중치와 bias를 모두 0으로 만든다(잔차 항등 경로 확인용)."""
    for matrix in (block.attn.W_q, block.attn.W_k, block.attn.W_v, block.attn.W_o):
        for row in matrix:
            for i in range(len(row)):
                row[i] = 0.0
    for vector in (block.attn.b_q, block.attn.b_k, block.attn.b_v, block.attn.b_o):
        if vector is not None:
            for i in range(len(vector)):
                vector[i] = 0.0
    for matrix in (block.ffn.W1, block.ffn.W2):
        for row in matrix:
            for i in range(len(row)):
                row[i] = 0.0
    for vector in (block.ffn.b1, block.ffn.b2):
        if vector is not None:
            for i in range(len(vector)):
                vector[i] = 0.0


class TestBlockInit(unittest.TestCase):
    def test_parameter_counts(self):
        block = tr.TransformerBlock(8, 2, 16, activation="gelu", norm="pre", seed=0)
        describe = block.describe()
        self.assertEqual(describe["attention_parameters"], 4 * 8 * 8 + 4 * 8)  # 288
        self.assertEqual(describe["ffn_parameters"], 2 * 8 * 16 + 16 + 8)  # 280
        self.assertEqual(describe["layernorm_parameters"], 2 * 2 * 8)  # 32
        self.assertEqual(block.num_parameters(), 600)
        self.assertEqual(describe["norm"], "pre")
        self.assertTrue(describe["residual"])

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):  # d_model이 head 수로 나누어떨어지지 않음
            tr.TransformerBlock(7, 2, 16)
        for kwargs in (
            {"norm": "middle"},
            {"activation": "swish"},
            {"residual": "yes"},
            {"causal": 1},
            {"bias": 0},
            {"eps": -1e-5},
        ):
            with self.assertRaises(tr.TransformerError):
                tr.TransformerBlock(8, 2, 16, **kwargs)  # type: ignore[arg-type]
        with self.assertRaises(tr.TransformerError):
            tr.TransformerBlock(8, 2, 0)


class TestBlockForward(unittest.TestCase):
    def test_shapes_and_pre_post_differ(self):
        rng = random.Random(0)
        X = _random_matrix(rng, 4, 8)
        pre = tr.TransformerBlock(8, 2, 16, activation="gelu", norm="pre", causal=True, seed=3)
        post = tr.TransformerBlock(8, 2, 16, activation="gelu", norm="post", causal=True, seed=3)
        out_pre = pre.forward(X)
        out_post = post.forward(X)
        self.assertEqual(len(out_pre), 4)
        self.assertEqual(len(out_pre[0]), 8)
        self.assertEqual(len(out_post), 4)
        difference = max(abs(a - b) for r1, r2 in zip(out_pre, out_post) for a, b in zip(r1, r2))
        self.assertGreater(difference, 1e-3)

    def test_post_ln_output_is_normalized_per_token(self):
        rng = random.Random(1)
        X = _random_matrix(rng, 3, 8)
        post = tr.TransformerBlock(8, 2, 16, activation="gelu", norm="post", causal=False, seed=2)
        out = post.forward(X)
        for row in out:
            mu = sum(row) / len(row)
            var = sum((v - mu) ** 2 for v in row) / len(row)
            self.assertAlmostEqual(mu, 0.0, places=7)
            self.assertAlmostEqual(var, 1.0, places=3)  # eps=1e-5 때문에 1보다 아주 조금 작다
            self.assertLess(var, 1.0)
            self.assertGreater(var, 0.999)

    def test_residual_identity_when_sublayers_are_zero(self):
        rng = random.Random(2)
        X = _random_matrix(rng, 3, 8)

        pre = tr.TransformerBlock(8, 2, 16, norm="pre", residual=True, seed=0)
        _zero_sublayers(pre)
        out = pre.forward(X)
        self.assertEqual(out, X)  # y = x + 0

        pre_no_res = tr.TransformerBlock(8, 2, 16, norm="pre", residual=False, seed=0)
        _zero_sublayers(pre_no_res)
        out_no_res = pre_no_res.forward(X)
        self.assertTrue(all(v == 0.0 for row in out_no_res for v in row))

        post = tr.TransformerBlock(8, 2, 16, norm="post", residual=True, seed=0)
        _zero_sublayers(post)
        out_post = post.forward(X)
        # Post-LN: y = LN2(h + FFN(h)), h = LN1(x + Attention(x)) = LN1(x)
        #          FFN(h) = 0이므로 y = LN2(LN1(x))
        expected = tr.LayerNorm(8).forward(tr.LayerNorm(8).forward(X))
        for r1, r2 in zip(out_post, expected):
            for a, b in zip(r1, r2):
                self.assertAlmostEqual(a, b, places=12)

        post_no_res = tr.TransformerBlock(8, 2, 16, norm="post", residual=False, seed=0)
        _zero_sublayers(post_no_res)
        out_post_no_res = post_no_res.forward(X)
        self.assertTrue(all(v == 0.0 for row in out_post_no_res for v in row))


class TestBlockBackward(unittest.TestCase):
    def _check(self, norm, residual, causal):
        rng = random.Random(7)
        X = _random_matrix(rng, 3, 4)
        dOut = _random_matrix(rng, 3, 4)
        block = tr.TransformerBlock(
            4, 2, 6, activation="gelu", norm=norm, causal=causal, residual=residual, seed=4
        )
        _assert_gradients_match(self, block, X, dOut, stride=2)
        self.assertGreater(block.gradient_norm(), 0.0)

    def test_pre_residual_causal(self):
        self._check("pre", True, True)

    def test_pre_residual_no_causal(self):
        self._check("pre", True, False)

    def test_pre_no_residual(self):
        self._check("pre", False, False)

    def test_post_residual_causal(self):
        self._check("post", True, True)

    def test_post_no_residual(self):
        self._check("post", False, False)

    def test_activation_variants(self):
        rng = random.Random(8)
        X = _random_matrix(rng, 3, 4)
        dOut = _random_matrix(rng, 3, 4)
        for activation in ("relu", "gelu_tanh", "tanh"):
            block = tr.TransformerBlock(
                4, 2, 6, activation=activation, norm="pre", causal=False, seed=1
            )
            _assert_gradients_match(self, block, X, dOut, stride=4)

    def test_backward_before_forward_raises(self):
        block = tr.TransformerBlock(4, 2, 6, seed=0)
        with self.assertRaises(tr.TransformerError):
            block.backward([[0.0] * 4])


class TestStack(unittest.TestCase):
    def test_parameter_counts_and_final_norm(self):
        rng = random.Random(0)
        X = _random_matrix(rng, 4, 8)
        pre = tr.TransformerStack(3, 8, 2, 16, norm="pre", seed=0)
        post = tr.TransformerStack(3, 8, 2, 16, norm="post", seed=0)
        self.assertEqual(pre.num_parameters(), 3 * 600 + 16)  # 1816
        self.assertEqual(post.num_parameters(), 3 * 600)  # 1800
        self.assertIsNotNone(pre.final_norm)
        self.assertIsNone(post.final_norm)
        self.assertEqual(pre.describe()["depth"], 3)
        self.assertTrue(pre.describe()["final_norm"])
        self.assertFalse(post.describe()["final_norm"])

        # Pre-LN 스택은 마지막 LayerNorm 덕분에 출력이 토큰마다 정규화된다
        out = pre.forward(X)
        for row in out:
            mu = sum(row) / len(row)
            self.assertAlmostEqual(mu, 0.0, places=7)

        no_final = tr.TransformerStack(3, 8, 2, 16, norm="pre", seed=0, final_norm=False)
        self.assertIsNone(no_final.final_norm)
        self.assertEqual(no_final.num_parameters(), 3 * 600)

    def test_bad_arguments(self):
        with self.assertRaises(tr.TransformerError):
            tr.TransformerStack(0, 8, 2, 16)
        with self.assertRaises(tr.TransformerError):
            tr.TransformerStack(2, 8, 2, 16, norm="bad")
        with self.assertRaises(tr.TransformerError):
            tr.TransformerStack(2, 8, 2, 16, final_norm="yes")  # type: ignore[arg-type]

    def test_gradient_records_per_block(self):
        rng = random.Random(1)
        X = _random_matrix(rng, 4, 8)
        dOut = _random_matrix(rng, 4, 8)
        stack = tr.TransformerStack(4, 8, 2, 16, norm="pre", causal=True, seed=0)
        stack.forward(X)
        dX = stack.backward(dOut)
        out_grads = stack.last_block_output_grads
        self.assertIsNotNone(out_grads)
        self.assertEqual(len(out_grads), 4)
        self.assertTrue(all(value > 0.0 for value in out_grads))
        param_grads = stack.last_block_parameter_grad_norms()
        self.assertEqual(len(param_grads), 4)
        self.assertTrue(all(value > 0.0 for value in param_grads))
        self.assertEqual(len(dX), 4)
        self.assertGreater(stack.gradient_norm(), 0.0)
        stack.zero_grad()
        self.assertEqual(stack.gradient_norm(), 0.0)

    def test_stack_backward_matches_numeric(self):
        rng = random.Random(2)
        X = _random_matrix(rng, 3, 4)
        dOut = _random_matrix(rng, 3, 4)
        for norm, residual in (("pre", True), ("post", True), ("pre", False)):
            stack = tr.TransformerStack(
                2, 4, 2, 6, activation="gelu", norm=norm, causal=False,
                residual=residual, seed=5,
            )
            _assert_gradients_match(self, stack, X, dOut, stride=5)

    def test_causal_blocks_future_tokens(self):
        rng = random.Random(3)
        X = _random_matrix(rng, 4, 8)
        for causal in (True, False):
            stack = tr.TransformerStack(2, 8, 2, 16, norm="pre", causal=causal, seed=1)
            base = stack.forward(X)
            perturbed = [row[:] for row in X]
            # 모든 특징에 같은 값을 더하면 LayerNorm이 평균을 빼 버려 입력이 그대로다.
            # 그래서 특징마다 +1/-1을 번갈아 더해 토큰 내용을 실제로 바꾼다.
            perturbed[-1] = [v + (1.0 if t % 2 == 0 else -1.0) for t, v in enumerate(perturbed[-1])]
            changed = stack.forward(perturbed)
            past_diff = max(
                abs(changed[i][t] - base[i][t]) for i in range(3) for t in range(8)
            )
            if causal:
                self.assertEqual(past_diff, 0.0)  # 미래 토큰 변동이 과거로 새지 않는다
            else:
                self.assertGreater(past_diff, 1e-3)

    def test_input_validation(self):
        stack = tr.TransformerStack(2, 8, 2, 16, seed=0)
        with self.assertRaises(ValueError):
            stack.forward([[1.0, 2.0], [3.0, 4.0]])  # d_model=8이 아님
        with self.assertRaises(ValueError):
            stack.backward([[0.0] * 8 for _ in range(2)])  # forward 전


if __name__ == "__main__":
    unittest.main()
