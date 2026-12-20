"""Day 07 - 토큰 임베딩·LM Head·교차 엔트로피·MiniGPT·KV Cache 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day07 -q
    python3 -m unittest discover -s day07 -t . -v

검증하는 것
    1) TokenEmbedding: lookup, 같은 토큰 반복 시 기울기 합산, 잘못된 ID 예외
    2) LMHead: 순전파 손계산 일치, backward가 수치 미분과 일치
    3) cross_entropy_with_logits: 손실·dLogits 손계산과 수치 미분 일치
    4) MiniGPT: 모양·파라미터 수·causal 성질, 전체 backward 수치 미분 일치
    5) KVCache: append/length/reset/num_scalars, 잘못된 인자 예외
    6) KV Cache 한 토큰씩 forward_step이 전체 forward와 logits 1e-10 안에서 일치
    7) greedy_decode 캐시 있음/없음이 같은 토큰을 생성
"""

from __future__ import annotations

import math
import random
import unittest

try:  # 패키지로 import 될 때
    from . import decoder as dec
except ImportError:  # 폴더 안에서 단독 실행될 때
    import decoder as dec  # type: ignore[no-redef]


def _small_model(**overrides) -> dec.MiniGPT:
    config = dict(vocab_size=5, d_model=4, num_heads=2, d_ff=8, depth=1, activation="gelu", seed=0)
    config.update(overrides)
    return dec.MiniGPT(**config)  # type: ignore[arg-type]


def _model_loss(model: dec.MiniGPT, inputs, targets) -> float:
    logits = model.forward(inputs)
    loss, _ = dec.cross_entropy_with_logits(logits, targets)
    return loss


def _numeric_partial(fn, index_fn, set_fn, h: float = 1e-5) -> float:
    base = index_fn()
    plus = base + h
    minus = base - h
    set_fn(plus)
    f_plus = fn()
    set_fn(minus)
    f_minus = fn()
    set_fn(base)
    return (f_plus - f_minus) / (2.0 * h)


class TestTokenEmbedding(unittest.TestCase):
    def test_forward_lookup_and_backward_accumulates_repeats(self):
        emb = dec.TokenEmbedding(5, 3, seed=0)
        out = emb.forward([2, 0, 2])
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0], emb.weight[2])
        self.assertEqual(out[1], emb.weight[0])
        self.assertEqual(out[2], emb.weight[2])
        # forward는 복사본을 내야 원본이 바뀌지 않는다
        out[0][0] = 999.0
        self.assertNotEqual(emb.weight[2][0], 999.0)

        dX = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [10.0, 20.0, 30.0]]
        emb.backward(dX)
        self.assertEqual(emb.grad_weight[2], [11.0, 22.0, 33.0])  # 같은 토큰 두 위치 합산
        self.assertEqual(emb.grad_weight[0], [4.0, 5.0, 6.0])
        self.assertEqual(emb.grad_weight[1], [0.0, 0.0, 0.0])
        self.assertEqual(emb.num_parameters(), 15)
        self.assertEqual(emb.parameter_pairs()[0][0], emb.weight)

    def test_invalid_inputs_raise(self):
        emb = dec.TokenEmbedding(5, 3, seed=0)
        with self.assertRaises(dec.DecoderError):
            emb.forward([])
        with self.assertRaises(dec.DecoderError):
            emb.forward([5])
        with self.assertRaises(dec.DecoderError):
            emb.forward([-1])
        with self.assertRaises(dec.DecoderError):
            emb.forward([1.0])  # type: ignore[list-item]
        with self.assertRaises(dec.DecoderError):
            emb.backward([[0.0, 0.0, 0.0]])  # forward 전
        emb.forward([1, 2])
        with self.assertRaises(dec.DecoderError):
            emb.backward([[0.0, 0.0, 0.0]])  # 행 수 불일치
        with self.assertRaises(dec.DecoderError):
            dec.TokenEmbedding(0, 3)


class TestLMHead(unittest.TestCase):
    def test_forward_matches_hand_calculation(self):
        head = dec.LMHead(2, 3, bias=True, seed=7)
        head.W = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        head.b = [0.5, -0.5, 1.0]
        hidden = [[2.0, 1.0], [0.0, 1.0]]
        logits = head.forward(hidden)
        self.assertEqual(logits[0], [2 * 1 + 1 * 4 + 0.5, 2 * 2 + 1 * 5 - 0.5, 2 * 3 + 1 * 6 + 1.0])
        self.assertEqual(logits[1], [4.5, 4.5, 7.0])

    def test_backward_matches_numeric_gradient(self):
        rng = random.Random(3)
        head = dec.LMHead(3, 4, bias=True, seed=2)
        hidden = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(2)]
        dLogits = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(2)]
        head.forward(hidden)
        dHidden = head.backward(dLogits)

        def scalar_from_logits(logits):
            return sum(logits[i][j] * dLogits[i][j] for i in range(2) for j in range(4))

        for i in range(2):
            for j in range(3):
                analytic = dHidden[i][j]
                # dHidden[i][j] = dL/dhidden[i][j] -> hidden을 흔들어 확인
                base = hidden[i][j]
                hidden[i][j] = base + 1e-5
                f_plus = scalar_from_logits(head.forward(hidden))
                hidden[i][j] = base - 1e-5
                f_minus = scalar_from_logits(head.forward(hidden))
                hidden[i][j] = base
                numeric = (f_plus - f_minus) / 2e-5
                self.assertAlmostEqual(analytic, numeric, places=5)
        # 파라미터 기울기도 확인
        head.forward(hidden)
        head.backward(dLogits)
        base_w = head.W[1][2]
        head.W[1][2] = base_w + 1e-5
        f_plus = scalar_from_logits(head.forward(hidden))
        head.W[1][2] = base_w - 1e-5
        f_minus = scalar_from_logits(head.forward(hidden))
        head.W[1][2] = base_w
        self.assertAlmostEqual(head.grad_W[1][2], (f_plus - f_minus) / 2e-5, places=5)
        base_b = head.b[2]
        head.b[2] = base_b + 1e-5
        f_plus = scalar_from_logits(head.forward(hidden))
        head.b[2] = base_b - 1e-5
        f_minus = scalar_from_logits(head.forward(hidden))
        head.b[2] = base_b
        self.assertAlmostEqual(head.grad_b[2], (f_plus - f_minus) / 2e-5, places=5)

    def test_no_bias_and_invalid(self):
        head = dec.LMHead(2, 3, bias=False, seed=0)
        logits = head.forward([[1.0, 2.0]])
        self.assertEqual(len(logits[0]), 3)
        self.assertIsNone(head.b)
        with self.assertRaises(dec.DecoderError):
            head.forward([[1.0, 2.0, 3.0]])  # 차원 불일치
        with self.assertRaises(dec.DecoderError):
            dec.LMHead(2, 3, bias=False, seed=0).backward([[0.0, 0.0, 0.0]])  # forward 전


class TestCrossEntropy(unittest.TestCase):
    def test_known_values(self):
        logits = [[0.0, 0.0], [1.0, 0.0]]
        targets = [0, 1]
        loss, dLogits = dec.cross_entropy_with_logits(logits, targets)
        # 첫 행 ln2, 둘째 행 -log(softmax([1,0])[1]) = ln(1+e) - 0 = ln(1+e)? softmax[1] = 1/(1+e)
        expected = 0.5 * (math.log(2.0) + math.log(1.0 + math.e))
        self.assertAlmostEqual(loss, expected, places=12)
        # dLogits = (softmax - onehot)/n
        p0 = 0.5
        self.assertAlmostEqual(dLogits[0][0], (p0 - 1.0) / 2.0, places=12)
        self.assertAlmostEqual(dLogits[0][1], p0 / 2.0, places=12)
        q0 = math.e / (1.0 + math.e)
        q1 = 1.0 / (1.0 + math.e)
        self.assertAlmostEqual(dLogits[1][0], q0 / 2.0, places=12)
        self.assertAlmostEqual(dLogits[1][1], (q1 - 1.0) / 2.0, places=12)

    def test_gradient_matches_numeric(self):
        logits = [[0.3, -0.2, 1.1], [0.5, 0.0, -0.4]]
        targets = [2, 0]
        _, dLogits = dec.cross_entropy_with_logits(logits, targets)

        def loss_of(rows):
            value, _ = dec.cross_entropy_with_logits(rows, targets)
            return value

        for i in range(2):
            for j in range(3):
                h = 1e-6
                plus = [row[:] for row in logits]
                minus = [row[:] for row in logits]
                plus[i][j] += h
                minus[i][j] -= h
                numeric = (loss_of(plus) - loss_of(minus)) / (2 * h)
                self.assertAlmostEqual(dLogits[i][j], numeric, places=6)

    def test_invalid(self):
        with self.assertRaises(dec.DecoderError):
            dec.cross_entropy_with_logits([], [])
        with self.assertRaises(dec.DecoderError):
            dec.cross_entropy_with_logits([[0.0, 1.0]], [1, 0])  # 길이 불일치
        with self.assertRaises(dec.DecoderError):
            dec.cross_entropy_with_logits([[0.0, 1.0]], [2])  # 범위 밖
        with self.assertRaises(dec.DecoderError):
            dec.cross_entropy_with_logits([[0.0, 1.0]], [True])  # bool 불가


class TestMiniGPT(unittest.TestCase):
    def test_shapes_parameter_count_and_describe(self):
        model = _small_model()
        logits = model.forward([0, 1, 2, 3])
        self.assertEqual(len(logits), 4)
        self.assertEqual(len(logits[0]), 5)
        expected = 5 * 4 + model.stack.num_parameters() + (4 * 5 + 5)
        self.assertEqual(model.num_parameters(), expected)
        self.assertEqual(model.num_parameters(), sum(len(r) for r in model.embed.weight) + 4 * 5 + 5 + model.stack.num_parameters())
        desc = model.describe()
        self.assertEqual(desc["vocab_size"], 5)
        self.assertEqual(desc["causal"], True)
        self.assertEqual(desc["norm"], "pre")
        self.assertEqual(desc["num_parameters"], expected)
        self.assertTrue(desc["embedding_parameters"] > 0)
        self.assertTrue(desc["stack_parameters"] > 0)
        self.assertTrue(desc["head_parameters"] > 0)

    def test_odd_d_model_raises(self):
        with self.assertRaises(dec.DecoderError):
            dec.MiniGPT(5, 5, 1, 8, 1, seed=0)

    def test_invalid_tokens_raise(self):
        model = _small_model()
        for bad in ([], [5], [-1], [1.5], [True]):
            with self.assertRaises(dec.DecoderError):
                model.forward(bad)  # type: ignore[arg-type]

    def test_causal_no_future_leak(self):
        model = _small_model(depth=2, seed=3)
        base = [0, 1, 2, 3]
        logits_base = model.forward(base)
        changed = [0, 1, 2, 4]
        logits_changed = model.forward(changed)
        for position in range(3):
            for a, b in zip(logits_base[position], logits_changed[position]):
                self.assertEqual(a, b)  # 앞 위치는 미래 토큰 변화에 정확히 불변
        # 마지막 위치는 달라져야 한다
        self.assertNotEqual(logits_base[3], logits_changed[3])

    def test_full_backward_matches_numeric_gradient(self):
        model = _small_model(depth=2, seed=1)
        inputs = [0, 2, 1, 3]
        targets = [2, 1, 3, 0]
        model.zero_grad()
        loss = model.forward_loss(inputs, targets)
        self.assertTrue(math.isfinite(loss))
        self.assertGreater(model.gradient_norm(), 0.0)

        def loss_fn():
            return _model_loss(model, inputs, targets)

        checks = 0
        # 임베딩: 여러 번 나오는 토큰이 아닌 것 포함
        for token, dim in ((0, 0), (2, 3), (1, 1)):
            base = model.embed.weight[token][dim]

            def setter(value, token=token, dim=dim):
                model.embed.weight[token][dim] = value

            numeric = _numeric_partial(loss_fn, lambda token=token, dim=dim: base, setter)
            self.assertAlmostEqual(model.embed.grad_weight[token][dim], numeric, places=5)
            checks += 1
        # LM Head W, b
        for row, col in ((0, 0), (2, 3)):
            base = model.head.W[row][col]

            def setter(value, row=row, col=col):
                model.head.W[row][col] = value

            numeric = _numeric_partial(loss_fn, lambda row=row, col=col: base, setter)
            self.assertAlmostEqual(model.head.grad_W[row][col], numeric, places=5)
            checks += 1
        base = model.head.b[1]

        def setter_b(value):
            model.head.b[1] = value

        numeric = _numeric_partial(loss_fn, lambda: base, setter_b)
        self.assertAlmostEqual(model.head.grad_b[1], numeric, places=5)
        checks += 1
        # 블록 내부 파라미터 하나씩 (어텐션 투영, FFN, LayerNorm)
        block = model.stack.blocks[0]
        block_targets = [
            (block.attn.W_q, block.attn.grad_W_q, 0, 0),
            (block.ffn.W1, block.ffn.grad_W1, 1, 2),
            (block.ln1.gamma, block.ln1.grad_gamma, 0),
        ]
        for values, grads, *indices in block_targets:
            if len(indices) == 2:
                r, c = indices
                base = values[r][c]

                def setter(value, values=values, r=r, c=c):
                    values[r][c] = value

                numeric = _numeric_partial(loss_fn, lambda values=values, r=r, c=c: base, setter)
                self.assertAlmostEqual(grads[r][c], numeric, places=5)
            else:
                i = indices[0]
                base = values[i]

                def setter(value, values=values, i=i):
                    values[i] = value

                numeric = _numeric_partial(loss_fn, lambda values=values, i=i: base, setter)
                self.assertAlmostEqual(grads[i], numeric, places=5)
            checks += 1
        self.assertEqual(checks, 9)

    def test_zero_grad_and_backward_before_forward(self):
        model = _small_model()
        with self.assertRaises(dec.DecoderError):
            model.backward([[0.0] * 5])
        model.forward_loss([0, 1], [1, 2])
        self.assertGreater(model.gradient_norm(), 0.0)
        model.zero_grad()
        self.assertEqual(model.gradient_norm(), 0.0)


class TestKVCache(unittest.TestCase):
    def test_append_length_scalars_reset(self):
        cache = dec.KVCache(num_layers=2, num_heads=3)
        self.assertEqual(cache.length(), 0)
        self.assertEqual(cache.num_scalars(), 0)
        cache.append(0, 1, [1.0, 2.0], [3.0, 4.0])
        cache.append(0, 1, [5.0, 6.0], [7.0, 8.0])
        cache.append(1, 2, [9.0, 10.0], [11.0, 12.0])
        self.assertEqual(cache.length(0, 1), 2)
        self.assertEqual(cache.length(1, 2), 1)
        self.assertEqual(cache.num_scalars(), 2 * 4 + 2 * 2)  # K,V 각각: 2행*2열*2 + 1행*2열*2
        desc = cache.describe()
        self.assertEqual(desc["num_layers"], 2)
        self.assertEqual(desc["num_heads"], 3)
        self.assertEqual(desc["num_scalars"], cache.num_scalars())
        cache.reset()
        self.assertEqual(cache.length(0, 1), 0)
        self.assertEqual(cache.num_scalars(), 0)

    def test_invalid(self):
        with self.assertRaises(dec.DecoderError):
            dec.KVCache(0, 1)
        cache = dec.KVCache(2, 2)
        with self.assertRaises(dec.DecoderError):
            cache.append(2, 0, [1.0], [1.0])
        with self.assertRaises(dec.DecoderError):
            cache.append(0, -1, [1.0], [1.0])
        with self.assertRaises(dec.DecoderError):
            cache.append(0, 0, [1.0, 2.0], [1.0])
        with self.assertRaises(dec.DecoderError):
            cache.length(0, 2)


class TestKVEquivalence(unittest.TestCase):
    def setUp(self):
        self.model = dec.MiniGPT(vocab_size=6, d_model=4, num_heads=2, d_ff=8, depth=2, seed=5)
        self.prompt = [0, 3, 1, 4]

    def test_forward_step_matches_full_forward(self):
        full_logits = self.model.forward(self.prompt)
        cache = dec.KVCache(self.model.depth, self.model.num_heads)
        max_diff = 0.0
        for position, token in enumerate(self.prompt):
            step_logits = self.model.forward_step(token, cache)
            for a, b in zip(step_logits, full_logits[position]):
                max_diff = max(max_diff, abs(a - b))
        self.assertLess(max_diff, 1e-10)
        # 캐시 길이와 스칼라 수
        d_k = self.model.d_model // self.model.num_heads
        self.assertEqual(cache.length(0, 0), len(self.prompt))
        self.assertEqual(cache.num_scalars(), self.model.depth * 2 * self.model.num_heads * d_k * len(self.prompt))

        # 이어서 새 토큰 두 개를 캐시와 전체 forward로 비교
        extended = list(self.prompt)
        logits = None
        for token in (2, 5):
            logits = self.model.forward_step(token, cache)
            extended.append(token)
            full_next = self.model.forward(extended)[-1]
            for a, b in zip(logits, full_next):
                max_diff = max(max_diff, abs(a - b))
        self.assertLess(max_diff, 1e-10)

    def test_forward_step_invalid(self):
        cache = dec.KVCache(self.model.depth, self.model.num_heads)
        with self.assertRaises(dec.DecoderError):
            self.model.forward_step(6, cache)  # 어휘 밖
        with self.assertRaises(dec.DecoderError):
            self.model.forward_step(True, cache)  # type: ignore[arg-type]
        with self.assertRaises(dec.DecoderError):
            self.model.forward_step(0, "not a cache")  # type: ignore[arg-type]
        wrong_cache = dec.KVCache(self.model.depth, self.model.num_heads + 1)
        with self.assertRaises(dec.DecoderError):
            self.model.forward_step(0, wrong_cache)
        # 층별 길이가 어긋난 캐시는 거부
        self.model.forward_step(0, cache)
        cache2 = dec.KVCache(self.model.depth, self.model.num_heads)
        cache2.append(0, 0, [0.0, 0.0], [0.0, 0.0])
        cache2.append(1, 0, [0.0, 0.0], [0.0, 0.0])
        with self.assertRaises(dec.DecoderError):
            self.model.forward_step(1, cache2)

    def test_greedy_decode_matches_between_paths(self):
        cached = dec.greedy_decode(self.model, self.prompt, max_new_tokens=6, use_cache=True)
        recomputed = dec.greedy_decode(self.model, self.prompt, max_new_tokens=6, use_cache=False)
        self.assertEqual(cached, recomputed)
        self.assertEqual(len(cached), len(self.prompt) + 6)
        # 0개 생성은 프롬프트 그대로
        self.assertEqual(dec.greedy_decode(self.model, self.prompt, 0, use_cache=True), self.prompt)
        # 직접 전체 forward 탐욕과도 일치
        manual = list(self.prompt)
        for _ in range(6):
            logits = self.model.forward(manual)[-1]
            manual.append(dec.argmax_row(logits))
        self.assertEqual(cached, manual)
        with self.assertRaises(dec.DecoderError):
            dec.greedy_decode(self.model, self.prompt, -1)


if __name__ == "__main__":
    unittest.main()
