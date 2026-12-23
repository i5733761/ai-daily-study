"""Day 10 - KV Cache·decode_step·비용 공식 단위 테스트.

    python3 -m pytest day10 -q
    python3 -m unittest discover -s day10 -t . -v
"""

from __future__ import annotations

import math
import os
import random
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from .gqa import (
        GQAError,
        GQAKVCache,
        GroupedQueryAttention,
        kv_cache_bytes,
        kv_cache_scalars,
        kv_projection_scalars,
        kv_read_scalars,
        score_scalars,
    )
except ImportError:  # 폴더 안에서 단독 실행될 때
    from gqa import (  # type: ignore[no-redef]
        GQAError,
        GQAKVCache,
        GroupedQueryAttention,
        kv_cache_bytes,
        kv_cache_scalars,
        kv_projection_scalars,
        kv_read_scalars,
        score_scalars,
    )


def random_matrix(rng: random.Random, rows: int, cols: int) -> list[list[float]]:
    return [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def max_abs_diff(a, b) -> float:
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


class TestCostFormulas(unittest.TestCase):
    def test_kv_cache_scalars(self):
        # 2(K,V) * B * L * G * T * d_k
        self.assertEqual(kv_cache_scalars(8, 1, 2, 2), 2 * 1 * 2 * 8 * 2)
        self.assertEqual(kv_cache_scalars(8, 1, 2, 2, batch_size=3), 3 * 64)
        self.assertEqual(kv_cache_scalars(0, 4, 8, 128), 0)

    def test_kv_cache_bytes(self):
        self.assertEqual(kv_cache_bytes(8, 1, 2, 2, dtype_bytes=2), 128)
        self.assertEqual(kv_cache_bytes(8, 1, 2, 2, dtype_bytes=4), 256)
        self.assertEqual(kv_cache_bytes(4096, 32, 32, 128, dtype_bytes=2), 2 * 1024 ** 3)
        self.assertEqual(kv_cache_bytes(4096, 32, 8, 128, dtype_bytes=2), 512 * 1024 ** 2)

    def test_kv_read_scalars_ratio(self):
        mha = kv_read_scalars(4096, 32, 128)
        gqa = kv_read_scalars(4096, 8, 128)
        mqa = kv_read_scalars(4096, 1, 128)
        self.assertEqual(mha, 2 * 32 * 4096 * 128)
        self.assertEqual(mha / gqa, 4.0)
        self.assertEqual(mha / mqa, 32.0)

    def test_score_scalars_independent_of_kv_heads(self):
        # score_scalars는 num_kv_heads를 받지 않는다(H에만 비례).
        s = score_scalars(4096, 32, 128)
        self.assertEqual(s, 2 * 32 * 4096 * 128)
        self.assertEqual(score_scalars(0, 32, 128), 0)

    def test_kv_projection_scalars(self):
        self.assertEqual(kv_projection_scalars(4096, 32, 128), 2 * 4096 * 32 * 128)
        self.assertEqual(
            kv_projection_scalars(4096, 8, 128) * 4, kv_projection_scalars(4096, 32, 128)
        )
        self.assertEqual(kv_projection_scalars(4096, 1, 128), 2 * 4096 * 128)

    def test_formula_errors(self):
        with self.assertRaises(GQAError):
            kv_cache_scalars(-1, 1, 1, 1)
        with self.assertRaises(GQAError):
            kv_cache_scalars(1, 0, 1, 1)
        with self.assertRaises(GQAError):
            kv_cache_bytes(1, 1, 1, 1, dtype_bytes=0)
        with self.assertRaises(GQAError):
            kv_read_scalars(1, 1, 1, batch_size=0)


class TestGQAKVCache(unittest.TestCase):
    def test_append_length_scalars_bytes(self):
        cache = GQAKVCache(2, 3, 4)
        self.assertEqual(cache.num_scalars(), 0)
        self.assertEqual(cache.length(1, 2), 0)
        cache.append(0, 1, [1.0, 2.0, 3.0, 4.0], [0.5, 0.5, 0.5, 0.5])
        cache.append(0, 1, [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
        cache.append(1, 2, [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(cache.length(0, 1), 2)
        self.assertEqual(cache.length(1, 2), 1)
        self.assertEqual(cache.num_scalars(), (2 + 1) * 2 * 4)
        self.assertEqual(cache.num_bytes(2), cache.num_scalars() * 2)

    def test_reset_and_describe(self):
        cache = GQAKVCache(1, 2, 2)
        cache.append(0, 0, [1.0, 2.0], [3.0, 4.0])
        desc = cache.describe()
        self.assertEqual(desc["num_layers"], 1)
        self.assertEqual(desc["num_kv_heads"], 2)
        self.assertEqual(desc["length"], 1)
        self.assertEqual(desc["num_scalars"], 4)
        cache.reset()
        self.assertEqual(cache.num_scalars(), 0)
        self.assertEqual(cache.length(0, 0), 0)

    def test_errors(self):
        cache = GQAKVCache(1, 2, 2)
        with self.assertRaises(GQAError):
            cache.append(1, 0, [1.0, 0.0], [1.0, 0.0])
        with self.assertRaises(GQAError):
            cache.append(0, 2, [1.0, 0.0], [1.0, 0.0])
        with self.assertRaises(GQAError):
            cache.append(0, 0, [1.0], [1.0, 0.0])
        with self.assertRaises(GQAError):
            GQAKVCache(0, 1, 1)
        with self.assertRaises(GQAError):
            cache.length(0, 5)

    def test_cache_size_matches_formula_after_decode(self):
        rng = random.Random(0)
        d_model, num_heads, seq_len = 16, 4, 5
        X = random_matrix(rng, seq_len, d_model)
        for kv in (4, 2, 1):
            model = GroupedQueryAttention(d_model, num_heads, kv, causal=True, seed=1)
            cache = GQAKVCache(1, kv, model.d_k)
            for row in X:
                model.decode_step(row, cache)
            expected = kv_cache_scalars(seq_len, 1, kv, model.d_k)
            self.assertEqual(cache.num_scalars(), expected)
            self.assertEqual(cache.num_scalars() / kv_cache_scalars(seq_len, 1, 4, model.d_k), kv / 4)


class TestDecodeStep(unittest.TestCase):
    def test_decode_step_matches_causal_forward(self):
        rng = random.Random(2)
        X = random_matrix(rng, 5, 16)
        for kv in (4, 2, 1):
            model = GroupedQueryAttention(16, 4, kv, causal=True, seed=3)
            out, _ = model.forward(X)
            cache = GQAKVCache(1, kv, model.d_k)
            decoded = [model.decode_step(row, cache) for row in X]
            self.assertLess(max_abs_diff(decoded, out), 1e-14)
            self.assertEqual(cache.length(0, 0), 5)

    def test_decode_step_with_multilayer_cache_layout(self):
        # 층 2개 캐시의 1번 층에만 쌓아도 독립적으로 동작한다.
        rng = random.Random(4)
        X = random_matrix(rng, 3, 8)
        model = GroupedQueryAttention(8, 2, 1, causal=True, seed=5)
        out, _ = model.forward(X)
        cache = GQAKVCache(2, 1, model.d_k)
        decoded = [model.decode_step(row, cache, layer=1) for row in X]
        self.assertEqual(cache.length(1, 0), 3)
        self.assertEqual(cache.length(0, 0), 0)
        self.assertLess(max_abs_diff(decoded, out), 1e-14)

    def test_decode_step_errors(self):
        model = GroupedQueryAttention(8, 4, 2, seed=6)
        cache = GQAKVCache(1, 2, model.d_k)
        with self.assertRaises(GQAError):
            model.decode_step([0.1] * 7, cache)
        wrong_cache = GQAKVCache(1, 4, model.d_k)
        with self.assertRaises(GQAError):
            model.decode_step([0.1] * 8, wrong_cache)
        wrong_dim = GQAKVCache(1, 2, 1)
        with self.assertRaises(GQAError):
            model.decode_step([0.1] * 8, wrong_dim)

    def test_decode_step_errors_propagate_on_bad_layer(self):
        model = GroupedQueryAttention(8, 4, 2, seed=7)
        cache = GQAKVCache(1, 2, model.d_k)
        with self.assertRaises(GQAError):
            model.decode_step([0.1] * 8, cache, layer=1)


if __name__ == "__main__":
    unittest.main()
