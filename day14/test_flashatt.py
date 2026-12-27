"""Day 14 - FlashAttention 구현 테스트: 검증 · 참조 어텐션 · online softmax · 타일 어텐션.

    python3 -m pytest day14 -q
    python3 -m unittest discover -s day14 -t . -v
"""

from __future__ import annotations

import math
import random
import unittest

try:  # 패키지로 import 될 때
    from . import flashatt as fa
    from . import io_model as io
except ImportError:  # 폴더 안에서 단독 실행될 때
    import flashatt as fa  # type: ignore[no-redef]
    import io_model as io  # type: ignore[no-redef]


def _randn(rows: int, cols: int, seed: int, scale: float = 1.0) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) * scale for _ in range(cols)] for _ in range(rows)]


class TestValidation(unittest.TestCase):
    def test_check_block_size(self):
        self.assertEqual(fa.check_block_size(1), 1)
        self.assertEqual(fa.check_block_size(64), 64)
        for bad in (0, -1, 1.5, True, "4", None):
            with self.assertRaises(fa.FlashAttentionError):
                fa.check_block_size(bad)  # type: ignore[arg-type]

    def test_resolve_scale(self):
        self.assertAlmostEqual(fa.resolve_scale(4), 0.5, places=15)
        self.assertAlmostEqual(fa.resolve_scale(16), 0.25, places=15)
        self.assertEqual(fa.resolve_scale(4, 1.0), 1.0)
        self.assertEqual(fa.resolve_scale(4, 2), 2.0)
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(fa.FlashAttentionError):
                fa.resolve_scale(4, bad)
        for bad in ("1", True, [1.0]):
            with self.assertRaises(fa.FlashAttentionError):
                fa.resolve_scale(4, bad)  # type: ignore[arg-type]
        for bad_d in (0, -4, True, 2.0):
            with self.assertRaises(fa.FlashAttentionError):
                fa.resolve_scale(bad_d)  # type: ignore[arg-type]

    def test_prepare_qkv_errors(self):
        ok = [[1.0, 2.0]]
        with self.assertRaises(fa.FlashAttentionError):
            fa.prepare_qkv([], ok, ok)
        with self.assertRaises(fa.FlashAttentionError):
            fa.prepare_qkv([[]], ok, ok)
        with self.assertRaises(fa.FlashAttentionError):
            fa.prepare_qkv([[1.0, 2.0], [3.0]], ok, ok)
        with self.assertRaises(fa.FlashAttentionError):
            fa.prepare_qkv(ok, [[1.0, 2.0], [3.0, 4.0]], [[1.0]])
        with self.assertRaises(fa.FlashAttentionError):
            fa.prepare_qkv(ok, ok, [[1.0, 2.0], [3.0, 4.0]])  # K, V 길이 다름
        with self.assertRaises(fa.FlashAttentionError):
            fa.prepare_qkv(ok, [[1.0, 2.0, 3.0]], [[1.0, 2.0, 3.0]])  # 차원 다름
        with self.assertRaises(fa.FlashAttentionError):
            fa.prepare_qkv([[1.0, "a"]], [[1.0, 2.0]], [[1.0, 2.0]])
        with self.assertRaises(fa.FlashAttentionError):
            fa.prepare_qkv([[1.0, float("nan")]], [[1.0, 2.0]], [[1.0, 2.0]])
        with self.assertRaises(fa.FlashAttentionError):
            fa.prepare_qkv(ok, ok, ok, causal=1)  # type: ignore[arg-type]
        with self.assertRaises(fa.FlashAttentionError):
            fa.prepare_qkv(ok, [[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]], causal=True)

    def test_prepare_qkv_converts_numbers(self):
        q, k, v, s = fa.prepare_qkv(((1, 2),), ((3, 4),), ((5, 6),))
        self.assertEqual(q, [[1.0, 2.0]])
        self.assertIsInstance(q[0][0], float)
        self.assertAlmostEqual(s, 1.0 / math.sqrt(2))
        self.assertEqual(len(k), 1)
        self.assertEqual(len(v), 1)


class TestDenseAttention(unittest.TestCase):
    def test_single_query_hand_computed(self):
        Q = [[1.0, 0.0]]
        K = [[1.0, 0.0], [0.0, 1.0]]
        V = [[1.0, 2.0], [3.0, 4.0]]
        out = fa.dense_attention(Q, K, V, scale=1.0)
        p0 = math.e / (math.e + 1.0)
        p1 = 1.0 / (math.e + 1.0)
        self.assertAlmostEqual(out[0][0], p0 * 1.0 + p1 * 3.0, places=12)
        self.assertAlmostEqual(out[0][1], p0 * 2.0 + p1 * 4.0, places=12)

    def test_default_scale_is_inverse_sqrt_d(self):
        Q = _randn(4, 9, 1)
        K = _randn(5, 9, 2)
        V = _randn(5, 9, 3)
        a = fa.dense_attention(Q, K, V)
        b = fa.dense_attention(Q, K, V, scale=1.0 / 3.0)
        self.assertLess(fa.max_abs_difference(a, b), 1e-15)

    def test_causal_first_row_is_v0(self):
        Q = _randn(5, 3, 4)
        K = _randn(5, 3, 5)
        V = _randn(5, 3, 6)
        out = fa.dense_attention(Q, K, V, causal=True)
        for t in range(3):
            self.assertAlmostEqual(out[0][t], V[0][t], places=14)

    def test_causal_differs_from_full(self):
        Q = _randn(5, 3, 7)
        K = _randn(5, 3, 8)
        V = _randn(5, 3, 9)
        full = fa.dense_attention(Q, K, V, causal=False)
        masked = fa.dense_attention(Q, K, V, causal=True)
        # 마지막 행은 모든 키를 보므로 같다
        self.assertLess(fa.max_abs_difference(full[-1:], masked[-1:]), 1e-14)
        # 첫 행은 마지막 키를 못 보므로 다르다
        self.assertGreater(fa.max_abs_difference(full[:1], masked[:1]), 1e-3)

    def test_cross_attention_and_errors(self):
        Q = _randn(3, 4, 10)
        K = _randn(6, 4, 11)
        V = _randn(6, 4, 12)
        out = fa.dense_attention(Q, K, V)
        self.assertEqual(len(out), 3)
        self.assertEqual(len(out[0]), 4)
        with self.assertRaises(fa.FlashAttentionError):
            fa.dense_attention(Q, K, V, causal=True)


class TestNaiveUnstableAttention(unittest.TestCase):
    def test_matches_dense_when_scores_are_small(self):
        Q = _randn(6, 5, 20)
        K = _randn(7, 5, 21)
        V = _randn(7, 5, 22)
        ref = fa.dense_attention(Q, K, V)
        out, info = fa.naive_unstable_attention(Q, K, V)
        self.assertEqual(info["failed_rows"], 0)
        self.assertEqual(info["overflow_rows"], [])
        self.assertLess(fa.max_abs_difference(ref, out), 1e-12)

    def test_overflow_produces_nan_row(self):
        Q = [[1000.0, 0.0]]  # 점수 1000 > 709.78 → exp 오버플로
        K = [[1.0, 0.0]]
        V = [[1.0, 2.0]]
        out, info = fa.naive_unstable_attention(Q, K, V, scale=1.0)
        self.assertEqual(info["failed_rows"], 1)
        self.assertEqual(info["overflow_rows"], [0])
        self.assertGreater(info["max_logit"], fa.LOG_DOUBLE_MAX)
        self.assertTrue(math.isnan(out[0][0]))
        # 안정 dense 와 타일은 같은 입력에서 버틴다
        stable = fa.dense_attention(Q, K, V, scale=1.0)
        self.assertEqual(stable, [[1.0, 2.0]])
        tiled, _ = fa.tiled_attention(Q, K, V, 1, 1, scale=1.0)
        self.assertLess(fa.max_abs_difference(stable, tiled), 1e-12)

    def test_all_scores_underflow_gives_zero_sum_row(self):
        Q = [[-1000.0, 0.0]]  # 점수 -1000 → exp = 0 전부
        K = [[1.0, 0.0]]
        V = [[1.0, 2.0]]
        out, info = fa.naive_unstable_attention(Q, K, V, scale=1.0)
        self.assertEqual(info["zero_sum_rows"], [0])
        self.assertEqual(info["failed_rows"], 1)
        self.assertTrue(math.isnan(out[0][0]))


class TestOnlineSoftmaxRow(unittest.TestCase):
    def test_single_tile_equals_softmax_output(self):
        scores = [1.0, 2.0, 3.0, 0.5]
        values = [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0], [3.0, -1.0]]
        row = fa.OnlineSoftmaxRow(2)
        self.assertTrue(not row.update(scores, values) or row.rescale_events == 0)
        self.assertEqual(row.rescale_events, 0)  # 첫 타일은 '설정'
        probs = fa.softmax_row(scores)
        expected = [sum(p * v[t] for p, v in zip(probs, values)) for t in range(2)]
        got = row.normalized()
        self.assertAlmostEqual(got[0], expected[0], places=14)
        self.assertAlmostEqual(got[1], expected[1], places=14)
        self.assertEqual(row.updates, 1)
        self.assertEqual(row.m, 3.0)

    def test_two_tiles_with_rescale_equals_dense(self):
        rng = random.Random(5)
        scores = [rng.gauss(0.0, 2.0) for _ in range(10)]
        values = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(10)]
        row = fa.OnlineSoftmaxRow(2)
        row.update(scores[:4], values[:4])
        row.update(scores[4:], values[4:])
        self.assertEqual(row.rescale_events, 1)
        self.assertAlmostEqual(row.m, max(scores), places=14)
        exact_l = sum(math.exp(s - max(scores)) for s in scores)
        self.assertAlmostEqual(row.l, exact_l, places=12)
        probs = fa.softmax_row(scores)
        expected = [sum(p * v[t] for p, v in zip(probs, values)) for t in range(2)]
        got = row.normalized()
        self.assertAlmostEqual(got[0], expected[0], places=13)
        self.assertAlmostEqual(got[1], expected[1], places=13)

    def test_rescale_event_exact_trace(self):
        # 점수 1.5, 2.0 → 합 5 → 1.5*10 + 2.0*20 → 2.0*20 + 1.5*10
        row = fa.OnlineSoftmaxRow(2)
        row.update([1.5, 2.0], [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(row.rescale_events, 0)
        self.assertEqual(row.m, 2.0)
        # 점수 3.0 → 새 최댓값 → 재척도 1회, delta = 1.0
        rescaled = row.update([3.0], [[5.0, 6.0]])
        self.assertTrue(rescaled)
        self.assertEqual(row.rescale_events, 1)
        self.assertAlmostEqual(row.rescale_delta_max, 1.0, places=15)
        self.assertAlmostEqual(row.rescale_delta_sum, 1.0, places=15)
        self.assertEqual(row.m, 3.0)
        # m=3 기준: exp(-1.5)+exp(-1)+1 → l
        self.assertAlmostEqual(row.l, math.exp(-1.5) + math.exp(-1.0) + 1.0, places=14)

    def test_no_increase_no_rescale(self):
        row = fa.OnlineSoftmaxRow(1)
        row.update([5.0], [[1.0]])
        self.assertFalse(row.update([4.0, 1.0], [[2.0], [3.0]]))
        self.assertEqual(row.rescale_events, 0)
        self.assertEqual(row.m, 5.0)

    def test_rescale_false_ablation_is_wrong(self):
        good = fa.OnlineSoftmaxRow(1)
        good.update([0.0], [[1.0]])
        good.update([5.0], [[2.0]])
        expected = (math.exp(-5.0) * 1.0 + 2.0) / (math.exp(-5.0) + 1.0)
        self.assertAlmostEqual(good.normalized()[0], expected, places=14)

        bad = fa.OnlineSoftmaxRow(1)
        bad.update([0.0], [[1.0]])
        rescaled = bad.update([5.0], [[2.0]], rescale=False)
        self.assertTrue(rescaled)  # 이벤트는 셌지만 누적을 안 고침
        self.assertEqual(bad.rescale_events, 1)
        self.assertAlmostEqual(bad.normalized()[0], 1.5, places=14)  # (1+2)/2

    def test_empty_update_is_noop(self):
        row = fa.OnlineSoftmaxRow(2)
        self.assertFalse(row.update([], []))
        self.assertEqual(row.updates, 0)
        self.assertEqual(row.m, -math.inf)
        self.assertEqual(row.l, 0.0)

    def test_errors(self):
        with self.assertRaises(fa.FlashAttentionError):
            fa.OnlineSoftmaxRow(0)
        with self.assertRaises(fa.FlashAttentionError):
            fa.OnlineSoftmaxRow(True)  # type: ignore[arg-type]
        row = fa.OnlineSoftmaxRow(2)
        with self.assertRaises(fa.FlashAttentionError):
            row.update([1.0, 2.0], [[1.0, 2.0]])  # 개수 불일치
        with self.assertRaises(fa.FlashAttentionError):
            row.update([1.0], [[1.0, 2.0, 3.0]])  # d_v 불일치
        with self.assertRaises(fa.FlashAttentionError):
            row.update([1.0], [[1.0, 2.0]], rescale="yes")  # type: ignore[arg-type]
        with self.assertRaises(fa.FlashAttentionError):
            fa.OnlineSoftmaxRow(2).normalized()  # l = 0


class TestStreamingSoftmaxSummary(unittest.TestCase):
    def test_matches_two_pass(self):
        scores = [0.3, -1.2, 2.5, 1.1, 4.0, -0.5, 3.2, 0.8]
        for block in (1, 2, 3, 8, 9):
            summary = fa.streaming_softmax_summary(scores, block)
            self.assertEqual(summary["exact_m"], 4.0)
            self.assertEqual(summary["m"], 4.0)
            self.assertLess(summary["l_rel_error"], 1e-12)
            self.assertAlmostEqual(summary["l"], summary["exact_l"], places=12)

    def test_rescale_events_follow_records(self):
        # 점수가 매 블록 증가 → 블록마다 재척도 (첫 블록 제외)
        increasing = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        summary = fa.streaming_softmax_summary(increasing, 2)
        self.assertEqual(summary["rescale_events"], 2)
        decreasing = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
        self.assertEqual(fa.streaming_softmax_summary(decreasing, 2)["rescale_events"], 0)
        self.assertEqual(fa.streaming_softmax_summary(increasing, 6)["rescale_events"], 0)

    def test_validation(self):
        with self.assertRaises(fa.FlashAttentionError):
            fa.streaming_softmax_summary([], 2)
        with self.assertRaises(fa.FlashAttentionError):
            fa.streaming_softmax_summary([1.0, float("nan")], 2)
        with self.assertRaises(fa.FlashAttentionError):
            fa.streaming_softmax_summary([1.0], 0)


class TestTiledAttention(unittest.TestCase):
    def test_equals_dense_across_blocks(self):
        for seed in (1, 2):
            Q = _randn(20, 4, seed * 10 + 1)
            K = _randn(20, 4, seed * 10 + 2)
            V = _randn(20, 4, seed * 10 + 3)
            for causal in (False, True):
                ref = fa.dense_attention(Q, K, V, causal=causal)
                for block in (1, 4, 7, 20, 32):
                    out, stats = fa.tiled_attention(Q, K, V, block, block, causal=causal)
                    err = fa.attention_error(ref, out)
                    self.assertLess(err["max_abs_error"], 1e-12)
                    self.assertLess(err["relative_l2_error"], 1e-12)
                    self.assertEqual(err["nan_count"], 0.0)
                    self.assertEqual(len(stats.per_row_rescale_events), 20)
                    self.assertEqual(stats.rescale_events_total, sum(stats.per_row_rescale_events))

    def test_block_q_differs_from_block_k(self):
        Q = _randn(13, 4, 1)
        K = _randn(17, 4, 2)
        V = _randn(17, 4, 3)
        ref = fa.dense_attention(Q, K, V)
        out, stats = fa.tiled_attention(Q, K, V, 5, 3)
        self.assertLess(fa.max_abs_difference(ref, out), 1e-12)
        self.assertEqual(stats.tiles_grid, 3 * 6)
        self.assertEqual(stats.tiles_computed, 18)
        self.assertEqual(stats.computed_elements, 13 * 17)
        self.assertEqual(stats.valid_elements, 13 * 17)

    def test_causal_tile_stats_hand_computed(self):
        Q = _randn(8, 2, 4)
        K = _randn(8, 2, 5)
        V = _randn(8, 2, 6)
        out, stats = fa.tiled_attention(Q, K, V, 4, 4, causal=True)
        ref = fa.dense_attention(Q, K, V, causal=True)
        self.assertLess(fa.max_abs_difference(ref, out), 1e-12)
        # 2×2 격자에서 대각선 아래 3타일만 계산 (0,0),(1,0),(1,1)
        self.assertEqual(stats.tiles_grid, 4)
        self.assertEqual(stats.tiles_computed, 3)
        self.assertEqual(stats.tiles_skipped, 1)
        self.assertEqual(stats.tiles_partial, 2)
        self.assertEqual(stats.computed_elements, 48)
        self.assertEqual(stats.valid_elements, 36)
        d = stats.to_dict()
        self.assertAlmostEqual(d["masked_waste_fraction"], 1.0 - 36.0 / 48.0, places=12)

    def test_stats_match_io_tile_schedule(self):
        Q = _randn(22, 3, 7)
        K = _randn(22, 3, 8)
        V = _randn(22, 3, 9)
        for causal in (False, True):
            for bq, bk in ((5, 3), (4, 4), (8, 16)):
                out, stats = fa.tiled_attention(Q, K, V, bq, bk, causal=causal)
                sched = io.tile_schedule(22, 22, bq, bk, causal=causal)
                for key in ("tiles_grid", "tiles_computed", "tiles_skipped", "tiles_partial", "computed_elements", "valid_elements"):
                    self.assertEqual(getattr(stats, key), sched[key], f"{key} ({bq},{bk},{causal})")

    def test_causal_future_leakage_is_zero(self):
        Q = _randn(16, 3, 11)
        K = _randn(16, 3, 12)
        V = _randn(16, 3, 13)
        half = 8
        K2 = [[x * 5.0 + 2.0 for x in row] if i >= half else row for i, row in enumerate(K)]
        V2 = [[x * -3.0 for x in row] if i >= half else row for i, row in enumerate(V)]
        out1, _ = fa.tiled_attention(Q, K, V, 4, 4, causal=True)
        out2, _ = fa.tiled_attention(Q, K2, V2, 4, 4, causal=True)
        for i in range(half):
            for t in range(3):
                self.assertEqual(out1[i][t], out2[i][t])  # 비트 동일 — 건너뛴 타일은 아예 안 읽는다
        changed = fa.max_abs_difference(out1[half:], out2[half:])
        self.assertGreater(changed, 1e-3)

    def test_causal_row0_equals_v0(self):
        Q = _randn(6, 3, 21)
        K = _randn(6, 3, 22)
        V = _randn(6, 3, 23)
        out, _ = fa.tiled_attention(Q, K, V, 2, 2, causal=True)
        for t in range(3):
            self.assertAlmostEqual(out[0][t], V[0][t], places=14)

    def test_rescale_false_bug_and_no_rescale_case(self):
        Q = _randn(32, 4, 31)
        K = _randn(32, 4, 32)
        V = _randn(32, 4, 33)
        ref = fa.dense_attention(Q, K, V)
        bad, bad_stats = fa.tiled_attention(Q, K, V, 4, 4, rescale=False)
        err = fa.attention_error(ref, bad)
        self.assertGreater(bad_stats.rescale_events_total, 0)
        self.assertGreater(err["relative_l2_error"], 1e-2)
        # 타일 하나가 전체를 덮으면 재척도 자체가 없어 버그도 드러나지 않는다
        one, one_stats = fa.tiled_attention(Q, K, V, 32, 32, rescale=False)
        self.assertEqual(one_stats.rescale_events_total, 0)
        self.assertLess(fa.max_abs_difference(ref, one), 1e-12)

    def test_validation_and_to_dict(self):
        Q = _randn(4, 2, 41)
        K = _randn(4, 2, 42)
        V = _randn(4, 2, 43)
        with self.assertRaises(fa.FlashAttentionError):
            fa.tiled_attention(Q, K, V, 0, 2)
        with self.assertRaises(fa.FlashAttentionError):
            fa.tiled_attention(Q, K, V, 2, -1)
        with self.assertRaises(fa.FlashAttentionError):
            fa.tiled_attention(Q, K, V, 2, 2, rescale=1)  # type: ignore[arg-type]
        out, stats = fa.tiled_attention(Q, K, V, 2, 2)
        d = stats.to_dict()
        for key in (
            "n_q", "n_k", "d", "block_q", "block_k", "causal", "rescale",
            "tiles_grid", "tiles_computed", "tiles_skipped", "tiles_partial",
            "computed_elements", "valid_elements", "masked_waste_fraction",
            "rescale_events_total", "rescale_events_mean", "rescale_delta_max",
            "rescale_delta_mean", "max_logit", "min_logit",
        ):
            self.assertIn(key, d)
        self.assertEqual(d["n_q"], 4)
        self.assertEqual(d["d"], 2)
        self.assertFalse(d["causal"])
        self.assertEqual(len(out), 4)


class TestMetrics(unittest.TestCase):
    def test_attention_error(self):
        ref = [[1.0, 2.0], [3.0, 4.0]]
        same = fa.attention_error(ref, ref)
        self.assertEqual(same["max_abs_error"], 0.0)
        self.assertEqual(same["relative_l2_error"], 0.0)
        self.assertEqual(same["nan_count"], 0.0)
        self.assertEqual(same["finite_fraction"], 1.0)
        shifted = [[1.0 + 0.1, 2.0], [3.0, 4.0 - 0.1]]
        err = fa.attention_error(ref, shifted)
        self.assertAlmostEqual(err["max_abs_error"], 0.1, places=14)
        self.assertAlmostEqual(err["mean_abs_error"], 0.2 / 4.0, places=14)
        ref_norm = math.sqrt(1 + 4 + 9 + 16)
        self.assertAlmostEqual(err["relative_l2_error"], math.sqrt(0.02) / ref_norm, places=14)
        with_nan = [[float("nan"), 2.0], [3.0, 4.0]]
        err = fa.attention_error(ref, with_nan)
        self.assertEqual(err["nan_count"], 1.0)
        self.assertEqual(err["finite_fraction"], 0.75)
        with self.assertRaises(fa.FlashAttentionError):
            fa.attention_error(ref, [[1.0, 2.0]])
        with self.assertRaises(fa.FlashAttentionError):
            fa.attention_error([], [])

    def test_max_abs_difference(self):
        a = [[1.0, 2.0], [3.0, 4.0]]
        self.assertEqual(fa.max_abs_difference(a, a), 0.0)
        self.assertAlmostEqual(fa.max_abs_difference(a, [[1.0, 2.5], [3.0, 4.0]]), 0.5)
        self.assertEqual(fa.max_abs_difference(a, [[float("nan"), 2.0], [3.0, 4.0]]), math.inf)
        with self.assertRaises(fa.FlashAttentionError):
            fa.max_abs_difference(a, [[1.0]])

    def test_log_double_max_constant(self):
        self.assertAlmostEqual(fa.LOG_DOUBLE_MAX, 709.782712893384, places=9)


if __name__ == "__main__":
    unittest.main()
