"""Day 07 - Temperature / Top-k / Top-p 샘플링 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day07 -q
    python3 -m unittest discover -s day07 -t . -v

검증하는 것
    1) softmax_with_temperature: T=1은 보통 softmax, T↓ 뾰족·T↑ 평평, 잘못된 T 예외
    2) top_k_filter: 큰 k개만 유지, 동점은 작은 인덱스, k>=어휘 수는 무변화
    3) top_p_filter: 누적합이 p를 처음 넘는 토큰까지, 0 확률 토큰 제외, 경계 처리
    4) process_logits: top-k → 재정규화 → top-p → 재정규화, 합=1
    5) kept_counts: 남은 토큰 수와 원래 분포에서 보존된 질량
    6) greedy_token, sample_from_probs, sample_next_token의 재현성과 경계
    7) entropy / perplexity 값과 잘못된 확률 예외
"""

from __future__ import annotations

import math
import random
import unittest

try:  # 패키지로 import 될 때
    from . import sampling as smp
except ImportError:  # 폴더 안에서 단독 실행될 때
    import sampling as smp  # type: ignore[no-redef]


class TestTemperatureSoftmax(unittest.TestCase):
    def test_matches_plain_softmax_at_one(self):
        logits = [2.0, 1.0, 0.0, -1.0]
        probs = smp.softmax_with_temperature(logits, 1.0)
        exps = [math.exp(v) for v in logits]
        expected = [e / sum(exps) for e in exps]
        for a, b in zip(probs, expected):
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(sum(probs), 1.0, places=12)

    def test_low_and_high_temperature(self):
        logits = [2.0, 1.0, 0.0]
        cold = smp.softmax_with_temperature(logits, 0.01)
        hot = smp.softmax_with_temperature(logits, 100.0)
        self.assertGreater(cold[0], 0.999)
        self.assertLess(max(hot) - min(hot), 0.01)
        # 엔트로피는 T가 커지면 커진다
        entropies = [smp.entropy(smp.softmax_with_temperature(logits, t)) for t in (0.2, 1.0, 5.0)]
        self.assertLess(entropies[0], entropies[1])
        self.assertLess(entropies[1], entropies[2])

    def test_shift_invariance(self):
        # 모든 logit에 같은 수를 더하면 분포는 그대로
        base = smp.softmax_with_temperature([1.0, 0.0, -1.0], 0.7)
        shifted = smp.softmax_with_temperature([11.0, 10.0, 9.0], 0.7)
        for a, b in zip(base, shifted):
            self.assertAlmostEqual(a, b, places=12)

    def test_invalid(self):
        for bad_t in (0.0, -1.0, float("nan"), float("inf"), True, "1.0"):
            with self.assertRaises(smp.SamplingError):
                smp.softmax_with_temperature([1.0, 2.0], bad_t)  # type: ignore[arg-type]
        for bad_logits in ([], [1.0, float("nan")], [1.0, float("inf")], ["a"]):
            with self.assertRaises(smp.SamplingError):
                smp.softmax_with_temperature(bad_logits, 1.0)  # type: ignore[arg-type]


class TestFilters(unittest.TestCase):
    def test_top_k(self):
        probs = [0.1, 0.4, 0.3, 0.2]
        self.assertEqual(smp.top_k_filter(probs, 1), [0.0, 0.4, 0.0, 0.0])
        self.assertEqual(smp.top_k_filter(probs, 2), [0.0, 0.4, 0.3, 0.0])
        self.assertEqual(smp.top_k_filter(probs, 4), probs)
        self.assertEqual(smp.top_k_filter(probs, 10), probs)
        # 동점이면 작은 인덱스를 먼저 남긴다
        self.assertEqual(smp.top_k_filter([0.4, 0.4, 0.2], 1), [0.4, 0.0, 0.0])
        for bad_k in (0, -1, 1.5, True, "2"):
            with self.assertRaises(smp.SamplingError):
                smp.top_k_filter(probs, bad_k)  # type: ignore[arg-type]

    def test_top_p(self):
        probs = [0.5, 0.3, 0.15, 0.05]
        # 큰 순서: 0(0.5) → 1(0.8) → 2(0.95) → 3(1.0)
        self.assertEqual(smp.top_p_filter(probs, 0.5), [0.5, 0.0, 0.0, 0.0])
        self.assertEqual(smp.top_p_filter(probs, 0.51), [0.5, 0.3, 0.0, 0.0])
        self.assertEqual(smp.top_p_filter(probs, 0.8), [0.5, 0.3, 0.0, 0.0])
        self.assertEqual(smp.top_p_filter(probs, 0.81), [0.5, 0.3, 0.15, 0.0])
        self.assertEqual(smp.top_p_filter(probs, 0.99), [0.5, 0.3, 0.15, 0.05])
        self.assertEqual(smp.top_p_filter(probs, 1.0), probs)
        # 아주 작은 p여도 가장 큰 토큰 하나는 남는다
        self.assertEqual(smp.top_p_filter(probs, 1e-9), [0.5, 0.0, 0.0, 0.0])
        # 확률 0인 토큰은 남기지 않는다
        zero_tail = [0.6, 0.4, 0.0, 0.0]
        self.assertEqual(smp.top_p_filter(zero_tail, 0.9), [0.6, 0.4, 0.0, 0.0])
        self.assertEqual(smp.top_p_filter([0.6, 0.4, 0.0], 1.0), [0.6, 0.4, 0.0])
        for bad_p in (0.0, -0.1, 1.01, float("nan"), True, "0.9"):
            with self.assertRaises(smp.SamplingError):
                smp.top_p_filter(probs, bad_p)  # type: ignore[arg-type]

    def test_invalid_probs(self):
        for bad in ([], [-0.1, 1.1], [0.0, 0.0], [float("nan"), 1.0], ["a", 1.0]):
            with self.assertRaises(smp.SamplingError):
                smp.top_k_filter(bad, 1)  # type: ignore[arg-type]


class TestProcessAndCounts(unittest.TestCase):
    def test_process_logits_pipeline(self):
        logits = [2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5]
        probs = smp.process_logits(logits, temperature=1.0, top_k=3, top_p=0.9)
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertEqual(sum(1 for p in probs if p > 0.0), 3)
        # top-k=1은 argmax one-hot과 같다
        one = smp.process_logits(logits, temperature=1.0, top_k=1)
        self.assertEqual(one[0], 1.0)
        self.assertEqual(sum(one), 1.0)
        # top_k만: 상위 k개 재정규화
        top2 = smp.process_logits(logits, temperature=1.0, top_k=2)
        base = smp.softmax_with_temperature(logits, 1.0)
        total = base[0] + base[1]
        self.assertAlmostEqual(top2[0], base[0] / total, places=12)
        self.assertAlmostEqual(top2[1], base[1] / total, places=12)
        # temperature=1, 필터 없음 -> softmax 그대로
        plain = smp.process_logits(logits)
        for a, b in zip(plain, base):
            self.assertAlmostEqual(a, b, places=12)

    def test_kept_counts(self):
        logits = [2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5]
        counts = smp.kept_counts(logits, temperature=1.0, top_k=3)
        self.assertEqual(counts["vocab_size"], 8)
        self.assertEqual(counts["kept_by_k"], 3)
        self.assertEqual(counts["kept_by_p"], 3)
        base = smp.softmax_with_temperature(logits, 1.0)
        self.assertAlmostEqual(counts["kept_mass_of_base"], sum(base[:3]), places=10)
        counts_p = smp.kept_counts(logits, temperature=1.0, top_p=0.9)
        self.assertEqual(counts_p["kept_by_k"], 8)
        self.assertEqual(counts_p["kept_by_p"], 5)
        self.assertAlmostEqual(counts_p["kept_mass_of_base"], sum(base[:5]), places=10)
        # top-k 뒤 재정규화한 분포에서 top-p => 둘 다 적용
        both = smp.kept_counts(logits, temperature=1.0, top_k=4, top_p=0.95)
        self.assertEqual(both["kept_by_k"], 4)
        self.assertEqual(both["kept_by_p"], 4)


class TestSamplingAndStats(unittest.TestCase):
    def test_greedy_ties(self):
        self.assertEqual(smp.greedy_token([1.0, 3.0, 3.0, 2.0]), 1)
        self.assertEqual(smp.greedy_token([2.0]), 0)
        with self.assertRaises(smp.SamplingError):
            smp.greedy_token([])

    def test_sample_from_probs_onehot_and_reproducible(self):
        rng = random.Random(42)
        for _ in range(20):
            self.assertEqual(smp.sample_from_probs([0.0, 1.0, 0.0], rng), 1)
        probs = [0.2, 0.5, 0.3]
        a = [smp.sample_from_probs(probs, random.Random(7)) for _ in range(1)]
        b = [smp.sample_from_probs(probs, random.Random(7)) for _ in range(1)]
        self.assertEqual(a, b)
        rng_a = random.Random(11)
        rng_b = random.Random(11)
        seq_a = [smp.sample_from_probs(probs, rng_a) for _ in range(30)]
        seq_b = [smp.sample_from_probs(probs, rng_b) for _ in range(30)]
        self.assertEqual(seq_a, seq_b)
        with self.assertRaises(smp.SamplingError):
            smp.sample_from_probs(probs, "not rng")  # type: ignore[arg-type]

    def test_monte_carlo_frequency(self):
        probs = [0.9, 0.1]
        rng = random.Random(123)
        counts = [0, 0]
        for _ in range(3000):
            counts[smp.sample_from_probs(probs, rng)] += 1
        self.assertAlmostEqual(counts[0] / 3000, 0.9, delta=0.02)
        self.assertAlmostEqual(counts[1] / 3000, 0.1, delta=0.02)

    def test_sample_next_token(self):
        logits = [2.0, 1.5, 1.0, 0.5]
        # top_k=1 또는 아주 낮은 temperature는 argmax(0)로 간다
        for _ in range(10):
            self.assertEqual(smp.sample_next_token(logits, top_k=1, rng=random.Random(0)), 0)
            self.assertEqual(smp.sample_next_token(logits, temperature=0.05, rng=random.Random(0)), 0)
        seq_a = [smp.sample_next_token(logits, temperature=1.0, rng=random.Random(3))]
        seq_b = [smp.sample_next_token(logits, temperature=1.0, rng=random.Random(3))]
        self.assertEqual(seq_a, seq_b)
        rng_a = random.Random(5)
        rng_b = random.Random(5)
        self.assertEqual(
            [smp.sample_next_token(logits, rng=rng_a) for _ in range(20)],
            [smp.sample_next_token(logits, rng=rng_b) for _ in range(20)],
        )
        with self.assertRaises(smp.SamplingError):
            smp.sample_next_token(logits, rng="x")  # type: ignore[arg-type]

    def test_entropy_and_perplexity(self):
        self.assertAlmostEqual(smp.entropy([0.25, 0.25, 0.25, 0.25]), math.log(4.0), places=12)
        self.assertAlmostEqual(smp.entropy([1.0, 0.0, 0.0]), 0.0, places=12)
        self.assertAlmostEqual(smp.entropy([0.5, 0.5]), math.log(2.0), places=12)
        self.assertAlmostEqual(smp.perplexity_from_entropy(math.log(4.0)), 4.0, places=12)
        self.assertAlmostEqual(smp.perplexity_from_entropy(0.0), 1.0, places=12)
        # 정규화 안 된 확률도 distribution_entropy는 정규화 후 계산
        self.assertAlmostEqual(smp.distribution_entropy([1.0, 1.0]), math.log(2.0), places=12)
        with self.assertRaises(smp.SamplingError):
            smp.entropy([0.5, 0.4])  # 합이 1이 아님
        with self.assertRaises(smp.SamplingError):
            smp.perplexity_from_entropy(-1.0)
        with self.assertRaises(smp.SamplingError):
            smp.entropy([])


if __name__ == "__main__":
    unittest.main()
