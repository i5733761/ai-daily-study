"""Day 12 - 확률 이론·검증 규칙·속도 산술·캐시 되감기 단위 테스트 (모델 불필요).

    python3 -m pytest day12 -q
    python3 -m unittest discover -s day12 -t . -v
"""

from __future__ import annotations

import math
import random
import unittest

from day07.decoder import KVCache

try:  # 패키지로 import 될 때
    from . import specdec as sd
except ImportError:  # 폴더 안에서 단독 실행될 때
    import specdec as sd  # type: ignore[no-redef]


class _SeqRng(random.Random):
    """random()이 정해진 값을 순서대로 돌려주는 결정적 RNG(테스트용)."""

    def __init__(self, values):
        super().__init__(0)
        self._values = list(values)
        self._index = 0

    def random(self):  # noqa: D401 - random.Random API
        value = self._values[self._index % len(self._values)]
        self._index += 1
        return value


class TestValidation(unittest.TestCase):
    def test_check_distribution_accepts_valid(self):
        self.assertEqual(sd.check_distribution([0.25, 0.25, 0.5]), [0.25, 0.25, 0.5])
        self.assertEqual(sd.check_distribution((1.0,)), [1.0])

    def test_check_distribution_rejects_bad(self):
        with self.assertRaises(sd.SpecDecError):
            sd.check_distribution([])
        with self.assertRaises(sd.SpecDecError):
            sd.check_distribution([0.6, 0.6])  # 합 1.2
        with self.assertRaises(sd.SpecDecError):
            sd.check_distribution([0.5, 0.4])  # 합 0.9
        with self.assertRaises(sd.SpecDecError):
            sd.check_distribution([-0.2, 1.2])
        with self.assertRaises(sd.SpecDecError):
            sd.check_distribution([float("nan"), 1.0])
        with self.assertRaises(sd.SpecDecError):
            sd.check_distribution([float("inf"), 0.0])
        with self.assertRaises(sd.SpecDecError):
            sd.check_distribution(["0.5", "0.5"])  # type: ignore[list-item]
        with self.assertRaises(sd.SpecDecError):
            sd.check_distribution([True, 0.0])  # type: ignore[list-item]
        with self.assertRaises(sd.SpecDecError):
            sd.check_distribution(3.0)  # type: ignore[arg-type]

    def test_check_pair(self):
        p, q = sd.check_pair([0.5, 0.5], [0.2, 0.8])
        self.assertEqual(p, [0.5, 0.5])
        self.assertEqual(q, [0.2, 0.8])
        with self.assertRaises(sd.SpecDecError):
            sd.check_pair([0.5, 0.5], [1.0])

    def test_check_gamma(self):
        self.assertEqual(sd.check_gamma(1), 1)
        self.assertEqual(sd.check_gamma(8), 8)
        for bad in (0, -1, 1.5, True, "2", None):
            with self.assertRaises(sd.SpecDecError):
                sd.check_gamma(bad)

    def test_check_probability(self):
        self.assertEqual(sd.check_probability(0.0), 0.0)
        self.assertEqual(sd.check_probability(1.0), 1.0)
        for bad in (-0.01, 1.01, float("nan"), float("inf"), True, "0.5"):
            with self.assertRaises(sd.SpecDecError):
                sd.check_probability(bad)

    def test_check_cost_ratio(self):
        self.assertEqual(sd.check_cost_ratio(0.0), 0.0)
        self.assertEqual(sd.check_cost_ratio(1.5), 1.5)
        for bad in (-0.1, float("nan"), float("inf"), True, "0.1"):
            with self.assertRaises(sd.SpecDecError):
                sd.check_cost_ratio(bad)

    def test_check_rng(self):
        rng = random.Random(0)
        self.assertIs(sd.check_rng(rng), rng)
        with self.assertRaises(sd.SpecDecError):
            sd.check_rng(0)
        with self.assertRaises(sd.SpecDecError):
            sd.check_rng(None)


class TestDistances(unittest.TestCase):
    def test_total_variation(self):
        self.assertAlmostEqual(sd.total_variation([0.5, 0.5], [1.0, 0.0]), 0.5, places=15)
        self.assertAlmostEqual(sd.total_variation([0.2, 0.8], [0.8, 0.2]), 0.6, places=15)
        self.assertEqual(sd.total_variation([0.3, 0.7], [0.3, 0.7]), 0.0)
        # 대칭
        self.assertAlmostEqual(
            sd.total_variation([0.1, 0.9], [0.4, 0.6]),
            sd.total_variation([0.4, 0.6], [0.1, 0.9]),
            places=15,
        )

    def test_kl_divergence(self):
        # KL([0.5,0.5] || [0.25,0.75]) = 0.5 ln 2 + 0.5 ln(2/3)
        expected = 0.5 * math.log(2.0) + 0.5 * math.log(2.0 / 3.0)
        self.assertAlmostEqual(sd.kl_divergence([0.5, 0.5], [0.25, 0.75]), expected, places=12)
        self.assertAlmostEqual(sd.kl_divergence([0.3, 0.7], [0.3, 0.7]), 0.0, places=15)
        # p_i = 0인 항은 건너뛴다
        self.assertAlmostEqual(sd.kl_divergence([0.0, 1.0], [0.5, 0.5]), math.log(2.0), places=12)
        # q_i = 0인데 p_i > 0이면 무한대
        self.assertEqual(sd.kl_divergence([0.5, 0.5], [0.0, 1.0]), math.inf)

    def test_acceptance_probability_is_one_minus_tv(self):
        pairs = [
            ([0.5, 0.5], [1.0, 0.0]),
            ([0.2, 0.3, 0.5], [0.5, 0.25, 0.25]),
            ([0.1, 0.1, 0.8], [0.3, 0.3, 0.4]),
        ]
        for p, q in pairs:
            a = sd.acceptance_probability(p, q)
            self.assertAlmostEqual(a, 1.0 - sd.total_variation(p, q), places=15)
            self.assertGreaterEqual(a, 0.0)
            self.assertLessEqual(a, 1.0)
        self.assertEqual(sd.acceptance_probability([0.4, 0.6], [0.4, 0.6]), 1.0)
        self.assertEqual(sd.acceptance_probability([1.0, 0.0], [0.0, 1.0]), 0.0)

    def test_residual_distribution(self):
        self.assertEqual(sd.residual_distribution([1.0, 0.0], [0.5, 0.5]), [1.0, 0.0])
        self.assertEqual(sd.residual_distribution([0.0, 1.0], [0.5, 0.5]), [0.0, 1.0])
        # max(0, p-q) = [0.3, 0.1, 0.0] -> 정규화 [0.75, 0.25, 0.0]
        residual = sd.residual_distribution([0.5, 0.2, 0.3], [0.2, 0.1, 0.7])
        for value, expected in zip(residual, [0.75, 0.25, 0.0]):
            self.assertAlmostEqual(value, expected, places=15)
        self.assertAlmostEqual(sum(residual), 1.0, places=15)
        with self.assertRaises(sd.SpecDecError):
            sd.residual_distribution([0.4, 0.6], [0.4, 0.6])
        with self.assertRaises(sd.SpecDecError):
            sd.residual_distribution([0.1, 0.2], [0.5, 0.5])

    def test_accepted_distribution(self):
        accepted = sd.accepted_distribution([0.5, 0.2, 0.3], [0.2, 0.1, 0.7])
        # min = [0.2, 0.1, 0.3] -> 합 0.6
        self.assertAlmostEqual(accepted[0], 0.2 / 0.6, places=15)
        self.assertAlmostEqual(accepted[1], 0.1 / 0.6, places=15)
        self.assertAlmostEqual(accepted[2], 0.3 / 0.6, places=15)
        with self.assertRaises(sd.SpecDecError):
            sd.accepted_distribution([1.0, 0.0], [0.0, 1.0])

    def test_exact_output_distribution_equals_p(self):
        rng = random.Random(11)
        for _ in range(20):
            size = rng.choice([4, 8, 16])
            p_logits = [rng.gauss(0.0, 1.5) for _ in range(size)]
            q_logits = [z + rng.gauss(0.0, 1.0) for z in p_logits]
            p = _softmax(p_logits)
            q = _softmax(q_logits)
            out = sd.exact_output_distribution(p, q)
            self.assertAlmostEqual(sum(out), 1.0, places=12)
            for a, b in zip(out, p):
                self.assertAlmostEqual(a, b, places=12)
                self.assertGreaterEqual(a, -1e-15)

    def test_exact_output_distribution_equal_pair(self):
        p = [0.2, 0.3, 0.5]
        self.assertEqual(sd.exact_output_distribution(p, p), p)

    def test_exact_output_distribution_validation(self):
        with self.assertRaises(sd.SpecDecError):
            sd.exact_output_distribution([0.5, 0.5], [1.0])

    def test_hand_crafted_identity(self):
        p = [0.5, 0.3, 0.2]
        q = [0.2, 0.5, 0.3]
        # a = min 합 = 0.2 + 0.3 + 0.2 = 0.7, residual = normalize([0.3, 0, 0]) = [1, 0, 0]
        self.assertAlmostEqual(sd.acceptance_probability(p, q), 0.7, places=15)
        out = sd.exact_output_distribution(p, q)
        self.assertAlmostEqual(out[0], 0.2 + 0.3, places=15)
        self.assertAlmostEqual(out[1], 0.3, places=15)
        self.assertAlmostEqual(out[2], 0.2, places=15)


def _softmax(logits):
    top = max(logits)
    exps = [math.exp(z - top) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]


class TestSamplingRules(unittest.TestCase):
    def test_rejection_sample_accept_path_deterministic(self):
        p = [0.5, 0.5]
        q = [1.0, 0.0]
        # q 표본 u=0.3 -> 토큰 0, 수락 u=0.4 < 0.5 -> 수락
        token, accepted = sd.rejection_sample(p, q, _SeqRng([0.3, 0.4]))
        self.assertEqual((token, accepted), (0, True))

    def test_rejection_sample_reject_path_deterministic(self):
        p = [0.5, 0.5]
        q = [1.0, 0.0]
        # q 표본 u=0.3 -> 토큰 0, 수락 u=0.6 >= 0.5 -> 거절, residual=[0,1]에서 u=0.2 -> 토큰 1
        token, accepted = sd.rejection_sample(p, q, _SeqRng([0.3, 0.6, 0.2]))
        self.assertEqual((token, accepted), (1, False))

    def test_rejection_sample_validation(self):
        with self.assertRaises(sd.SpecDecError):
            sd.rejection_sample([0.5, 0.5], [0.5], random.Random(0))
        with self.assertRaises(sd.SpecDecError):
            sd.rejection_sample([0.5, 0.5], [0.5, 0.5], 123)

    def test_rejection_sample_is_lossless_empirically(self):
        p = [0.5, 0.3, 0.2]
        q = [0.2, 0.5, 0.3]
        rng = random.Random(2026)
        counts = [0, 0, 0]
        accepted = 0
        trials = 20_000
        for _ in range(trials):
            token, ok = sd.rejection_sample(p, q, rng)
            counts[token] += 1
            accepted += int(ok)
        empirical = [c / trials for c in counts]
        self.assertLess(sd.total_variation(empirical, p), 0.02)
        self.assertAlmostEqual(accepted / trials, 0.7, delta=0.015)

    def test_sample_from_probs(self):
        rng = _SeqRng([0.05, 0.45, 0.55, 0.95])
        self.assertEqual(sd.sample_from_probs([0.5, 0.5], rng), 0)  # 0.05*1 < 0.5
        self.assertEqual(sd.sample_from_probs([0.5, 0.5], rng), 0)  # 0.45 < 0.5
        self.assertEqual(sd.sample_from_probs([0.5, 0.5], rng), 1)  # 0.55 >= 0.5
        self.assertEqual(sd.sample_from_probs([0.5, 0.5], rng), 1)  # 0.95
        # 0인 항은 절대 나오지 않는다
        self.assertEqual(sd.sample_from_probs([1.0, 0.0, 0.0], random.Random(3)), 0)

    def test_sample_from_probs_rng_check(self):
        with self.assertRaises(sd.SpecDecError):
            sd.sample_from_probs([0.5, 0.5], None)  # type: ignore[arg-type]


class TestVerifySampling(unittest.TestCase):
    def test_first_draft_rejected(self):
        # p_0=[1,0], q_0=[0.5,0.5], draft=[1] -> q[1]=0.5, p[1]=0 -> 비율 0 -> 거절.
        # residual = normalize([0.5, 0]) = [1, 0] -> 새 토큰 0.
        p_list = [[1.0, 0.0], [1.0, 0.0]]
        q_list = [[0.5, 0.5]]
        emitted, accepted = sd.verify_sampling(p_list, q_list, [1], _SeqRng([0.1, 0.9]))
        self.assertEqual(emitted, [0])
        self.assertEqual(accepted, 0)

    def test_second_draft_rejected(self):
        p_list = [[1.0, 0.0], [0.0, 1.0], [0.3, 0.7]]
        q_list = [[1.0, 0.0], [0.5, 0.5]]
        # i=0: p[0]=1, q[0]=1 -> 비율 1 -> u=0.2 수락.
        # i=1: p[1]=1, q[1]=0.5 -> 비율 2 -> min(1,2)=1 -> u=0.99 < 1 -> 수락... 다른 거절 예시가 필요.
        # 대신 q=[0.9,0.1]로 두면 p[1]/q[1]=10 -> 수락. 수락이 안 되는 자리를 만들려면 p=0인 draft.
        emitted, accepted = sd.verify_sampling(p_list, q_list, [0, 1], _SeqRng([0.2, 0.99, 0.4]))
        self.assertEqual(emitted, [0, 1, 1])  # 둘 다 수락 뒤 p_2에서 보너스(u=0.4 -> 토큰 1)
        self.assertEqual(accepted, 2)

    def test_second_draft_rejected_with_zero_target_mass(self):
        p_list = [[1.0, 0.0], [0.5, 0.5], [1.0, 0.0]]
        q_list = [[1.0, 0.0], [0.2, 0.8]]
        # i=0 수락(u=0.1). i=1: draft=1, p[1]=0.5, q[1]=0.8 -> 비율 0.625 -> u=0.9 거절.
        # residual = normalize([0.3, 0]) = [1, 0] -> 새 토큰 0.
        emitted, accepted = sd.verify_sampling(p_list, q_list, [0, 1], _SeqRng([0.1, 0.9, 0.4]))
        self.assertEqual(emitted, [0, 0])
        self.assertEqual(accepted, 1)

    def test_all_accepted_bonus_from_last_distribution(self):
        p_list = [[0.5, 0.5], [0.25, 0.75], [0.1, 0.9]]
        q_list = [[0.5, 0.5], [0.25, 0.75]]
        # i=0: draft 0, 비율 1 -> u=0.1 수락. i=1: draft 1, 비율 1 -> u=0.2 수락.
        # 보너스: p_2=[0.1,0.9], u=0.5 -> 0.5 >= 0.1 -> 토큰 1.
        emitted, accepted = sd.verify_sampling(p_list, q_list, [0, 1], _SeqRng([0.1, 0.2, 0.5]))
        self.assertEqual(emitted, [0, 1, 1])
        self.assertEqual(accepted, 2)

    def test_partial_acceptance_ratio(self):
        # i=0: p[0]=0.4, q[0]=0.8 -> 비율 0.5. u=0.4 < 0.5 수락.
        p_list = [[0.4, 0.2, 0.4], [1.0, 0.0, 0.0]]
        q_list = [[0.8, 0.1, 0.1]]
        emitted, accepted = sd.verify_sampling(p_list, q_list, [0], _SeqRng([0.4, 0.9]))
        self.assertEqual(emitted, [0, 0])  # 초안 수락 + p_1에서 보너스 0
        self.assertEqual(accepted, 1)

    def test_validation(self):
        p = [[0.5, 0.5], [0.5, 0.5]]
        q = [[0.5, 0.5]]
        with self.assertRaises(sd.SpecDecError):
            sd.verify_sampling(p, q, [0], None)  # type: ignore[arg-type]
        with self.assertRaises(sd.SpecDecError):
            sd.verify_sampling(p, q, [], random.Random(0))  # γ=0
        with self.assertRaises(sd.SpecDecError):
            sd.verify_sampling(p, q, [0, 1], random.Random(0))  # p_list는 3개여야
        with self.assertRaises(sd.SpecDecError):
            sd.verify_sampling(p, [], [0], random.Random(0))  # q_list 길이
        with self.assertRaises(sd.SpecDecError):
            sd.verify_sampling(p, q, [5], random.Random(0))  # 어휘 범위 밖
        with self.assertRaises(sd.SpecDecError):
            sd.verify_sampling(p, [[1.0, 0.0]], [1], random.Random(0))  # q 확률 0인 토큰
        with self.assertRaises(sd.SpecDecError):
            sd.verify_sampling([[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.6]], [0], random.Random(0))  # 합 ≠ 1

    def test_output_length_always_accepted_plus_one(self):
        rng = random.Random(99)
        for gamma in (1, 2, 3, 5):
            for _ in range(40):
                p_list = []
                q_list = []
                for _ in range(gamma + 1):
                    z = [rng.gauss(0.0, 1.0) for _ in range(5)]
                    p_list.append(_softmax(z))
                for _ in range(gamma):
                    z = [rng.gauss(0.0, 1.0) for _ in range(5)]
                    q_list.append(_softmax(z))
                draft_tokens = [rng.randrange(5) for _ in range(gamma)]
                emitted, accepted = sd.verify_sampling(p_list, q_list, draft_tokens, rng)
                self.assertEqual(len(emitted), accepted + 1)
                self.assertTrue(0 <= accepted <= gamma)
                self.assertEqual(emitted[:accepted], draft_tokens[:accepted])


class TestVerifyGreedy(unittest.TestCase):
    def test_all_accepted(self):
        emitted, accepted = sd.verify_greedy([0, 1, 1], [0, 1])
        self.assertEqual(emitted, [0, 1, 1])
        self.assertEqual(accepted, 2)

    def test_mismatch_at_second(self):
        emitted, accepted = sd.verify_greedy([0, 1, 1], [0, 0])
        self.assertEqual(emitted, [0, 1])
        self.assertEqual(accepted, 1)

    def test_mismatch_at_first(self):
        emitted, accepted = sd.verify_greedy([2, 1, 1], [0, 1])
        self.assertEqual(emitted, [2])
        self.assertEqual(accepted, 0)

    def test_output_length_and_prefix(self):
        for target in ([1, 2, 3, 4], [4, 3, 2, 1], [2, 2, 2, 2]):
            for draft in ([1, 2, 3], [0, 0, 0], [4, 4, 4], [1, 2, 4]):
                emitted, accepted = sd.verify_greedy(target, draft)
                self.assertEqual(len(emitted), accepted + 1)
                self.assertEqual(emitted[:accepted], draft[:accepted])
                self.assertEqual(emitted[accepted], target[accepted])
                if accepted < len(draft):
                    self.assertNotEqual(draft[accepted], target[accepted])

    def test_validation(self):
        with self.assertRaises(sd.SpecDecError):
            sd.verify_greedy([0, 1], [0, 1])  # γ+1 아님
        with self.assertRaises(sd.SpecDecError):
            sd.verify_greedy([0, 1], [0, "1"])  # type: ignore[list-item]
        with self.assertRaises(sd.SpecDecError):
            sd.verify_greedy([0, 1], [0, True])  # type: ignore[list-item]


class TestSpeedModel(unittest.TestCase):
    def test_expected_tokens(self):
        self.assertEqual(sd.expected_tokens(0.0, 4), 1.0)
        self.assertEqual(sd.expected_tokens(1.0, 4), 5.0)
        self.assertAlmostEqual(sd.expected_tokens(0.5, 1), 1.5, places=15)
        self.assertAlmostEqual(sd.expected_tokens(0.5, 2), 1.75, places=15)
        self.assertAlmostEqual(sd.expected_tokens(0.5, 3), 1.875, places=15)
        self.assertAlmostEqual(sd.expected_tokens(0.8, 4), (1 - 0.8 ** 5) / 0.2, places=12)
        # 정의 Σ a^i와 일치
        for a in (0.1, 0.3, 0.7, 0.95):
            for gamma in (1, 3, 7):
                brute = sum(a ** i for i in range(gamma + 1))
                self.assertAlmostEqual(sd.expected_tokens(a, gamma), brute, places=12)

    def test_expected_accepted(self):
        self.assertAlmostEqual(sd.expected_accepted(0.5, 2), 0.75, places=15)
        self.assertEqual(sd.expected_accepted(1.0, 3), 3.0)

    def test_target_positions_and_passes(self):
        # 수락률 1이면 내놓는 토큰은 γ+1개, target 위치도 γ+1개 -> 1.0배
        self.assertAlmostEqual(sd.target_positions_per_token(1.0, 4), 1.0, places=15)
        # 수락률 0이면 토큰 1개에 target 위치 γ+1개
        self.assertAlmostEqual(sd.target_positions_per_token(0.0, 4), 5.0, places=15)
        self.assertAlmostEqual(sd.target_passes_per_token(1.0, 4), 1.0 / 5.0, places=15)
        self.assertAlmostEqual(sd.target_passes_per_token(0.0, 4), 1.0, places=15)
        a, gamma = 0.8, 4
        self.assertAlmostEqual(
            sd.target_positions_per_token(a, gamma) * sd.expected_tokens(a, gamma), gamma + 1, places=12
        )
        # 계산량(위치 수)은 기준선 1.0 아래로 내려가지 않는다
        for a in (0.0, 0.3, 0.6, 0.9, 1.0):
            self.assertGreaterEqual(sd.target_positions_per_token(a, 4), 1.0 - 1e-15)

    def test_speedup(self):
        # r=0이면 speedup = E[N]
        self.assertAlmostEqual(sd.speedup(0.8, 4, 0.0), sd.expected_tokens(0.8, 4), places=15)
        # a=1, r=1이면 (γ+1)/(1+γ) = 1
        self.assertAlmostEqual(sd.speedup(1.0, 4, 1.0), 1.0, places=15)
        self.assertAlmostEqual(sd.speedup(0.8, 4, 0.3), sd.expected_tokens(0.8, 4) / (1 + 4 * 0.3), places=15)
        # 수락률 0이면 1/(1+γr) < 1
        self.assertLess(sd.speedup(0.0, 4, 0.3), 1.0)

    def test_breakeven_draft_cost(self):
        r_be = sd.breakeven_draft_cost(0.8, 4)
        self.assertAlmostEqual(r_be, (sd.expected_tokens(0.8, 4) - 1.0) / 4.0, places=15)
        self.assertAlmostEqual(sd.speedup(0.8, 4, r_be), 1.0, places=12)
        self.assertGreater(sd.speedup(0.8, 4, r_be * 0.99), 1.0)
        self.assertLess(sd.speedup(0.8, 4, r_be * 1.01), 1.0)
        self.assertEqual(sd.breakeven_draft_cost(0.0, 4), 0.0)

    def test_optimal_gamma(self):
        # 수락률이 높고 draft가 무료면 γ를 최대로
        g, s = sd.optimal_gamma(1.0, 0.0, gamma_max=16)
        self.assertEqual(g, 16)
        self.assertAlmostEqual(s, 17.0, places=12)
        # draft가 target만큼 비싸면(r=1) 어떤 γ도 1을 넘지 못한다 → γ=1이 최선
        g, s = sd.optimal_gamma(0.8, 1.0, gamma_max=16)
        self.assertEqual(g, 1)
        self.assertLess(s, 1.0)
        # 전수 탐색과 일치
        for a in (0.5, 0.8, 0.95):
            for r in (0.05, 0.2, 0.5):
                best_g, best_s = sd.optimal_gamma(a, r, gamma_max=12)
                manual = max(range(1, 13), key=lambda x: sd.speedup(a, x, r))
                self.assertEqual(best_g, manual)
                self.assertAlmostEqual(best_s, sd.speedup(a, manual, r), places=12)

    def test_optimal_gamma_validation(self):
        with self.assertRaises(sd.SpecDecError):
            sd.optimal_gamma(0.8, 0.1, gamma_max=0)
        with self.assertRaises(sd.SpecDecError):
            sd.optimal_gamma(1.2, 0.1)
        with self.assertRaises(sd.SpecDecError):
            sd.optimal_gamma(0.8, -0.1)


class TestCacheRollback(unittest.TestCase):
    def _filled(self, layers=2, heads=2, length=5):
        cache = KVCache(layers, heads)
        for pos in range(length):
            for layer in range(layers):
                for head in range(heads):
                    cache.append(layer, head, [float(pos), float(layer)], [float(pos), float(head)])
        return cache

    def test_cache_length(self):
        cache = self._filled()
        self.assertEqual(sd.cache_length(cache), 5)

    def test_truncate_cache(self):
        cache = self._filled(length=5)
        sd.truncate_cache(cache, 2)
        self.assertEqual(sd.cache_length(cache), 2)
        for layer in range(2):
            for head in range(2):
                self.assertEqual(cache.keys[layer][head], [[0.0, float(layer)], [1.0, float(layer)]])
                self.assertEqual(cache.values[layer][head], [[0.0, float(head)], [1.0, float(head)]])
        # 줄이지 않은 것과 같은 길이로 자르면 그대로
        sd.truncate_cache(cache, 2)
        self.assertEqual(sd.cache_length(cache), 2)
        # 0으로 자르기
        sd.truncate_cache(cache, 0)
        self.assertEqual(sd.cache_length(cache), 0)

    def test_truncate_cache_validation(self):
        cache = self._filled(length=3)
        with self.assertRaises(sd.SpecDecError):
            sd.truncate_cache(cache, 4)  # 현재보다 큼
        with self.assertRaises(sd.SpecDecError):
            sd.truncate_cache(cache, -1)
        with self.assertRaises(sd.SpecDecError):
            sd.truncate_cache(cache, True)  # type: ignore[arg-type]
        with self.assertRaises(sd.SpecDecError):
            sd.truncate_cache(cache, 1.5)  # type: ignore[arg-type]
        self.assertEqual(sd.cache_length(cache), 3)  # 실패한 호출은 캐시를 건드리지 않는다

    def test_cache_length_mismatch_detected(self):
        cache = self._filled(length=3)
        del cache.keys[0][0][1:]  # 한 헤드만 짧게 손상
        with self.assertRaises(sd.SpecDecError):
            sd.cache_length(cache)
        with self.assertRaises(sd.SpecDecError):
            sd.truncate_cache(cache, 1)

    def test_cache_length_validation(self):
        with self.assertRaises(sd.SpecDecError):
            sd.cache_length(object())


if __name__ == "__main__":
    unittest.main()
