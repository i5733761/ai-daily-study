"""Day 20 - ppo.py 단위 테스트 (표준 라이브러리만).

    python3 -m pytest day20/test_ppo.py -q
    python3 -m unittest discover -s day20 -t . -v
"""

from __future__ import annotations

import math
import random
import unittest

try:  # 패키지로 import 될 때
    from . import ppo
except ImportError:  # 폴더 안에서 단독 실행될 때
    import ppo  # type: ignore[no-redef]


def _logits(n_prompts, n_responses, seed=0, scale=0.6):
    rng = random.Random(seed)
    return [[rng.gauss(0.0, scale) for _ in range(n_responses)] for _ in range(n_prompts)]


def _probs_and_logs(logits):
    return [ppo.softmax(r) for r in logits], [ppo.log_softmax(r) for r in logits]


# ---------------------------------------------------------------------------
# 수학 도우미 · 검증
# ---------------------------------------------------------------------------
class TestMathHelpers(unittest.TestCase):
    def test_sigmoid_known_and_symmetry(self):
        self.assertAlmostEqual(ppo.sigmoid(0.0), 0.5)
        self.assertAlmostEqual(ppo.sigmoid(1.0), 0.7310585786300049, places=12)
        self.assertAlmostEqual(ppo.sigmoid(-1.0), 1.0 - ppo.sigmoid(1.0), places=12)
        self.assertAlmostEqual(ppo.sigmoid(2.5) + ppo.sigmoid(-2.5), 1.0, places=12)

    def test_sigmoid_extreme_stability(self):
        self.assertEqual(ppo.sigmoid(1000.0), 1.0)
        self.assertEqual(ppo.sigmoid(-1000.0), 0.0)
        self.assertGreater(ppo.sigmoid(-700.0), 0.0)

    def test_logsumexp_and_softmax(self):
        vals = [1.0, 2.0, -3.0]
        lse = ppo.logsumexp(vals)
        self.assertAlmostEqual(lse, math.log(sum(math.exp(v) for v in vals)), places=12)
        ls = ppo.log_softmax(vals)
        self.assertAlmostEqual(ppo.logsumexp(ls), 0.0, places=12)
        pr = ppo.softmax(vals)
        self.assertAlmostEqual(sum(pr), 1.0, places=12)
        for a, b in zip(pr, [math.exp(v) / sum(math.exp(x) for x in vals) for v in vals]):
            self.assertAlmostEqual(a, b, places=12)

    def test_log_softmax_shift_invariance_and_large_logits(self):
        base = [1.0, 2.0, 3.0]
        shifted = [v + 1000.0 for v in base]
        a, b = ppo.log_softmax(base), ppo.log_softmax(shifted)
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=10)
        p = ppo.softmax(shifted)
        self.assertAlmostEqual(sum(p), 1.0, places=12)
        self.assertTrue(all(v >= 0.0 for v in p))

    def test_softmax_temperature_zero_gives_uniform(self):
        p = ppo.softmax([0.0, 0.0, 0.0, 0.0])
        for v in p:
            self.assertAlmostEqual(v, 0.25, places=12)

    def test_kl_divergence_hand_values(self):
        p = [0.5, 0.5]
        q = [0.25, 0.75]
        expected = 0.5 * math.log(0.5 / 0.25) + 0.5 * math.log(0.5 / 0.75)
        self.assertAlmostEqual(ppo.kl_divergence(p, q), expected, places=12)
        self.assertEqual(ppo.kl_divergence(p, p), 0.0)
        self.assertGreater(ppo.kl_divergence([0.9, 0.1], [0.5, 0.5]), 0.0)

    def test_kl_divergence_zero_probability_handling(self):
        self.assertAlmostEqual(ppo.kl_divergence([0.0, 1.0], [0.3, 0.7]), math.log(1.0 / 0.7), places=12)
        with self.assertRaises(ppo.PPOError):
            ppo.kl_divergence([0.5, 0.5], [0.0, 1.0])

    def test_kl_divergence_errors(self):
        with self.assertRaises(ppo.PPOError):
            ppo.kl_divergence([0.5, 0.5], [1.0])
        with self.assertRaises(ppo.PPOError):
            ppo.kl_divergence([-0.1, 1.1], [0.5, 0.5])
        with self.assertRaises(ppo.PPOError):
            ppo.kl_divergence([], [])

    def test_total_variation(self):
        self.assertEqual(ppo.total_variation([0.5, 0.5], [0.5, 0.5]), 0.0)
        self.assertAlmostEqual(ppo.total_variation([1.0, 0.0], [0.0, 1.0]), 1.0)
        self.assertAlmostEqual(ppo.total_variation([0.5, 0.5], [0.75, 0.25]), 0.25)
        self.assertAlmostEqual(ppo.total_variation([0.2, 0.8], [0.6, 0.4]),
                               ppo.total_variation([0.6, 0.4], [0.2, 0.8]))

    def test_entropy(self):
        self.assertAlmostEqual(ppo.entropy([0.25] * 4), math.log(4.0), places=12)
        self.assertEqual(ppo.entropy([1.0, 0.0]), 0.0)
        self.assertAlmostEqual(ppo.entropy([0.5, 0.5]), math.log(2.0), places=12)
        with self.assertRaises(ppo.PPOError):
            ppo.entropy([-0.5, 1.5])

    def test_mean_and_stdev(self):
        self.assertAlmostEqual(ppo.mean([1.0, 2.0, 3.0]), 2.0)
        self.assertAlmostEqual(ppo.stdev([1.0, 3.0]), math.sqrt(2.0))
        self.assertEqual(ppo.stdev([5.0]), 0.0)
        with self.assertRaises(ppo.PPOError):
            ppo.mean([])

    def test_check_clip_eps(self):
        self.assertIsNone(ppo.check_clip_eps(None))
        self.assertEqual(ppo.check_clip_eps(0), 0.0)
        self.assertEqual(ppo.check_clip_eps(0.2), 0.2)
        with self.assertRaises(ppo.PPOError):
            ppo.check_clip_eps(-0.1)
        with self.assertRaises(ppo.PPOError):
            ppo.check_clip_eps(float("nan"))
        with self.assertRaises(ppo.PPOError):
            ppo.check_clip_eps(True)  # type: ignore[arg-type]

    def test_check_int_helpers(self):
        self.assertEqual(ppo.check_positive_int(3, "n"), 3)
        self.assertEqual(ppo.check_nonnegative_int(0, "n"), 0)
        for bad in (0, -1, True, 1.5, "3"):
            with self.assertRaises(ppo.PPOError):
                ppo.check_positive_int(bad, "n")
        for bad in (-1, True, 1.5, "0"):
            with self.assertRaises(ppo.PPOError):
                ppo.check_nonnegative_int(bad, "n")

    def test_check_vector_and_matrix(self):
        self.assertEqual(ppo.check_vector([1, 2.5], "v"), [1.0, 2.5])
        with self.assertRaises(ppo.PPOError):
            ppo.check_vector([], "v")
        self.assertEqual(ppo.check_vector([], "v", allow_empty=True), [])
        with self.assertRaises(ppo.PPOError):
            ppo.check_vector([1.0, float("inf")], "v")
        with self.assertRaises(ppo.PPOError):
            ppo.check_vector([1.0, 2.0], "v", length=3)
        self.assertEqual(ppo.check_matrix([[1, 2], [3, 4]], "m"), [[1.0, 2.0], [3.0, 4.0]])
        with self.assertRaises(ppo.PPOError):
            ppo.check_matrix([[1, 2], [3]], "m")
        with self.assertRaises(ppo.PPOError):
            ppo.check_matrix([], "m")

    def test_check_beta_gamma_lam(self):
        self.assertEqual(ppo.check_beta(0.5), 0.5)
        with self.assertRaises(ppo.PPOError):
            ppo.check_beta(0.0)
        self.assertEqual(ppo.check_beta(0.0, allow_zero=True), 0.0)
        with self.assertRaises(ppo.PPOError):
            ppo.check_beta(-0.2)
        with self.assertRaises(ppo.PPOError):
            ppo.check_gamma(0.0)
        with self.assertRaises(ppo.PPOError):
            ppo.check_gamma(1.1)
        self.assertEqual(ppo.check_gamma(1.0), 1.0)
        with self.assertRaises(ppo.PPOError):
            ppo.check_lam(-0.01)
        with self.assertRaises(ppo.PPOError):
            ppo.check_lam(1.01)
        self.assertEqual(ppo.check_lam(0.0), 0.0)


# ---------------------------------------------------------------------------
# PPO-Clip 핵심 함수
# ---------------------------------------------------------------------------
class TestPPOCore(unittest.TestCase):
    def test_policy_ratio(self):
        self.assertAlmostEqual(ppo.policy_ratio(math.log(0.6), math.log(0.3)), 2.0, places=12)
        self.assertEqual(ppo.policy_ratio(-1.0, -1.0), 1.0)

    def test_clip_policy_ratio(self):
        self.assertEqual(ppo.clip_policy_ratio(1.5, 0.2), 1.2)
        self.assertEqual(ppo.clip_policy_ratio(0.5, 0.2), 0.8)
        self.assertEqual(ppo.clip_policy_ratio(1.1, 0.2), 1.1)
        self.assertEqual(ppo.clip_policy_ratio(1.2, 0.2), 1.2)
        self.assertEqual(ppo.clip_policy_ratio(5.0, None), 5.0)
        self.assertEqual(ppo.clip_policy_ratio(3.0, 0.0), 1.0)
        with self.assertRaises(ppo.PPOError):
            ppo.clip_policy_ratio(1.0, -0.2)

    def test_clipped_surrogate_positive_advantage(self):
        self.assertAlmostEqual(ppo.clipped_surrogate(1.5, 1.0, 0.2), 1.2)
        self.assertAlmostEqual(ppo.clipped_surrogate(1.1, 1.0, 0.2), 1.1)
        self.assertAlmostEqual(ppo.clipped_surrogate(0.5, 1.0, 0.2), 0.5)
        self.assertAlmostEqual(ppo.clipped_surrogate(0.5, 1.0, 0.2), 0.5)  # lower bound is not active for A>0
        self.assertAlmostEqual(ppo.clipped_surrogate(1.5, 1.0, None), 1.5)

    def test_clipped_surrogate_negative_advantage(self):
        self.assertAlmostEqual(ppo.clipped_surrogate(0.5, -1.0, 0.2), -0.8)
        self.assertAlmostEqual(ppo.clipped_surrogate(0.9, -1.0, 0.2), -0.9)
        self.assertAlmostEqual(ppo.clipped_surrogate(1.5, -1.0, 0.2), -1.5)
        self.assertAlmostEqual(ppo.clipped_surrogate(0.5, -1.0, None), -0.5)
        self.assertAlmostEqual(ppo.clipped_surrogate(1.5, 0.0, 0.2), 0.0)

    def test_clipped_surrogate_is_min_of_two_terms(self):
        rng = random.Random(3)
        for _ in range(200):
            rho = rng.uniform(0.01, 3.0)
            adv = rng.uniform(-3.0, 3.0)
            eps = rng.choice([0.05, 0.2, 0.5])
            a = rho * adv
            b = ppo.clip_policy_ratio(rho, eps) * adv
            self.assertAlmostEqual(ppo.clipped_surrogate(rho, adv, eps), min(a, b), places=12)

    def test_is_clipped_conditions(self):
        self.assertTrue(ppo.is_clipped(1.25, 1.0, 0.2))
        self.assertFalse(ppo.is_clipped(1.2, 1.0, 0.2))  # 경계는 unclipped
        self.assertFalse(ppo.is_clipped(1.25, -1.0, 0.2))
        self.assertTrue(ppo.is_clipped(0.7, -1.0, 0.2))
        self.assertFalse(ppo.is_clipped(0.8, -1.0, 0.2))
        self.assertFalse(ppo.is_clipped(2.0, 0.0, 0.2))
        self.assertFalse(ppo.is_clipped(10.0, 1.0, None))
        self.assertFalse(ppo.is_clipped(1.0, 1.0, 0.0))
        self.assertTrue(ppo.is_clipped(1.0001, 1.0, 0.0))

    def test_ppo_logprob_coeff(self):
        self.assertAlmostEqual(ppo.ppo_logprob_coeff(1.1, 2.0, 0.2), -2.2)
        self.assertAlmostEqual(ppo.ppo_logprob_coeff(0.9, -2.0, 0.2), 1.8)  # −ρA = +1.8 (unclipped)
        self.assertEqual(ppo.ppo_logprob_coeff(1.5, 2.0, 0.2), 0.0)
        self.assertEqual(ppo.ppo_logprob_coeff(0.7, -2.0, 0.2), 0.0)
        self.assertAlmostEqual(ppo.ppo_logprob_coeff(2.0, 1.5, None), -3.0)

    def test_approx_kl_k3_properties(self):
        self.assertEqual(ppo.approx_kl_from_ratio(1.0), 0.0)
        for rho in (0.5, 0.8, 1.2, 1.5, 2.0):
            self.assertGreaterEqual(ppo.approx_kl_from_ratio(rho), 0.0)
        small = 1e-4
        self.assertAlmostEqual(ppo.approx_kl_from_ratio(math.exp(small)), 0.5 * small * small, places=12)
        self.assertAlmostEqual(ppo.approx_kl(0.3, 0.1), ppo.approx_kl_from_ratio(math.exp(0.2)), places=12)
        with self.assertRaises(ppo.PPOError):
            ppo.approx_kl_from_ratio(0.0)
        with self.assertRaises(ppo.PPOError):
            ppo.approx_kl_from_ratio(-1.0)

    def test_entropy_grad_matches_finite_difference(self):
        logits = _logits(1, 5, seed=11)[0]
        probs = ppo.softmax(logits)
        grad = ppo.entropy_grad(probs)
        for k in range(5):
            h = 1e-6
            up = list(logits)
            dn = list(logits)
            up[k] += h
            dn[k] -= h
            num = (ppo.entropy(ppo.softmax(up)) - ppo.entropy(ppo.softmax(dn))) / (2 * h)
            self.assertAlmostEqual(num, grad[k], places=5)

    def test_kl_to_ref_grad_matches_finite_difference(self):
        logits = _logits(1, 4, seed=12)[0]
        ref = _logits(1, 4, seed=13)[0]
        ref_probs = ppo.softmax(ref)
        probs = ppo.softmax(logits)
        grad = ppo.kl_to_ref_grad(probs, ppo.log_softmax(ref))
        for k in range(4):
            h = 1e-6
            up = list(logits)
            dn = list(logits)
            up[k] += h
            dn[k] -= h
            num = (ppo.kl_divergence(ppo.softmax(up), ref_probs) - ppo.kl_divergence(ppo.softmax(dn), ref_probs)) / (2 * h)
            self.assertAlmostEqual(num, grad[k], places=5)

    def test_kl_to_ref_grad_row_sum_zero_and_nonnegative_kl_grad(self):
        probs = ppo.softmax(_logits(1, 4, seed=14)[0])
        ref_lp = ppo.log_softmax(_logits(1, 4, seed=15)[0])
        grad = ppo.kl_to_ref_grad(probs, ref_lp)
        self.assertAlmostEqual(sum(grad), 0.0, places=10)
        # KL이 최소인 곳(probs == ref)에서는 기울기가 0
        same_lp = [math.log(p) for p in probs]
        grad0 = ppo.kl_to_ref_grad(probs, same_lp)
        self.assertAlmostEqual(sum(abs(v) for v in grad0), 0.0, places=9)

    def _samples(self, n_prompts, n_responses, n, seed):
        rng = random.Random(seed)
        return [(rng.randrange(n_prompts), rng.randrange(n_responses), rng.gauss(0.0, 1.0)) for _ in range(n)]

    def test_ppo_clip_grad_matches_finite_difference(self):
        for clip_eps, entropy_coef in ((0.2, 0.0), (None, 0.0), (0.2, 0.1), (0.0, 0.05)):
            logits = _logits(3, 4, seed=21)
            old_logits = _logits(3, 4, seed=22)
            old_lp = [ppo.log_softmax(r) for r in old_logits]
            samples = self._samples(3, 4, 40, seed=23)
            probs, lp = _probs_and_logs(logits)
            res = ppo.ppo_clip_grad(probs, lp, old_lp, samples, clip_eps, entropy_coef=entropy_coef)
            grad = res["grad"]
            for p in range(3):
                for k in range(4):
                    h = 1e-6
                    up = [row[:] for row in logits]
                    dn = [row[:] for row in logits]
                    up[p][k] += h
                    dn[p][k] -= h
                    pu, lu = _probs_and_logs(up)
                    pd, ld = _probs_and_logs(dn)
                    l_up = ppo.ppo_clip_loss(pu, lu, old_lp, samples, clip_eps, entropy_coef=entropy_coef)
                    l_dn = ppo.ppo_clip_loss(pd, ld, old_lp, samples, clip_eps, entropy_coef=entropy_coef)
                    num = (l_up - l_dn) / (2 * h)
                    self.assertAlmostEqual(num, grad[p][k], places=5, msg=f"eps={clip_eps} ec={entropy_coef} ({p},{k})")
            self.assertAlmostEqual(res["loss"], ppo.ppo_clip_loss(probs, lp, old_lp, samples, clip_eps, entropy_coef=entropy_coef), places=12)

    def test_ppo_clip_grad_unclipped_equals_policy_gradient(self):
        logits = _logits(2, 3, seed=31)
        old_lp = [ppo.log_softmax(r) for r in logits]  # old == current → ρ=1
        samples = self._samples(2, 3, 30, seed=32)
        probs, lp = _probs_and_logs(logits)
        res = ppo.ppo_clip_grad(probs, lp, old_lp, samples, 0.2)
        n = len(samples)
        for p in range(2):
            for k in range(3):
                total = 0.0
                for sp, sa, adv in samples:
                    if sp != p:
                        continue
                    total += -adv * ((1.0 if sa == k else 0.0) - probs[p][k])
                self.assertAlmostEqual(res["grad"][p][k], total / n, places=10)
        self.assertEqual(res["clip_fraction"], 0.0)
        self.assertAlmostEqual(res["mean_ratio"], 1.0, places=12)

    def test_ppo_clip_grad_clipped_sample_has_zero_coefficient(self):
        logits = [[0.0, 0.0]]  # p = [0.5, 0.5]
        old_lp = [[math.log(0.25), math.log(0.75)]]  # action 0: ρ = 0.5/0.25 = 2 > 1.2
        lp = [ppo.log_softmax(logits[0])]
        probs = [ppo.softmax(logits[0])]
        samples = [(0, 0, 1.0)]  # Â>0, clipped
        res = ppo.ppo_clip_grad(probs, lp, old_lp, samples, 0.2)
        self.assertEqual(res["clip_fraction"], 1.0)
        for v in res["grad"][0]:
            self.assertAlmostEqual(v, 0.0, places=12)
        res_unclipped = ppo.ppo_clip_grad(probs, lp, old_lp, samples, None)
        self.assertNotAlmostEqual(sum(abs(v) for v in res_unclipped["grad"][0]), 0.0)

    def test_ppo_clip_loss_entropy_only(self):
        logits = _logits(2, 4, seed=33)
        probs, lp = _probs_and_logs(logits)
        old_lp = lp
        samples = [(0, 0, 0.0)]
        loss = ppo.ppo_clip_loss(probs, lp, old_lp, samples, 0.2, entropy_coef=0.7)
        mean_h = sum(ppo.entropy(r) for r in probs) / 2
        self.assertAlmostEqual(loss, -0.7 * mean_h, places=12)

    def test_ppo_batch_diagnostics_split_by_advantage_sign(self):
        old_lp = [[math.log(0.5), math.log(0.5)]]
        lp = [[math.log(0.7), math.log(0.3)]]  # action 0: ρ=1.4 (>1.2), action 1: ρ=0.6 (<0.8)
        samples = [(0, 0, 1.0), (0, 0, 1.0), (0, 1, -1.0), (0, 1, -1.0), (0, 0, 0.0)]
        diag = ppo.ppo_batch_diagnostics(lp, old_lp, samples, 0.2)
        self.assertAlmostEqual(diag["clip_fraction"], 0.8)
        self.assertAlmostEqual(diag["clipped_positive_fraction"], 0.4)
        self.assertAlmostEqual(diag["clipped_negative_fraction"], 0.4)
        self.assertAlmostEqual(diag["mean_ratio"], (2 * 1.4 + 2 * 0.6 + 1.4) / 5, places=12)
        self.assertAlmostEqual(diag["max_abs_log_ratio"], abs(math.log(0.6)), places=12)
        expected_k3 = (2 * ppo.approx_kl_from_ratio(1.4) + 2 * ppo.approx_kl_from_ratio(0.6) + ppo.approx_kl_from_ratio(1.4)) / 5
        self.assertAlmostEqual(diag["mean_approx_kl"], expected_k3, places=12)

    def test_ppo_batch_diagnostics_no_clip_when_none(self):
        old_lp = [[0.0, 0.0]]
        lp = [[2.0, -2.0]]
        diag = ppo.ppo_batch_diagnostics(lp, old_lp, [(0, 0, 1.0)], None)
        self.assertEqual(diag["clip_fraction"], 0.0)
        self.assertAlmostEqual(diag["max_abs_log_ratio"], 2.0)

    def test_ppo_clip_grad_errors(self):
        probs = [[0.5, 0.5]]
        lp = [[math.log(0.5), math.log(0.5)]]
        with self.assertRaises(ppo.PPOError):
            ppo.ppo_clip_grad(probs, lp, lp, [], 0.2)
        with self.assertRaises(ppo.PPOError):
            ppo.ppo_clip_grad(probs, lp, lp, [(1, 0, 1.0)], 0.2)
        with self.assertRaises(ppo.PPOError):
            ppo.ppo_clip_grad(probs, lp, lp, [(0, 2, 1.0)], 0.2)
        with self.assertRaises(ppo.PPOError):
            ppo.ppo_clip_grad(probs, lp, [[0.0]], [(0, 0, 1.0)], 0.2)
        with self.assertRaises(ppo.PPOError):
            ppo.ppo_clip_grad(probs, lp, lp, [(0, 0, 1.0)], 0.2, entropy_coef=-0.1)
        with self.assertRaises(ppo.PPOError):
            ppo.ppo_clip_grad(probs, lp, lp, [(0, 0, float("nan"))], 0.2)


class TestAdam(unittest.TestCase):
    def test_first_step_moves_by_lr_for_nonzero_grad(self):
        opt = ppo.AdamOptimizer(2, lr=0.1)
        out = opt.step([1.0, 2.0], [0.5, -2.0])
        self.assertAlmostEqual(out[0], 1.0 - 0.1, places=7)
        self.assertAlmostEqual(out[1], 2.0 + 0.1, places=7)

    def test_zero_grad_leaves_params(self):
        opt = ppo.AdamOptimizer(3, lr=0.1)
        out = opt.step([1.0, 2.0, 3.0], [0.0, 0.0, 0.0])
        self.assertEqual(out, [1.0, 2.0, 3.0])
        self.assertEqual(opt.t, 1)

    def test_matches_reference_formula_two_steps(self):
        opt = ppo.AdamOptimizer(1, lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8)
        p = opt.step([1.0], [0.5])
        m = 0.05
        v = 0.00025
        p1 = 1.0 - 0.1 * (m / 0.1) / (math.sqrt(v / 0.001) + 1e-8)
        self.assertAlmostEqual(p[0], p1, places=10)
        p = opt.step(p, [-0.25])
        m = 0.9 * m + 0.1 * -0.25
        v = 0.999 * v + 0.001 * 0.0625
        p2 = p1 - 0.1 * (m / (1 - 0.9 ** 2)) / (math.sqrt(v / (1 - 0.999 ** 2)) + 1e-8)
        self.assertAlmostEqual(p[0], p2, places=10)

    def test_errors(self):
        with self.assertRaises(ppo.PPOError):
            ppo.AdamOptimizer(0)
        with self.assertRaises(ppo.PPOError):
            ppo.AdamOptimizer(2, lr=0.0)
        with self.assertRaises(ppo.PPOError):
            ppo.AdamOptimizer(2, beta1=1.0)
        opt = ppo.AdamOptimizer(2)
        with self.assertRaises(ppo.PPOError):
            opt.step([1.0], [0.0, 0.0])


# ---------------------------------------------------------------------------
# Tabular 정책 · bandit
# ---------------------------------------------------------------------------
class TestTabularBandit(unittest.TestCase):
    def test_tabular_policy_basics(self):
        pol = ppo.TabularPolicy([[0.0, 0.0, 0.0], [1.0, -1.0, 0.0]])
        probs = pol.probs()
        self.assertEqual(pol.n_prompts, 2)
        self.assertEqual(pol.n_responses, 3)
        for row in probs:
            self.assertAlmostEqual(sum(row), 1.0, places=12)
        self.assertAlmostEqual(pol.entropy(), (math.log(3) + ppo.entropy(probs[1])) / 2, places=12)
        lp = pol.log_probs()
        for pr, l in zip(probs[0], lp[0]):
            self.assertAlmostEqual(math.log(pr), l, places=12)

    def test_tabular_policy_copy_flatten_roundtrip(self):
        pol = ppo.TabularPolicy(_logits(2, 3, seed=41))
        cp = pol.copy()
        cp.logits[0][0] += 5.0
        self.assertNotAlmostEqual(pol.logits[0][0], cp.logits[0][0])
        rt = ppo.TabularPolicy.from_flat(pol.flatten(), 2, 3)
        self.assertEqual(rt.logits, pol.logits)
        with self.assertRaises(ppo.PPOError):
            ppo.TabularPolicy.from_flat([0.0, 0.0], 2, 3)

    def test_tabular_policy_invalid(self):
        with self.assertRaises(ppo.PPOError):
            ppo.TabularPolicy([[1.0, 2.0], [3.0]])
        with self.assertRaises(ppo.PPOError):
            ppo.TabularPolicy([])

    def test_sample_action_one_hot(self):
        rng = random.Random(1)
        for _ in range(20):
            self.assertEqual(ppo.sample_action([0.0, 1.0, 0.0], rng), 1)
            self.assertEqual(ppo.sample_action([1.0, 0.0], rng), 0)

    def test_sample_action_frequencies_and_boundary(self):
        rng = random.Random(2)
        p = [0.1, 0.2, 0.7]
        counts = [0, 0, 0]
        for _ in range(4000):
            counts[ppo.sample_action(p, rng)] += 1
        for c, target in zip(counts, [400, 800, 2800]):
            self.assertLess(abs(c - target), 150)
        # rng.random()==1.0 같은 경계도 마지막 행동으로 안전하게
        class OneRng:
            def random(self):
                return 1.0

        self.assertEqual(ppo.sample_action(p, OneRng()), 2)

    def test_sample_action_errors(self):
        rng = random.Random(1)
        with self.assertRaises(ppo.PPOError):
            ppo.sample_action([-0.5, 1.5], rng)
        with self.assertRaises(ppo.PPOError):
            ppo.sample_action([0.0, 0.0], rng)
        with self.assertRaises(ppo.PPOError):
            ppo.sample_action([], rng)

    def test_bandit_expected_reward_hand(self):
        rewards = [[1.0, 0.0], [0.5, 0.5]]
        probs = [[0.25, 0.75], [0.0, 1.0]]
        # prompt0: 0.25, prompt1: 0.5 → 평균 0.375
        self.assertAlmostEqual(ppo.bandit_expected_reward(probs, rewards), 0.375, places=12)
        with self.assertRaises(ppo.PPOError):
            ppo.bandit_expected_reward([[0.5, 0.5]], rewards)

    def test_bandit_kl_tv_objective(self):
        rewards = [[1.2, 0.2, -0.4, 0.7]]
        ref_logits = [[0.4, -0.2, 0.0, 0.3]]
        ref_probs = [ppo.softmax(r) for r in ref_logits]
        other_logits = [[0.1, 0.0, 0.2, -0.1]]
        other_probs = [ppo.softmax(r) for r in other_logits]
        kl = ppo.bandit_kl(other_probs, ref_probs)
        self.assertAlmostEqual(kl, ppo.kl_divergence(other_probs[0], ref_probs[0]), places=12)
        self.assertGreater(kl, 0.0)
        self.assertAlmostEqual(ppo.bandit_kl(ref_probs, ref_probs), 0.0)
        tv = ppo.bandit_tv(other_probs, ref_probs)
        self.assertAlmostEqual(tv, ppo.total_variation(other_probs[0], ref_probs[0]), places=12)
        obj = ppo.bandit_objective(other_probs, rewards, ref_probs, 0.5)
        self.assertAlmostEqual(obj, ppo.bandit_expected_reward(other_probs, rewards) - 0.5 * kl, places=12)
        with self.assertRaises(ppo.PPOError):
            ppo.bandit_objective(other_probs, rewards, ref_probs, -0.5)

    def test_optimal_policy_satisfies_kkt(self):
        # π* ∝ π_ref exp(r/β)  ⇔  r(y) − β (log π*(y) − log π_ref(y)) 이 y에 대해 상수
        rewards = [[1.2, 0.2, -0.4, 0.7], [-0.6, 0.9, 0.1, 0.4]]
        ref_logits = [[0.4, -0.2, 0.0, 0.3], [-0.1, 0.2, 0.5, -0.3]]
        for beta in (0.2, 0.5, 2.0):
            pol = ppo.optimal_bandit_policy(ref_logits, rewards, beta)
            lp = pol.log_probs()
            for p, row in enumerate(rewards):
                vals = [row[k] - beta * (lp[p][k] - ref_logits[p][k] + ppo.logsumexp(ref_logits[p]))
                        for k in range(len(row))]
                for v in vals:
                    self.assertAlmostEqual(v, vals[0], places=10)

    def test_optimal_logits_formula_and_objective(self):
        rewards = [[1.2, 0.2, -0.4, 0.7], [-0.6, 0.9, 0.1, 0.4]]
        ref_logits = [[0.4, -0.2, 0.0, 0.3], [-0.1, 0.2, 0.5, -0.3]]
        beta = 0.5
        opt_logits = ppo.optimal_bandit_logits(ref_logits, rewards, beta)
        for p in range(2):
            for k in range(4):
                self.assertAlmostEqual(opt_logits[p][k], ref_logits[p][k] + rewards[p][k] / beta, places=12)
        opt_pol = ppo.optimal_bandit_policy(ref_logits, rewards, beta)
        ref_probs = [ppo.softmax(r) for r in ref_logits]
        opt_probs = opt_pol.probs()
        j_star = ppo.optimal_bandit_objective(ref_logits, rewards, beta)
        self.assertAlmostEqual(j_star, ppo.bandit_objective(opt_probs, rewards, ref_probs, beta), places=10)
        # 손으로: β (logsumexp(ref + r/β) − logsumexp(ref)) 평균
        manual = sum(beta * (ppo.logsumexp([ref_logits[p][k] + rewards[p][k] / beta for k in range(4)]) - ppo.logsumexp(ref_logits[p]))
                     for p in range(2)) / 2
        self.assertAlmostEqual(j_star, manual, places=10)

    def test_optimal_objective_is_stationary_point_of_tabular_J(self):
        rewards = [[1.2, 0.2, -0.4, 0.7], [-0.6, 0.9, 0.1, 0.4], [0.3, -1.1, 0.8, 1.5]]
        ref_logits = [[0.4, -0.2, 0.0, 0.3], [-0.1, 0.2, 0.5, -0.3], [0.0, 0.1, -0.4, 0.2]]
        ref_probs = [ppo.softmax(r) for r in ref_logits]
        beta = 0.75
        opt_logits = ppo.optimal_bandit_logits(ref_logits, rewards, beta)
        for p in range(3):
            for k in range(4):
                h = 1e-6
                up = [row[:] for row in opt_logits]
                dn = [row[:] for row in opt_logits]
                up[p][k] += h
                dn[p][k] -= h
                ju = ppo.bandit_objective([ppo.softmax(r) for r in up], rewards, ref_probs, beta)
                jd = ppo.bandit_objective([ppo.softmax(r) for r in dn], rewards, ref_probs, beta)
                self.assertAlmostEqual((ju - jd) / (2 * h), 0.0, places=5)

    def test_kl_penalized_reward(self):
        self.assertAlmostEqual(ppo.kl_penalized_reward(2.0, math.log(0.5), math.log(0.25), 0.3),
                               2.0 - 0.3 * math.log(2.0), places=12)
        with self.assertRaises(ppo.PPOError):
            ppo.kl_penalized_reward(1.0, 0.0, 0.0, -0.1)

    def test_sample_bandit_batch(self):
        probs = [[0.2, 0.3, 0.5], [0.7, 0.2, 0.1]]
        rng = random.Random(5)
        batch = ppo.sample_bandit_batch(probs, 7, rng)
        self.assertEqual(len(batch), 14)
        self.assertEqual(sum(1 for p, _ in batch if p == 0), 7)
        self.assertEqual(sum(1 for p, _ in batch if p == 1), 7)
        self.assertTrue(all(0 <= a < 3 for _, a in batch))
        with self.assertRaises(ppo.PPOError):
            ppo.sample_bandit_batch(probs, 0, rng)


class TestTrainBanditPPO(unittest.TestCase):
    def test_tiny_run_structure_and_consistency(self):
        rewards = [[1.0, 0.0, 0.5]]
        ref_logits = [[0.0, 0.0, 0.0]]
        beta = 0.5
        policy, hist = ppo.train_bandit_ppo(
            rewards, ref_logits, beta, iterations=8, batch_per_prompt=12, epochs=2,
            clip_eps=0.2, lr=0.05, seed=3, kl_mode="reward", record_every=1,
        )
        self.assertEqual(len(hist), 9)
        self.assertEqual(hist[0]["iteration"], 0.0)
        self.assertEqual(hist[0]["kl_ref"], 0.0)
        self.assertEqual(hist[0]["clip_fraction"], 0.0)
        ref_probs = [ppo.softmax(r) for r in ref_logits]
        for h in hist:
            self.assertAlmostEqual(h["objective"], h["expected_reward"] - beta * h["kl_ref"], places=10)
        # 최종 정책은 hist[-1]의 값과 일치
        final_probs = policy.probs()
        self.assertAlmostEqual(hist[-1]["expected_reward"], ppo.bandit_expected_reward(final_probs, rewards), places=10)
        self.assertAlmostEqual(hist[-1]["kl_ref"], ppo.bandit_kl(final_probs, ref_probs), places=10)
        self.assertGreaterEqual(hist[-1]["objective_gap"], 0.0)
        self.assertLess(hist[-1]["objective_gap"], 0.2)

    def test_converges_to_closed_form_optimum(self):
        rewards = [[1.0, 0.0]]
        ref_logits = [[0.0, 0.0]]
        beta = 0.2
        policy, hist = ppo.train_bandit_ppo(
            rewards, ref_logits, beta, iterations=60, batch_per_prompt=32, epochs=2,
            clip_eps=0.2, lr=0.1, seed=0, kl_mode="reward", record_every=20,
        )
        opt = ppo.optimal_bandit_policy(ref_logits, rewards, beta)
        self.assertLess(hist[-1]["objective_gap"], 0.01)
        self.assertLess(ppo.bandit_tv(policy.probs(), opt.probs()), 0.05)
        self.assertAlmostEqual(hist[-1]["objective_gap"],
                               ppo.optimal_bandit_objective(ref_logits, rewards, beta) - hist[-1]["objective"], places=8)

    def test_kl_modes_none_and_loss_run(self):
        rewards = [[1.0, 0.0], [0.2, 0.8]]
        ref_logits = [[0.1, -0.1], [0.0, 0.0]]
        for mode in ("none", "loss"):
            policy, hist = ppo.train_bandit_ppo(
                rewards, ref_logits, 0.3, iterations=6, batch_per_prompt=8, epochs=2,
                clip_eps=0.2, lr=0.05, seed=1, kl_mode=mode, record_every=1,
            )
            self.assertEqual(len(hist), 7)
            self.assertIn("objective_gap", hist[-1])
            self.assertAlmostEqual(sum(policy.probs()[0]), 1.0, places=12)
        # kl_mode='none'은 beta를 바꿔도 같은 궤적(보상이 beta와 무관)
        _, h_a = ppo.train_bandit_ppo(rewards, ref_logits, 0.1, iterations=4, batch_per_prompt=8, epochs=1,
                                       clip_eps=0.2, lr=0.05, seed=2, kl_mode="none", record_every=4)
        _, h_b = ppo.train_bandit_ppo(rewards, ref_logits, 1.0, iterations=4, batch_per_prompt=8, epochs=1,
                                       clip_eps=0.2, lr=0.05, seed=2, kl_mode="none", record_every=4)
        self.assertAlmostEqual(h_a[-1]["expected_reward"], h_b[-1]["expected_reward"], places=12)
        self.assertAlmostEqual(h_a[-1]["kl_ref"], h_b[-1]["kl_ref"], places=12)

    def test_entropy_bonus_and_unclipped_run(self):
        rewards = [[1.0, 0.0]]
        ref_logits = [[0.0, 0.0]]
        pol0, h0 = ppo.train_bandit_ppo(rewards, ref_logits, 0.5, iterations=5, batch_per_prompt=8, epochs=2,
                                         clip_eps=0.2, lr=0.05, seed=4, kl_mode="reward",
                                         entropy_coef=0.0, record_every=5)
        pol1, h1 = ppo.train_bandit_ppo(rewards, ref_logits, 0.5, iterations=5, batch_per_prompt=8, epochs=2,
                                         clip_eps=None, lr=0.05, seed=4, kl_mode="reward",
                                         entropy_coef=0.2, record_every=5)
        self.assertNotAlmostEqual(pol0.entropy(), pol1.entropy(), places=4)
        self.assertEqual(h1[-1]["clip_fraction"], 0.0)

    def test_record_every_zero_returns_empty_history(self):
        _pol, hist = ppo.train_bandit_ppo([[1.0, 0.0]], [[0.0, 0.0]], 0.5, iterations=3, batch_per_prompt=4,
                                          epochs=1, clip_eps=0.2, lr=0.05, seed=0, kl_mode="reward", record_every=0)
        self.assertEqual(hist, [])

    def test_train_errors(self):
        rewards = [[1.0, 0.0]]
        ref = [[0.0, 0.0]]
        with self.assertRaises(ppo.PPOError):
            ppo.train_bandit_ppo(rewards, ref, 0.5, kl_mode="이상한모드")
        with self.assertRaises(ppo.PPOError):
            ppo.train_bandit_ppo(rewards, ref, -0.5)
        with self.assertRaises(ppo.PPOError):
            ppo.train_bandit_ppo(rewards, ref, 0.5, iterations=0)
        with self.assertRaises(ppo.PPOError):
            ppo.train_bandit_ppo(rewards, ref, 0.5, init_logits=[[0.0, 0.0], [0.0, 0.0]])
        with self.assertRaises(ppo.PPOError):
            ppo.train_bandit_ppo(rewards, [[0.0, 0.0, 0.0]], 0.5)
        with self.assertRaises(ppo.PPOError):
            ppo.train_bandit_ppo(rewards, ref, 0.5, entropy_coef=-1.0)


# ---------------------------------------------------------------------------
# GAE · 유한 지평 MDP
# ---------------------------------------------------------------------------
class TestGAE(unittest.TestCase):
    def test_lambda_zero_is_td_residual(self):
        rewards = [1.0, 2.0, 3.0]
        values = [0.5, 0.7, 1.0]
        gamma = 0.9
        adv = ppo.gae_advantages(rewards, values, gamma, 0.0, bootstrap=0.4)
        deltas = [
            1.0 + 0.9 * 0.7 - 0.5,
            2.0 + 0.9 * 1.0 - 0.7,
            3.0 + 0.9 * 0.4 - 1.0,
        ]
        for a, d in zip(adv, deltas):
            self.assertAlmostEqual(a, d, places=12)

    def test_lambda_one_is_mc_return_minus_value(self):
        rewards = [1.0, 2.0, 3.0]
        values = [0.5, 0.7, 1.0]
        gamma = 0.9
        boot = 0.4
        adv = ppo.gae_advantages(rewards, values, gamma, 1.0, bootstrap=boot)
        G = ppo.discounted_returns(rewards, gamma, bootstrap=boot)
        for a, g, v in zip(adv, G, values):
            self.assertAlmostEqual(a, g - v, places=12)

    def test_recursion_identity(self):
        rewards = [0.3, -0.2, 1.1, 0.7]
        values = [0.1, 0.4, 0.2, 0.9]
        gamma, lam = 0.85, 0.6
        adv = ppo.gae_advantages(rewards, values, gamma, lam, bootstrap=0.3)
        self.assertAlmostEqual(adv[3], rewards[3] + gamma * 0.3 - values[3], places=12)
        for t in range(3):
            nxt_v = values[t + 1]
            delta = rewards[t] + gamma * nxt_v - values[t]
            self.assertAlmostEqual(adv[t], delta + gamma * lam * adv[t + 1], places=12)

    def test_gae_returns(self):
        rewards = [1.0, 2.0]
        values = [0.5, 0.7]
        adv = ppo.gae_advantages(rewards, values, 0.9, 0.5, bootstrap=0.1)
        ret = ppo.gae_returns(rewards, values, 0.9, 0.5, bootstrap=0.1)
        for a, v, r in zip(adv, values, ret):
            self.assertAlmostEqual(r, a + v, places=12)

    def test_single_step(self):
        adv = ppo.gae_advantages([2.0], [0.5], 0.9, 0.5, bootstrap=1.0)
        self.assertAlmostEqual(adv[0], 2.0 + 0.9 * 1.0 - 0.5, places=12)

    def test_discounted_returns_hand(self):
        G = ppo.discounted_returns([1.0, 2.0, 3.0], 0.5, bootstrap=4.0)
        self.assertAlmostEqual(G[2], 3.0 + 0.5 * 4.0)
        self.assertAlmostEqual(G[1], 2.0 + 0.5 * G[2])
        self.assertAlmostEqual(G[0], 1.0 + 0.5 * G[1])
        self.assertEqual(ppo.discounted_returns([], 0.9), [])

    def test_errors(self):
        with self.assertRaises(ppo.PPOError):
            ppo.gae_advantages([1.0, 2.0], [0.0], 0.9, 0.5)
        with self.assertRaises(ppo.PPOError):
            ppo.gae_advantages([1.0], [0.0], 0.0, 0.5)
        with self.assertRaises(ppo.PPOError):
            ppo.gae_advantages([1.0], [0.0], 0.9, 1.5)
        with self.assertRaises(ppo.PPOError):
            ppo.gae_advantages([], [], 0.9, 0.5)
        with self.assertRaises(ppo.PPOError):
            ppo.discounted_returns([1.0], 1.2)
        with self.assertRaises(ppo.PPOError):
            ppo.gae_advantages([1.0], [0.0], 0.9, 0.5, bootstrap=float("nan"))


class TestFiniteHorizonMDP(unittest.TestCase):
    def _tiny(self):
        pi = [[0.5, 0.5]]
        rewards = [[1.0, 0.0]]
        trans = [[[1.0], [1.0]]]
        terminal = [0.0]
        return pi, rewards, trans, terminal

    def test_hand_computed_single_state(self):
        pi, rewards, trans, terminal = self._tiny()
        dp = ppo.finite_horizon_values(pi, rewards, trans, terminal, 0.9, 2)
        vals = dp["values"]
        q = dp["q"]
        adv = dp["advantages"]
        self.assertEqual(dp["horizon"], 2)
        # t=2: V=0; t=1: Q=[1,0], V=0.5, A=[0.5,−0.5]; t=0: Q=[1+0.9*0.5, 0+0.9*0.5]=[1.45,0.45], V=0.95
        self.assertEqual(vals[2], [0.0])
        self.assertEqual(q[1][0], [1.0, 0.0])
        self.assertAlmostEqual(vals[1][0], 0.5)
        self.assertAlmostEqual(adv[1][0][0], 0.5)
        self.assertAlmostEqual(adv[1][0][1], -0.5)
        self.assertAlmostEqual(q[0][0][0], 1.45)
        self.assertAlmostEqual(q[0][0][1], 0.45)
        self.assertAlmostEqual(vals[0][0], 0.95)

    def test_bellman_and_advantage_zero_mean(self):
        pi = [ppo.softmax([0.3, -0.2, 0.1]), ppo.softmax([-0.4, 0.2, 0.0])]
        rewards = [[0.1, 0.5, -0.2], [0.3, -0.1, 0.8]]
        trans = [
            [[0.8, 0.2], [0.5, 0.5], [0.1, 0.9]],
            [[0.3, 0.7], [0.6, 0.4], [1.0, 0.0]],
        ]
        terminal = [0.2, 1.1]
        dp = ppo.finite_horizon_values(pi, rewards, trans, terminal, 0.9, 5)
        vals, q, adv = dp["values"], dp["q"], dp["advantages"]
        self.assertEqual(len(vals), 6)
        self.assertEqual(vals[5], terminal)
        for t in range(5):
            for s in range(2):
                v_from_q = sum(pi[s][a] * q[t][s][a] for a in range(3))
                self.assertAlmostEqual(vals[t][s], v_from_q, places=12)
                self.assertAlmostEqual(sum(pi[s][a] * adv[t][s][a] for a in range(3)), 0.0, places=12)
                for a in range(3):
                    nxt = sum(trans[s][a][sp] * vals[t + 1][sp] for sp in range(2))
                    self.assertAlmostEqual(q[t][s][a], rewards[s][a] + 0.9 * nxt, places=12)

    def test_errors(self):
        pi, rewards, trans, terminal = self._tiny()
        with self.assertRaises(ppo.PPOError):
            ppo.finite_horizon_values([[0.5, 0.6]], rewards, trans, terminal, 0.9, 2)
        with self.assertRaises(ppo.PPOError):
            ppo.finite_horizon_values(pi, rewards, [[[0.9]]], terminal, 0.9, 2)
        with self.assertRaises(ppo.PPOError):
            ppo.finite_horizon_values(pi, rewards, trans, [0.0, 1.0], 0.9, 2)
        with self.assertRaises(ppo.PPOError):
            ppo.finite_horizon_values(pi, rewards, trans, terminal, 0.9, 0)
        with self.assertRaises(ppo.PPOError):
            ppo.finite_horizon_values(pi, rewards, [[[0.5], [1.0]]], terminal, 0.9, 2)


class TestExpectedGAEBias(unittest.TestCase):
    def _mdp(self):
        pi_logits = [[0.5, 0.0], [0.0, 0.5]]
        pi = [ppo.softmax(r) for r in pi_logits]
        rewards = [[0.2, 0.05], [0.5, 0.15]]
        trans = [[[1.0, 0.0], [0.4, 0.6]], [[0.0, 1.0], [0.65, 0.35]]]
        terminal = [0.0, 1.5]
        horizon = 3
        dp = ppo.finite_horizon_values(pi, rewards, trans, terminal, 0.9, horizon)
        return pi, rewards, trans, terminal, horizon, dp

    def test_exact_critic_gives_zero_bias(self):
        pi, rewards, trans, terminal, horizon, dp = self._mdp()
        v_true = dp["values"]
        for lam in (0.0, 0.5, 1.0):
            bias = ppo.expected_gae_bias(pi, rewards, trans, v_true, v_true, 0.9, lam)
            for t in range(horizon):
                for s in range(2):
                    for a in range(2):
                        self.assertAlmostEqual(bias[t][s][a], 0.0, places=12)

    def test_constant_shift_closed_form(self):
        # V~ = Vπ + c (종료 시점 포함)이면 B_t(s,a) = c(γ−1) Σ_{l=0}^{T−1−t} (γλ)^l
        pi, rewards, trans, terminal, horizon, dp = self._mdp()
        c = 0.5
        v_true = dp["values"]
        v_shift = [[v + c for v in row] for row in v_true]
        gamma, lam = 0.9, 0.5
        for lam in (0.0, 0.5, 1.0):
            bias = ppo.expected_gae_bias(pi, rewards, trans, v_true, v_shift, gamma, lam)
            for t in range(horizon):
                expected = c * (gamma - 1.0) * sum((gamma * lam) ** l for l in range(horizon - t))
                for s in range(2):
                    for a in range(2):
                        self.assertAlmostEqual(bias[t][s][a], expected, places=10)

    def test_last_step_bias_is_terminal_only(self):
        # t=T−1이면 B_{T−1}(s,a) = γ Σ P e(T,s') − e(T−1,s): λ와 무관
        pi, rewards, trans, terminal, horizon, dp = self._mdp()
        v_true = dp["values"]
        v_half = [[0.5 * v for v in row] for row in v_true[:-1]] + [v_true[-1][:]]
        b0 = ppo.expected_gae_bias(pi, rewards, trans, v_true, v_half, 0.9, 0.0)
        b1 = ppo.expected_gae_bias(pi, rewards, trans, v_true, v_half, 0.9, 1.0)
        for s in range(2):
            for a in range(2):
                self.assertAlmostEqual(b0[horizon - 1][s][a], b1[horizon - 1][s][a], places=12)
                e_t = v_half[horizon - 1][s] - v_true[horizon - 1][s]
                e_next = sum(trans[s][a][sp] * (v_half[horizon][sp] - v_true[horizon][sp]) for sp in range(2))
                self.assertAlmostEqual(b0[horizon - 1][s][a], 0.9 * e_next - e_t, places=12)

    def test_matches_bruteforce_path_enumeration(self):
        # 작은 MDP에서 경로를 완전 열거해 E[Â_λ|s_t,a_t]를 계산하고 해석식과 비교
        pi = [ppo.softmax([0.4, -0.1]), ppo.softmax([-0.3, 0.2])]
        rewards = [[0.3, 0.0], [0.6, 0.1]]
        trans = [[[0.7, 0.3], [0.2, 0.8]], [[0.4, 0.6], [0.9, 0.1]]]
        terminal = [0.1, 1.0]
        horizon = 3
        gamma = 0.9
        dp = ppo.finite_horizon_values(pi, rewards, trans, terminal, gamma, horizon)
        v_true = dp["values"]
        v_half = [[0.5 * v for v in row] for row in v_true[:-1]] + [v_true[-1][:]]

        def brute_expected_adv(v_approx, lam):
            out = [[[0.0] * 2 for _ in range(2)] for _ in range(horizon)]
            for t0 in range(horizon):
                for s0 in range(2):
                    for a0 in range(2):
                        total = 0.0

                        def rec(t, states_local, rews_local, prob):
                            nonlocal total
                            # 절대 시각 t(다음에 결정할 시각), states_local은 s_t0..s_t
                            if t == horizon:
                                vals_local = [v_approx[t0 + i][states_local[i]] for i in range(horizon - t0)]
                                boot = v_approx[horizon][states_local[-1]]
                                adv = ppo.gae_advantages(rews_local, vals_local, gamma, lam, bootstrap=boot)
                                total += prob * adv[0]
                                return
                            s = states_local[-1]
                            for a in range(2):
                                pa = pi[s][a]
                                if pa == 0.0:
                                    continue
                                for s2 in range(2):
                                    p2 = trans[s][a][s2]
                                    if p2 == 0.0:
                                        continue
                                    rec(t + 1, states_local + [s2], rews_local + [rewards[s][a]], prob * pa * p2)

                        # t0 시점에 (s0, a0)를 고정하고 다음 상태 s_{t0+1}로 전이
                        for s2 in range(2):
                            p2 = trans[s0][a0][s2]
                            if p2 == 0.0:
                                continue
                            rec(t0 + 1, [s0, s2], [rewards[s0][a0]], p2)
                        out[t0][s0][a0] = total
            return out

        for lam in (0.0, 0.5, 1.0):
            tables = ppo.expected_gae_tables(pi, rewards, trans, terminal, v_true, v_half, gamma, lam)
            expected = tables["expected_advantages"]
            brute = brute_expected_adv(v_half, lam)
            for t in range(horizon):
                for s in range(2):
                    for a in range(2):
                        self.assertAlmostEqual(expected[t][s][a], brute[t][s][a], places=10)
            for t in range(horizon):
                for s in range(2):
                    for a in range(2):
                        self.assertAlmostEqual(tables["bias"][t][s][a],
                                               expected[t][s][a] - dp["advantages"][t][s][a], places=12)

    def test_expected_gae_tables_shapes_and_terminal_critic(self):
        pi, rewards, trans, terminal, horizon, dp = self._mdp()
        v_true = dp["values"]
        v_zero = [[0.0, 0.0] for _ in range(horizon)] + [terminal]
        tables = ppo.expected_gae_tables(pi, rewards, trans, terminal, v_true, v_zero, 0.9, 1.0)
        self.assertEqual(len(tables["true_advantages"]), horizon)
        self.assertEqual(len(tables["expected_advantages"]), horizon)
        # λ=1이고 V~=0(t<T), 종료만 정확하면 기대값 = 몬테카를로 리턴 기댓값
        for t in range(horizon):
            for s in range(2):
                for a in range(2):
                    self.assertAlmostEqual(tables["expected_advantages"][t][s][a],
                                           tables["true_advantages"][t][s][a] + tables["bias"][t][s][a], places=12)

    def test_errors(self):
        pi, rewards, trans, terminal, horizon, dp = self._mdp()
        v_true = dp["values"]
        with self.assertRaises(ppo.PPOError):
            ppo.expected_gae_bias([[0.5, 0.6]], rewards, trans, v_true, v_true, 0.9, 0.5)
        with self.assertRaises(ppo.PPOError):
            ppo.expected_gae_bias(pi, rewards, trans, v_true, v_true[:-1], 0.9, 0.5)
        with self.assertRaises(ppo.PPOError):
            ppo.expected_gae_bias(pi, rewards, trans, v_true, [[0.0, 0.0]], 0.9, 0.5)
        with self.assertRaises(ppo.PPOError):
            ppo.expected_gae_bias(pi, rewards, trans, v_true, v_true, 0.9, 1.5)
        with self.assertRaises(ppo.PPOError):
            ppo.expected_gae_bias(pi, rewards, [[[1.0, 0.0], [0.4, 0.6]]], v_true, v_true, 0.9, 0.5)


if __name__ == "__main__":
    unittest.main()
