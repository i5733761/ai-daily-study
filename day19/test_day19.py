"""Day 19 - code.py · experiment.py 단위 테스트 + 저장된 결과 JSON·그림 검증.

    python3 -m pytest day19 -q
    python3 -m unittest discover -s day19 -t . -v
"""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import unittest

try:  # 패키지로 import 될 때
    from . import code as dpo
    from . import experiment as exp
except ImportError:  # 폴더 안에서 단독 실행될 때
    import code as dpo  # type: ignore[no-redef]
    import experiment as exp  # type: ignore[no-redef]

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_PATH = os.path.join(HERE, "results", "day19_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")
LN2 = math.log(2.0)


def mean_of(values):
    return sum(values) / len(values)


def _finite_grad_check(fn, theta, eps=1e-6):
    """fn(theta) -> dict with 'grad' 와 'loss'. 중심 차분과의 최대 절대오차."""
    base = fn(theta)
    grad = base["grad"]
    worst = 0.0
    for i in range(len(theta)):
        plus = list(theta)
        minus = list(theta)
        plus[i] += eps
        minus[i] -= eps
        num = (fn(plus)["loss"] - fn(minus)["loss"]) / (2.0 * eps)
        worst = max(worst, abs(num - grad[i]))
    return worst


# ---------------------------------------------------------------------------
# 수치 도우미
# ---------------------------------------------------------------------------
class TestMathHelpers(unittest.TestCase):
    def test_sigmoid_known_values_and_symmetry(self):
        self.assertAlmostEqual(dpo.sigmoid(0.0), 0.5)
        self.assertAlmostEqual(dpo.sigmoid(1.0), 0.7310585786300049, places=12)
        self.assertAlmostEqual(dpo.sigmoid(-1.0), 1.0 - dpo.sigmoid(1.0), places=12)
        self.assertAlmostEqual(dpo.sigmoid(2.5) + dpo.sigmoid(-2.5), 1.0, places=12)

    def test_sigmoid_extreme_stability(self):
        self.assertEqual(dpo.sigmoid(1000.0), 1.0)
        self.assertEqual(dpo.sigmoid(-1000.0), 0.0)
        self.assertGreaterEqual(dpo.sigmoid(-50.0), 0.0)

    def test_sigmoid_rejects_bad_input(self):
        for bad in (float("nan"), float("inf"), True, "1", None):
            with self.assertRaises(dpo.DPOError):
                dpo.sigmoid(bad)  # type: ignore[arg-type]

    def test_log_sigmoid_matches_log_of_sigmoid(self):
        for z in (-4.0, -1.0, 0.0, 0.7, 3.0, 12.0):
            self.assertAlmostEqual(dpo.log_sigmoid(z), math.log(dpo.sigmoid(z)), places=9)
        self.assertAlmostEqual(dpo.log_sigmoid(0.0), -LN2, places=12)

    def test_log_sigmoid_extreme_stability(self):
        self.assertAlmostEqual(dpo.log_sigmoid(-1000.0), -1000.0, places=6)
        self.assertAlmostEqual(dpo.log_sigmoid(1000.0), 0.0, places=12)

    def test_softplus_matches_definition(self):
        for z in (-6.0, -1.0, 0.0, 1.5, 5.0):
            self.assertAlmostEqual(dpo.softplus(z), math.log1p(math.exp(z)), places=9)
        self.assertAlmostEqual(dpo.softplus(0.0), LN2, places=12)
        self.assertAlmostEqual(dpo.softplus(-1000.0), 0.0, places=12)
        self.assertAlmostEqual(dpo.softplus(1000.0), 1000.0, places=6)

    def test_logsumexp_simple_and_shift_invariance(self):
        self.assertAlmostEqual(dpo.logsumexp([0.0, 0.0]), LN2, places=12)
        xs = [1.0, 2.5, -0.5, 0.3]
        base = dpo.logsumexp(xs)
        self.assertAlmostEqual(dpo.logsumexp([v + 100.0 for v in xs]), base + 100.0, places=8)
        self.assertAlmostEqual(dpo.logsumexp([7.0]), 7.0, places=12)
        with self.assertRaises(dpo.DPOError):
            dpo.logsumexp([-math.inf, 3.0])  # 비유한 값은 거부

    def test_logsumexp_rejects_empty_and_nan(self):
        with self.assertRaises(dpo.DPOError):
            dpo.logsumexp([])
        with self.assertRaises(dpo.DPOError):
            dpo.logsumexp([1.0, float("nan")])

    def test_log_softmax_normalized_and_matches_log_softmax(self):
        logits = [0.2, -1.1, 3.0, 0.5]
        lp = dpo.log_softmax(logits)
        self.assertAlmostEqual(sum(math.exp(v) for v in lp), 1.0, places=12)
        p = dpo.softmax(logits)
        for a, b in zip(lp, p):
            self.assertAlmostEqual(a, math.log(b), places=12)
        shifted = dpo.log_softmax([v + 7.0 for v in logits])
        for a, b in zip(lp, shifted):
            self.assertAlmostEqual(a, b, places=10)

    def test_softmax_properties(self):
        logits = [1.0, 2.0, 3.0]
        p = dpo.softmax(logits)
        self.assertAlmostEqual(sum(p), 1.0, places=12)
        self.assertTrue(all(v > 0.0 for v in p))
        self.assertEqual(max(range(3), key=lambda i: p[i]), 2)
        with self.assertRaises(dpo.DPOError):
            dpo.softmax([])
        with self.assertRaises(dpo.DPOError):
            dpo.log_softmax([1.0, float("inf")])

    def test_kl_divergence_basic(self):
        p = [0.5, 0.5]
        q = [0.25, 0.75]
        self.assertAlmostEqual(dpo.kl_divergence(p, q), 0.14384103622589045, places=10)
        self.assertEqual(dpo.kl_divergence(p, p), 0.0)
        self.assertAlmostEqual(dpo.kl_divergence(q, p), 0.1308120359411372, places=10)
        self.assertNotAlmostEqual(dpo.kl_divergence(p, q), dpo.kl_divergence(q, p), places=6)

    def test_kl_divergence_nonnegative_and_zero_terms(self):
        self.assertGreaterEqual(dpo.kl_divergence([0.9, 0.1], [0.2, 0.8]), 0.0)
        self.assertAlmostEqual(dpo.kl_divergence([0.0, 1.0], [0.5, 0.5]), LN2, places=12)

    def test_kl_divergence_rejects_bad(self):
        with self.assertRaises(dpo.DPOError):
            dpo.kl_divergence([0.5, 0.5], [0.5])
        with self.assertRaises(dpo.DPOError):
            dpo.kl_divergence([0.5, 0.5], [1.0, 0.0])
        with self.assertRaises(dpo.DPOError):
            dpo.kl_divergence([-0.1, 1.1], [0.5, 0.5])
        with self.assertRaises(dpo.DPOError):
            dpo.kl_divergence([], [])

    def test_total_variation(self):
        self.assertEqual(dpo.total_variation([0.5, 0.5], [0.5, 0.5]), 0.0)
        self.assertAlmostEqual(dpo.total_variation([1.0, 0.0], [0.0, 1.0]), 1.0, places=12)
        self.assertAlmostEqual(dpo.total_variation([0.7, 0.3], [0.4, 0.6]), 0.3, places=12)
        self.assertAlmostEqual(
            dpo.total_variation([0.2, 0.8], [0.5, 0.5]),
            dpo.total_variation([0.5, 0.5], [0.2, 0.8]),
            places=12,
        )
        with self.assertRaises(dpo.DPOError):
            dpo.total_variation([0.5], [0.5, 0.5])

    def test_entropy(self):
        self.assertAlmostEqual(dpo.entropy([0.5, 0.5]), LN2, places=12)
        self.assertEqual(dpo.entropy([1.0, 0.0]), 0.0)
        self.assertAlmostEqual(dpo.entropy([0.25, 0.75]), 0.5623351446188083, places=10)
        with self.assertRaises(dpo.DPOError):
            dpo.entropy([-0.5, 1.5])

    def test_brier_score(self):
        self.assertEqual(dpo.brier_score([1.0, 0.0], [1, 0]), 0.0)
        self.assertAlmostEqual(dpo.brier_score([0.5, 0.5], [1, 0]), 0.25)
        self.assertAlmostEqual(dpo.brier_score([0.9, 0.2], [1, 0]), (0.01 + 0.04) / 2, places=12)
        with self.assertRaises(dpo.DPOError):
            dpo.brier_score([1.2], [1])
        with self.assertRaises(dpo.DPOError):
            dpo.brier_score([0.5], [2])
        with self.assertRaises(dpo.DPOError):
            dpo.brier_score([], [])

    def test_binary_log_loss(self):
        self.assertAlmostEqual(dpo.binary_log_loss([0.5], [1]), LN2, places=12)
        self.assertAlmostEqual(dpo.binary_log_loss([0.9], [1]), -math.log(0.9), places=12)
        self.assertAlmostEqual(dpo.binary_log_loss([0.8], [0]), -math.log(0.2), places=12)
        self.assertLess(dpo.binary_log_loss([1.0, 0.0], [1, 0]), 1e-9)
        with self.assertRaises(dpo.DPOError):
            dpo.binary_log_loss([0.5], [1, 0])

    def test_pearson_correlation(self):
        self.assertAlmostEqual(dpo.pearson_correlation([1, 2, 3], [2, 4, 6]), 1.0, places=12)
        self.assertAlmostEqual(dpo.pearson_correlation([1, 2, 3], [6, 4, 2]), -1.0, places=12)
        with self.assertRaises(dpo.DPOError):
            dpo.pearson_correlation([1, 1, 1], [1, 2, 3])
        with self.assertRaises(dpo.DPOError):
            dpo.pearson_correlation([1, 2], [1, 2, 3])
        with self.assertRaises(dpo.DPOError):
            dpo.pearson_correlation([1], [1])

    def test_mean(self):
        self.assertEqual(dpo.mean([1.0, 2.0, 3.0]), 2.0)
        with self.assertRaises(ZeroDivisionError):
            dpo.mean([])


# ---------------------------------------------------------------------------
# 입력 검사
# ---------------------------------------------------------------------------
class TestValidation(unittest.TestCase):
    def test_check_beta(self):
        self.assertEqual(dpo.check_beta(1), 1.0)
        self.assertEqual(dpo.check_beta(0.25), 0.25)
        for bad in (0, 0.0, -1.0, float("nan"), float("inf"), True, "1", None):
            with self.assertRaises(dpo.DPOError):
                dpo.check_beta(bad)

    def test_check_positive_int(self):
        self.assertEqual(dpo.check_positive_int(3, "n"), 3)
        for bad in (0, -1, 2.0, True, "2", None):
            with self.assertRaises(dpo.DPOError):
                dpo.check_positive_int(bad, "n")

    def test_check_vector(self):
        self.assertEqual(dpo.check_vector((1, 2.5), "v"), [1.0, 2.5])
        self.assertEqual(dpo.check_vector([1.0, 2.0], "v", length=2), [1.0, 2.0])
        self.assertEqual(dpo.check_vector([], "v", allow_empty=True), [])
        for bad in ([], [1.0, float("nan")], [1.0, float("inf")], [True], "abc", None):
            with self.assertRaises(dpo.DPOError):
                dpo.check_vector(bad, "v")
        with self.assertRaises(dpo.DPOError):
            dpo.check_vector([1.0, 2.0], "v", length=3)

    def test_check_matrix(self):
        self.assertEqual(dpo.check_matrix([[1, 2], [3, 4]], "m"), [[1.0, 2.0], [3.0, 4.0]])
        for bad in ([], [[]], [[1.0, 2.0], [3.0]], [[1.0, float("nan")]], [[True]], "x"):
            with self.assertRaises(dpo.DPOError):
                dpo.check_matrix(bad, "m")

    def test_check_pair_features(self):
        pairs = [([1.0, 2.0], [0.0, 1.0])]
        self.assertEqual(dpo.check_pair_features(pairs), [([1.0, 2.0], [0.0, 1.0])])
        with self.assertRaises(dpo.DPOError):
            dpo.check_pair_features([])
        with self.assertRaises(dpo.DPOError):
            dpo.check_pair_features([([1.0], [1.0, 2.0])])
        with self.assertRaises(dpo.DPOError):
            dpo.check_pair_features([([1.0, 2.0], [0.0, 1.0]), ([1.0], [0.0])])
        with self.assertRaises(dpo.DPOError):
            dpo.check_pair_features([([1.0, 2.0],)])

    def test_check_pairs(self):
        self.assertEqual(dpo.check_pairs([(0, 1, 2)], 2, 3), [(0, 1, 2)])
        with self.assertRaises(dpo.DPOError):
            dpo.check_pairs([], 2, 3)
        with self.assertRaises(dpo.DPOError):
            dpo.check_pairs([(0, 1, 1)], 2, 3)  # chosen == rejected
        with self.assertRaises(dpo.DPOError):
            dpo.check_pairs([(2, 1, 0)], 2, 3)  # prompt out of range
        with self.assertRaises(dpo.DPOError):
            dpo.check_pairs([(0, 1, 3)], 2, 3)  # response out of range
        with self.assertRaises(dpo.DPOError):
            dpo.check_pairs([(0, True, 2)], 2, 3)  # bool index
        with self.assertRaises(dpo.DPOError):
            dpo.check_pairs([(0, 1)], 2, 3)


# ---------------------------------------------------------------------------
# Bradley-Terry 보상 모델
# ---------------------------------------------------------------------------
class TestBradleyTerry(unittest.TestCase):
    def test_bt_basic_values(self):
        self.assertAlmostEqual(dpo.bt_pair_prob(0.0), 0.5)
        self.assertAlmostEqual(dpo.bt_pair_prob(1.0), 0.7310585786300049, places=12)
        self.assertAlmostEqual(dpo.bt_loss(0.0), LN2, places=12)
        self.assertAlmostEqual(dpo.bt_pair_logprob(0.3), dpo.log_sigmoid(0.3), places=12)

    def test_bt_loss_decreasing_and_limits(self):
        margins = [-4.0, -1.0, 0.0, 1.0, 4.0]
        losses = [dpo.bt_loss(m) for m in margins]
        self.assertTrue(all(a > b for a, b in zip(losses, losses[1:])))
        self.assertAlmostEqual(dpo.bt_loss(20.0), 0.0, places=8)
        self.assertAlmostEqual(dpo.bt_loss(-20.0), 20.0, places=6)

    def test_bt_loss_grad_margin_matches_numeric(self):
        eps = 1e-6
        for m in (-2.0, 0.0, 1.3, 3.0):
            num = (dpo.bt_loss(m + eps) - dpo.bt_loss(m - eps)) / (2 * eps)
            self.assertAlmostEqual(dpo.bt_loss_grad_margin(m), num, places=6)
            self.assertAlmostEqual(dpo.bt_loss_grad_margin(m), -dpo.sigmoid(-m), places=12)

    def test_linear_reward_model_scores_and_loss(self):
        model = dpo.LinearRewardModel([1.0, -2.0, 0.5])
        self.assertEqual(model.dim, 3)
        self.assertAlmostEqual(model.score([1.0, 1.0, 2.0]), 1.0 - 2.0 + 1.0)
        diff = [1.0, -1.0, 0.0]
        margin = model.diff_margin(diff)
        self.assertAlmostEqual(margin, 3.0)
        self.assertAlmostEqual(model.pair_probability(diff), dpo.sigmoid(3.0))
        self.assertAlmostEqual(model.pair_loss(diff), dpo.bt_loss(3.0))
        with self.assertRaises(dpo.DPOError):
            model.score([1.0])

    def test_linear_reward_model_gradient_numeric(self):
        model = dpo.LinearRewardModel([0.3, -0.7, 1.1])
        diff = [0.5, -0.4, 0.9]
        grad = model.pair_gradient(diff)
        eps = 1e-6
        for i in range(3):
            w_plus = list(model.weights)
            w_minus = list(model.weights)
            w_plus[i] += eps
            w_minus[i] -= eps
            num = (dpo.LinearRewardModel(w_plus).pair_loss(diff) - dpo.LinearRewardModel(w_minus).pair_loss(diff)) / (2 * eps)
            self.assertAlmostEqual(grad[i], num, places=6)

    def test_pair_differences_and_validation(self):
        diffs = dpo.pair_differences([([1.0, 4.0], [0.5, 1.0]), ([2.0, 2.0], [2.0, 2.0])])
        self.assertEqual(diffs, [[0.5, 3.0], [0.0, 0.0]])
        with self.assertRaises(dpo.DPOError):
            dpo.LinearRewardModel([])

    def test_bt_accuracy_oriented(self):
        model = dpo.LinearRewardModel([1.0, 0.0])
        self.assertEqual(dpo.bt_accuracy(model, [[1.0, 0.0], [2.0, -5.0]]), 1.0)
        self.assertEqual(dpo.bt_accuracy(model, [[-1.0, 0.0]]), 0.0)
        self.assertEqual(dpo.bt_accuracy(model, [[1.0, 0.0], [-1.0, 0.0]]), 0.5)
        with self.assertRaises(dpo.DPOError):
            dpo.bt_accuracy(model, [])

    def test_train_bt_reward_model_separable_direction(self):
        # w*=[1, -0.5] 방향의 양의 마진 쌍들 → 학습이 끝나면 모든 쌍을 맞히고 가중치 방향도 w*에 가깝다
        diffs = [[1.0, 0.0], [2.0, -0.5], [0.5, 0.0], [1.5, -0.4], [0.8, 0.1], [1.2, -0.3]]
        model, history = dpo.train_bt_reward_model(diffs, dim=2, steps=300, lr=0.1, record_every=50)
        loss_start = dpo.mean_bt_loss(dpo.LinearRewardModel([0.0, 0.0]), diffs)
        self.assertLess(dpo.mean_bt_loss(model, diffs), loss_start * 0.1)
        self.assertEqual(dpo.bt_accuracy(model, diffs), 1.0)
        cos = (model.weights[0] * 1.0 + model.weights[1] * -0.5) / (
            math.hypot(*model.weights) * math.hypot(1.0, -0.5)
        )
        self.assertGreater(cos, 0.95)
        self.assertEqual(len(history), 6)
        self.assertEqual(history[-1]["step"], 300.0)
        self.assertLess(history[-1]["loss"], history[0]["loss"])

    def test_train_bt_reward_model_recovers_random_weights(self):
        rng = random.Random(7)
        w_true = [1.0, -0.5, 0.3]
        diffs = []
        while len(diffs) < 400:
            a = [rng.gauss(0, 1) for _ in range(3)]
            b = [rng.gauss(0, 1) for _ in range(3)]
            d = [x - y for x, y in zip(a, b)]
            p = dpo.sigmoid(sum(w * v for w, v in zip(w_true, d)))
            if rng.random() < p:
                diffs.append(d)
            else:
                diffs.append([-v for v in d])
        model, _ = dpo.train_bt_reward_model(diffs, dim=3, steps=400, lr=0.1, l2=1e-3)
        cos = sum(a * b for a, b in zip(model.weights, w_true)) / (
            math.sqrt(sum(a * a for a in model.weights)) * math.sqrt(sum(b * b for b in w_true))
        )
        self.assertGreater(cos, 0.9)
        self.assertGreater(dpo.bt_accuracy(model, diffs), 0.65)

    def test_train_bt_reward_model_init_and_errors(self):
        diffs = [[1.0, -0.2], [0.4, 0.9]]
        model, hist = dpo.train_bt_reward_model(diffs, dim=2, steps=1, lr=0.1, init_weights=[0.5, 0.5])
        self.assertEqual(len(model.weights), 2)
        self.assertEqual(hist, [])
        self.assertNotEqual(model.weights, [0.5, 0.5])
        with self.assertRaises(dpo.DPOError):
            dpo.train_bt_reward_model([], dim=2)
        with self.assertRaises(dpo.DPOError):
            dpo.train_bt_reward_model(diffs, dim=3, init_weights=[0.1, 0.2])
        with self.assertRaises(dpo.DPOError):
            dpo.train_bt_reward_model(diffs, dim=2, steps=0)

    def test_bt_reward_gradient_rejects_bad(self):
        model = dpo.LinearRewardModel([1.0, 2.0])
        with self.assertRaises(dpo.DPOError):
            dpo.bt_reward_gradient(model, [])
        with self.assertRaises(dpo.DPOError):
            dpo.bt_reward_gradient(model, [[1.0, 0.0]], l2=-1.0)
        with self.assertRaises(dpo.DPOError):
            dpo.mean_bt_loss(model, [])


# ---------------------------------------------------------------------------
# DPO 손실 공통 부분
# ---------------------------------------------------------------------------
class TestDPOCore(unittest.TestCase):
    def test_implicit_reward(self):
        self.assertAlmostEqual(dpo.implicit_reward(2.0, -1.0, -2.0), 2.0)
        self.assertEqual(dpo.implicit_reward(0.5, -3.0, -3.0), 0.0)
        with self.assertRaises(dpo.DPOError):
            dpo.implicit_reward(0.0, -1.0, -2.0)

    def test_dpo_margin_definition(self):
        m = dpo.dpo_margin(0.5, -1.0, -2.5, -1.5, -2.0)
        # β[(−1.0 + 1.5) − (−2.5 + 2.0)] = 0.5 * (0.5 + 0.5) = 0.5
        self.assertAlmostEqual(m, 0.5)
        swapped = dpo.dpo_margin(0.5, -2.5, -1.0, -2.0, -1.5)
        self.assertAlmostEqual(swapped, -m)

    def test_dpo_margin_linear_in_beta(self):
        base = dpo.dpo_margin(1.0, -0.4, -1.2, -0.9, -0.7)
        self.assertAlmostEqual(dpo.dpo_margin(2.5, -0.4, -1.2, -0.9, -0.7), 2.5 * base)
        self.assertEqual(dpo.dpo_margin(1.0, -1.0, -2.0, -1.0, -2.0), 0.0)

    def test_dpo_loss_from_margin(self):
        self.assertAlmostEqual(dpo.dpo_loss_from_margin(0.0), LN2, places=12)
        self.assertAlmostEqual(dpo.dpo_loss_from_margin(1.0), dpo.softplus(-1.0), places=12)
        self.assertGreater(dpo.dpo_loss_from_margin(-1.0), dpo.dpo_loss_from_margin(1.0))
        self.assertAlmostEqual(dpo.dpo_loss_from_margin(20.0), 0.0, places=8)

    def test_dpo_grad_weight(self):
        self.assertAlmostEqual(dpo.dpo_grad_weight(0.0), 0.5)
        self.assertAlmostEqual(dpo.dpo_grad_weight(2.0), dpo.sigmoid(-2.0), places=12)
        ws = [dpo.dpo_grad_weight(m) for m in (-3.0, -1.0, 0.0, 1.0, 3.0)]
        self.assertTrue(all(a > b for a, b in zip(ws, ws[1:])))
        self.assertAlmostEqual(dpo.dpo_grad_weight(4.0), 0.01798620996209156, places=8)

    def test_dpo_pair_loss_chain_and_bt_identity(self):
        args = (1.2, -0.7, -1.9, -1.1, -0.8)
        m = dpo.dpo_margin(*args)
        self.assertAlmostEqual(dpo.dpo_pair_loss(*args), dpo.softplus(-m), places=12)
        self.assertAlmostEqual(dpo.dpo_pair_loss(*args), dpo.bt_loss(m), places=12)
        swapped = dpo.dpo_pair_loss(1.2, -1.9, -0.7, -0.8, -1.1)
        self.assertNotAlmostEqual(swapped, dpo.dpo_pair_loss(*args), places=4)

    def test_dpo_pair_loss_equals_zero_margin_when_policy_is_ref(self):
        self.assertAlmostEqual(dpo.dpo_pair_loss(0.8, -2.0, -3.0, -2.0, -3.0), LN2, places=12)


# ---------------------------------------------------------------------------
# Adam
# ---------------------------------------------------------------------------
class TestAdam(unittest.TestCase):
    def test_first_step_sign_and_magnitude(self):
        opt = dpo.AdamOptimizer(2, lr=0.1)
        out = opt.step([1.0, -1.0], [2.0, -0.5])
        # 첫 스텝은 m_hat/(√v_hat+eps) ≈ sign(g) → 거의 lr만큼 이동
        self.assertAlmostEqual(out[0], 0.9, places=3)
        self.assertAlmostEqual(out[1], -0.9, places=3)

    def test_minimizes_simple_quadratic(self):
        opt = dpo.AdamOptimizer(1, lr=0.1)
        x = [5.0]
        for _ in range(200):
            x = opt.step(x, [2.0 * x[0]])
        self.assertLess(abs(x[0]), 0.05)

    def test_validation(self):
        for bad in (dict(size=0), dict(size=2, lr=0.0), dict(size=2, lr=-1.0), dict(size=2, beta1=1.0), dict(size=2, eps=0.0)):
            with self.assertRaises(dpo.DPOError):
                dpo.AdamOptimizer(**bad)  # type: ignore[arg-type]
        opt = dpo.AdamOptimizer(2)
        with self.assertRaises(dpo.DPOError):
            opt.step([1.0], [1.0, 2.0])
        with self.assertRaises(dpo.DPOError):
            opt.step([1.0, 2.0], [1.0])

    def test_deterministic(self):
        a = dpo.AdamOptimizer(2, lr=0.05)
        b = dpo.AdamOptimizer(2, lr=0.05)
        p1 = [0.3, 0.7]
        p2 = [0.3, 0.7]
        for g in ([0.2, -0.1], [-0.3, 0.5], [0.1, 0.1]):
            p1 = a.step(p1, g)
            p2 = b.step(p2, g)
        self.assertEqual(p1, p2)


# ---------------------------------------------------------------------------
# tabular 정책과 DPO-bandit
# ---------------------------------------------------------------------------
class TestTabularPolicy(unittest.TestCase):
    def test_policy_shapes_and_probabilities(self):
        pol = dpo.TabularPolicy([[0.1, 0.2, 0.3], [-1.0, 0.0, 1.0]])
        self.assertEqual(pol.n_prompts, 2)
        self.assertEqual(pol.n_responses, 3)
        probs = pol.probs()
        for row in probs:
            self.assertAlmostEqual(sum(row), 1.0, places=12)
        lp = pol.log_probs()
        for prow, lrow in zip(probs, lp):
            for p, l in zip(prow, lrow):
                self.assertAlmostEqual(l, math.log(p), places=12)

    def test_policy_log_prob_and_errors(self):
        pol = dpo.TabularPolicy([[0.0, 0.0], [1.0, 2.0]])
        self.assertAlmostEqual(pol.log_prob(0, 0), -LN2, places=12)
        self.assertAlmostEqual(pol.log_prob(1, 1), dpo.log_softmax([1.0, 2.0])[1], places=12)
        with self.assertRaises(dpo.DPOError):
            pol.log_prob(2, 0)
        with self.assertRaises(dpo.DPOError):
            pol.log_prob(0, 2)
        with self.assertRaises(dpo.DPOError):
            dpo.TabularPolicy([])
        with self.assertRaises(dpo.DPOError):
            dpo.TabularPolicy([[1.0, 2.0], [3.0]])

    def test_copy_is_independent(self):
        pol = dpo.TabularPolicy([[0.0, 0.0]])
        clone = pol.copy()
        clone.logits[0][0] = 99.0
        self.assertEqual(pol.logits[0][0], 0.0)
        self.assertNotEqual(clone.logits, pol.logits)

    def test_flatten_from_flat_round_trip(self):
        pol = dpo.TabularPolicy([[0.1, -0.2, 0.3], [0.4, 0.5, -0.6]])
        flat = pol.flatten()
        self.assertEqual(len(flat), 6)
        restored = dpo.TabularPolicy.from_flat(flat, 2, 3)
        self.assertEqual(restored.logits, pol.logits)
        with self.assertRaises(dpo.DPOError):
            dpo.TabularPolicy.from_flat([1.0, 2.0], 2, 3)

    def test_shift_invariance_of_softmax(self):
        a = dpo.TabularPolicy([[0.2, -0.4, 1.0]])
        b = dpo.TabularPolicy([[10.2, 9.6, 11.0]])
        for x, y in zip(a.probs()[0], b.probs()[0]):
            self.assertAlmostEqual(x, y, places=10)


class TestTabularMetrics(unittest.TestCase):
    def setUp(self):
        self.rewards = [[1.0, 0.0, -1.0], [0.5, 0.5, 0.5]]
        self.p = dpo.TabularPolicy([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        self.q = dpo.TabularPolicy([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

    def test_expected_reward_known(self):
        probs = [[0.5, 0.25, 0.25], [1 / 3, 1 / 3, 1 / 3]]
        # prompt0: 0.5*1 + 0.25*0 − 0.25*1 = 0.25 ; prompt1: 0.5
        self.assertAlmostEqual(dpo.tabular_expected_reward(probs, self.rewards), (0.25 + 0.5) / 2, places=12)
        with self.assertRaises(dpo.DPOError):
            dpo.tabular_expected_reward([[0.5, 0.5]], self.rewards)

    def test_mean_kl_and_tv(self):
        probs_p = self.p.probs()
        probs_q = self.q.probs()
        self.assertEqual(dpo.mean_kl(probs_p, probs_p), 0.0)
        self.assertEqual(dpo.mean_tv(probs_p, probs_p), 0.0)
        self.assertGreater(dpo.mean_kl(probs_p, probs_q), 0.0)
        self.assertGreater(dpo.mean_kl(probs_q, probs_p), 0.0)
        self.assertNotAlmostEqual(dpo.mean_kl(probs_p, probs_q), dpo.mean_kl(probs_q, probs_p), places=4)
        self.assertLessEqual(dpo.mean_tv(probs_p, probs_q), 1.0)
        with self.assertRaises(dpo.DPOError):
            dpo.mean_kl(probs_p[:1], probs_q)
        with self.assertRaises(dpo.DPOError):
            dpo.mean_tv(probs_p[:1], probs_q)

    def test_tabular_objective(self):
        beta = 0.5
        probs_q = self.q.probs()
        probs_p = self.p.probs()
        expected = dpo.tabular_expected_reward(probs_q, self.rewards) - beta * dpo.mean_kl(probs_q, probs_p)
        self.assertAlmostEqual(dpo.tabular_objective(probs_q, self.rewards, probs_p, beta), expected, places=12)
        with self.assertRaises(dpo.DPOError):
            dpo.tabular_objective(probs_q, self.rewards, probs_p, 0.0)


class TestCountsAndGradients(unittest.TestCase):
    def test_aggregate_counts(self):
        pairs = [(0, 1, 2), (0, 1, 2), (1, 2, 0), (0, 2, 1)]
        counts = dpo.aggregate_counts(pairs, 2, 3)
        self.assertEqual(counts[0][1][2], 2)
        self.assertEqual(counts[0][2][1], 1)
        self.assertEqual(counts[1][2][0], 1)
        self.assertEqual(dpo.total_pairs(counts), 4)
        with self.assertRaises(dpo.DPOError):
            dpo.aggregate_counts([], 2, 3)

    def test_dpo_tabular_grad_single_pair_analytic(self):
        ref = dpo.TabularPolicy([[0.0, 0.0, 0.0]])
        policy = dpo.TabularPolicy([[0.5, -0.3, 0.1]])  # m(0,1) = β[(0.5+...) − (−0.3+...)] = β·0.8
        counts = dpo.aggregate_counts([(0, 0, 1)], 1, 3)
        beta = 0.7
        res = dpo.dpo_tabular_grad(policy, ref, counts, beta)
        margin = beta * (0.5 - (-0.3))
        weight = dpo.sigmoid(-margin)
        self.assertAlmostEqual(res["loss"], dpo.dpo_loss_from_margin(margin), places=12)
        self.assertAlmostEqual(res["mean_weight"], weight, places=12)
        self.assertAlmostEqual(res["mean_margin"], margin, places=12)
        grad = res["grad"]
        self.assertAlmostEqual(grad[0][0], -beta * weight, places=12)
        self.assertAlmostEqual(grad[0][1], beta * weight, places=12)
        self.assertAlmostEqual(grad[0][2], 0.0, places=12)
        self.assertAlmostEqual(sum(grad[0]), 0.0, places=12)

    def test_dpo_tabular_grad_matches_numeric(self):
        rng = random.Random(11)
        ref_logits = [[rng.gauss(0, 0.4) for _ in range(3)] for _ in range(2)]
        ref = dpo.TabularPolicy(ref_logits)
        policy = dpo.TabularPolicy([[v + rng.gauss(0, 0.3) for v in row] for row in ref_logits])
        pairs = [(rng.randrange(2), *rng.sample(range(3), 2)) for _ in range(15)]
        counts = dpo.aggregate_counts(pairs, 2, 3)
        res = dpo.dpo_tabular_grad(policy, ref, counts, 1.3)
        eps = 1e-6
        flat = policy.flatten()
        for x in range(2):
            for k in range(3):
                idx = x * 3 + k
                plus = dpo.TabularPolicy.from_flat([v + (eps if i == idx else 0.0) for i, v in enumerate(flat)], 2, 3)
                minus = dpo.TabularPolicy.from_flat([v - (eps if i == idx else 0.0) for i, v in enumerate(flat)], 2, 3)
                num = (dpo.dpo_tabular_grad(plus, ref, counts, 1.3)["loss"] - dpo.dpo_tabular_grad(minus, ref, counts, 1.3)["loss"]) / (2 * eps)
                self.assertAlmostEqual(res["grad"][x][k], num, places=6)

    def test_dpo_tabular_grad_unweighted_difference(self):
        ref = dpo.TabularPolicy([[0.0, 0.0, 0.0]])
        policy = dpo.TabularPolicy([[1.0, -0.5, 0.0]])
        counts = dpo.aggregate_counts([(0, 0, 1)], 1, 3)
        beta = 1.0
        weighted = dpo.dpo_tabular_grad(policy, ref, counts, beta, weight_mode="dpo")
        unweighted = dpo.dpo_tabular_grad(policy, ref, counts, beta, weight_mode="unweighted")
        self.assertAlmostEqual(unweighted["mean_weight"], 1.0)
        self.assertAlmostEqual(unweighted["grad"][0][0], -beta)
        self.assertAlmostEqual(unweighted["grad"][0][1], beta)
        self.assertLess(abs(weighted["grad"][0][0]), abs(unweighted["grad"][0][0]))
        # 손실 값 자체는 같은 로지스틱 손실(m=1.5 → softplus(−1.5))
        self.assertAlmostEqual(weighted["loss"], dpo.dpo_loss_from_margin(1.5), places=12)
        self.assertAlmostEqual(unweighted["loss"], weighted["loss"], places=12)
        with self.assertRaises(dpo.DPOError):
            dpo.dpo_tabular_grad(policy, ref, counts, beta, weight_mode="other")

    def test_dpo_tabular_grad_at_init_and_beta_scaling(self):
        ref = dpo.TabularPolicy([[0.2, -0.1, 0.4], [0.0, 0.3, -0.2]])
        counts = dpo.aggregate_counts([(0, 0, 2), (0, 1, 2), (1, 2, 0)], 2, 3)
        res = dpo.dpo_tabular_grad(ref, ref, counts, 1.0)
        self.assertAlmostEqual(res["loss"], LN2, places=12)
        self.assertAlmostEqual(res["mean_weight"], 0.5, places=12)
        self.assertAlmostEqual(res["mean_margin"], 0.0, places=12)
        res2 = dpo.dpo_tabular_grad(ref, ref, counts, 2.5)
        self.assertAlmostEqual(res2["loss"], LN2, places=12)
        for x in range(2):
            for k in range(3):
                self.assertAlmostEqual(res2["grad"][x][k], 2.5 * res["grad"][x][k], places=12)

    def test_dpo_tabular_grad_invariances(self):
        ref = dpo.TabularPolicy([[0.1, -0.2, 0.0], [0.3, 0.0, -0.3]])
        counts = dpo.aggregate_counts([(0, 0, 1), (1, 2, 0), (0, 2, 1)], 2, 3)
        base = dpo.dpo_tabular_grad(ref, ref, counts, 1.0)
        # 프롬프트 0의 모든 로짓에 상수를 더해도 확률은 그대로 → 손실·그래디언트 불변
        shifted = dpo.TabularPolicy([[v + 5.0 for v in ref.logits[0]], ref.logits[1]])
        res = dpo.dpo_tabular_grad(shifted, ref, counts, 1.0)
        self.assertAlmostEqual(res["loss"], base["loss"], places=10)
        for k in range(3):
            self.assertAlmostEqual(res["grad"][0][k], base["grad"][0][k], places=10)
        # counts 두 배 → 손실·그래디언트는 그대로(평균이므로)
        doubled = [[[c * 2 for c in row] for row in x] for x in counts]
        res2 = dpo.dpo_tabular_grad(ref, ref, doubled, 1.0)
        self.assertAlmostEqual(res2["loss"], base["loss"], places=12)
        self.assertAlmostEqual(res2["grad"][0][0], base["grad"][0][0], places=12)

    def test_dpo_tabular_grad_errors(self):
        ref = dpo.TabularPolicy([[0.0, 0.0]])
        counts = dpo.aggregate_counts([(0, 0, 1)], 1, 2)
        with self.assertRaises(dpo.DPOError):
            dpo.dpo_tabular_grad(ref, dpo.TabularPolicy([[0.0, 0.0], [0.0, 0.0]]), counts, 1.0)
        with self.assertRaises(dpo.DPOError):
            dpo.dpo_tabular_grad(ref, ref, [[[0, 0]]], 1.0)
        with self.assertRaises(dpo.DPOError):
            dpo.dpo_tabular_grad(ref, ref, [[[0, 0], [0, 0]]], 1.0)
        with self.assertRaises(dpo.DPOError):
            dpo.dpo_tabular_grad(ref, ref, [[[0, 0], [0, 0]]], 1.0)
        with self.assertRaises(dpo.DPOError):
            dpo.dpo_tabular_grad(ref, ref, [[[1, 0], [0, 0]]], 1.0)  # w==l 칸에 count

    def test_accuracy_from_counts(self):
        ref = dpo.TabularPolicy([[0.0, 0.0]])
        counts_ok = dpo.aggregate_counts([(0, 0, 1)], 1, 2)
        counts_bad = dpo.aggregate_counts([(0, 1, 0)], 1, 2)
        counts_mix = dpo.aggregate_counts([(0, 0, 1), (0, 1, 0)], 1, 2)
        # policy logit0 > logit1 → (0,1) 쌍은 맞고 (1,0) 쌍은 틀림
        policy = dpo.TabularPolicy([[1.0, -1.0]])
        self.assertEqual(dpo.accuracy_from_counts(policy, ref, counts_ok), 1.0)
        self.assertEqual(dpo.accuracy_from_counts(policy, ref, counts_bad), 0.0)
        self.assertEqual(dpo.accuracy_from_counts(policy, ref, counts_mix), 0.5)
        equal = dpo.TabularPolicy([[0.0, 0.0]])
        self.assertEqual(dpo.accuracy_from_counts(equal, ref, counts_ok), 0.0)
        with self.assertRaises(dpo.DPOError):
            dpo.accuracy_from_counts(policy, ref, [[[0, 0], [0, 0]]])


class TestOptimalPolicies(unittest.TestCase):
    def setUp(self):
        self.ref_logits = [[0.4, -0.2, 0.0], [-0.1, 0.2, 0.5]]
        self.rewards = [[1.0, 0.3, -0.5], [0.2, -0.4, 0.9]]

    def test_optimal_policy_logits_formula(self):
        beta = 0.5
        logits = dpo.optimal_policy_logits(self.ref_logits, self.rewards, beta)
        for x in range(2):
            for y in range(3):
                self.assertAlmostEqual(logits[x][y], self.ref_logits[x][y] + self.rewards[x][y] / beta, places=12)
        probs = dpo.optimal_policy(self.ref_logits, self.rewards, beta).probs()
        ref_probs = dpo.TabularPolicy(self.ref_logits).probs()
        for x in range(2):
            self.assertAlmostEqual(sum(probs[x]), 1.0, places=12)
            for y in range(3):
                expected = ref_probs[x][y] * math.exp(self.rewards[x][y] / beta)
                self.assertAlmostEqual(probs[x][y] / expected, probs[x][0] / (ref_probs[x][0] * math.exp(self.rewards[x][0] / beta)), places=10)

    def test_optimal_objective_equals_policy_objective(self):
        for beta in (0.1, 0.5, 1.0, 3.0):
            opt = dpo.optimal_policy(self.ref_logits, self.rewards, beta)
            ref_probs = dpo.TabularPolicy(self.ref_logits).probs()
            j_policy = dpo.tabular_objective(opt.probs(), self.rewards, ref_probs, beta)
            j_star = dpo.optimal_objective(self.ref_logits, self.rewards, beta)
            self.assertAlmostEqual(j_policy, j_star, places=10)
            # 최적해는 어떤 정책보다 목표가 크거나 같다(참조 정책 포함)
            self.assertGreaterEqual(j_star, dpo.tabular_objective(ref_probs, self.rewards, ref_probs, beta) - 1e-12)

    def test_optimal_objective_limits(self):
        ref_probs = dpo.TabularPolicy(self.ref_logits).probs()
        ref_reward = dpo.tabular_expected_reward(ref_probs, self.rewards)
        max_reward = sum(max(row) for row in self.rewards) / len(self.rewards)
        self.assertAlmostEqual(dpo.optimal_objective(self.ref_logits, self.rewards, 1e4), ref_reward, places=3)
        self.assertAlmostEqual(dpo.optimal_objective(self.ref_logits, self.rewards, 1e-4), max_reward, delta=1e-3)
        # J*는 β에 대해 단조 감소(β가 커지면 보상보다 KL을 중시)
        values = [dpo.optimal_objective(self.ref_logits, self.rewards, b) for b in (0.1, 0.5, 1.0, 2.0, 5.0)]
        self.assertTrue(all(a > b for a, b in zip(values, values[1:])))

    def test_optimal_policy_validation(self):
        with self.assertRaises(dpo.DPOError):
            dpo.optimal_policy_logits(self.ref_logits, self.rewards[:1], 1.0)
        with self.assertRaises(dpo.DPOError):
            dpo.optimal_policy_logits(self.ref_logits, [[1.0, 2.0]], 1.0)
        with self.assertRaises(dpo.DPOError):
            dpo.optimal_objective(self.ref_logits, self.rewards, 0.0)
        with self.assertRaises(dpo.DPOError):
            dpo.optimal_objective([], [], 1.0)

    def test_implicit_reward_matrix_and_error(self):
        beta = 0.8
        opt = dpo.optimal_policy(self.ref_logits, self.rewards, beta)
        ref = dpo.TabularPolicy(self.ref_logits)
        r_hat = dpo.implicit_reward_matrix(opt, ref, beta)
        for x in range(2):
            # 프롬프트별 상수만 다르고 보상 차이는 정확히 복원
            offsets = [r_hat[x][y] - self.rewards[x][y] for y in range(3)]
            for o in offsets:
                self.assertAlmostEqual(o, offsets[0], places=9)
        err = dpo.implicit_reward_error(opt, ref, self.rewards, beta)
        self.assertAlmostEqual(err["centered_mae"], 0.0, places=9)
        self.assertAlmostEqual(err["correlation"], 1.0, places=9)

    def test_implicit_reward_error_nonzero_for_ref(self):
        ref = dpo.TabularPolicy(self.ref_logits)
        err = dpo.implicit_reward_error(ref, ref, self.rewards, 1.0)
        # 참조 정책의 암묵적 보상은 모두 0 → 상관계수는 정의 불가(nan), MAE는 0보다 크다
        self.assertTrue(math.isnan(err["correlation"]))
        self.assertGreater(err["centered_mae"], 0.0)

    def test_train_tabular_dpo_converges_toward_optimum(self):
        # 응답 2개짜리 단순 bandit: 모든 쌍이 응답 0을 선호
        ref = dpo.TabularPolicy([[0.0, 0.0]])
        counts = dpo.aggregate_counts([(0, 0, 1)] * 50, 1, 2)
        beta = 0.5
        policy, history = dpo.train_tabular_dpo(
            ref, counts, beta=beta, steps=300, lr=0.05, record_every=50,
            eval_fn=lambda p: {"kl": dpo.mean_kl(p.probs(), ref.probs()), "gap": beta * (dpo.mean_kl(ref.probs(), p.probs()) + dpo.mean_kl(p.probs(), ref.probs()))},
        )
        self.assertEqual(len(history), 7)
        self.assertEqual(history[0]["step"], 0.0)
        self.assertLess(policy.log_prob(0, 0), 0.0)
        self.assertGreater(policy.log_prob(0, 0), policy.log_prob(0, 1))
        self.assertGreater(history[-1]["kl"], 0.0)
        res = dpo.dpo_tabular_grad(policy, ref, counts, beta)
        res0 = dpo.dpo_tabular_grad(ref, ref, counts, beta)
        self.assertLess(res["loss"], res0["loss"])
        self.assertLess(res["mean_weight"], res0["mean_weight"])

    def test_train_tabular_dpo_errors(self):
        ref = dpo.TabularPolicy([[0.0, 0.0]])
        counts = dpo.aggregate_counts([(0, 0, 1)], 1, 2)
        with self.assertRaises(dpo.DPOError):
            dpo.train_tabular_dpo(ref, counts, steps=0)
        with self.assertRaises(dpo.DPOError):
            dpo.train_tabular_dpo(ref, counts, beta=-1.0)
        with self.assertRaises(dpo.DPOError):
            dpo.train_tabular_dpo(ref, counts, steps=5, init_policy=dpo.TabularPolicy([[0.0, 0.0, 0.0]]))
        with self.assertRaises(dpo.DPOError):
            dpo.train_tabular_dpo(ref, [[[0]]], steps=5)


# ---------------------------------------------------------------------------
# MarkovLM와 시퀀스 DPO
# ---------------------------------------------------------------------------
class TestMarkovLM(unittest.TestCase):
    def setUp(self):
        self.vocab, self.length, self.prompts = 3, 2, 2
        rng = random.Random(5)
        self.theta = [rng.gauss(0.0, 0.6) for _ in range(self.prompts * (self.vocab + 1) * self.vocab)]
        self.model = dpo.MarkovLM(self.theta, self.vocab, self.length, self.prompts)

    def test_all_sequences(self):
        seqs = dpo.all_sequences(3, 2)
        self.assertEqual(len(seqs), 9)
        self.assertEqual(seqs[0], (0, 0))
        self.assertEqual(seqs[-1], (2, 2))
        self.assertEqual(len(set(seqs)), 9)
        with self.assertRaises(dpo.DPOError):
            dpo.all_sequences(0, 2)

    def test_markov_model_validation_and_layout(self):
        self.assertEqual(self.model.n_states, 4)
        self.assertEqual(self.model.n_params, 24)
        self.assertEqual(self.model.index(1, 3, 2), (1 * 4 + 3) * 3 + 2)
        self.assertEqual(self.model.logits(0, 0), self.theta[0:3])
        probs = self.model.state_probs(1, 3)
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        with self.assertRaises(dpo.DPOError):
            self.model.index(2, 0, 0)
        with self.assertRaises(dpo.DPOError):
            self.model.logits(0, 4)
        with self.assertRaises(dpo.DPOError):
            dpo.MarkovLM(self.theta[:-1], self.vocab, self.length, self.prompts)
        with self.assertRaises(dpo.DPOError):
            self.model.sequence_log_prob(0, (0, 1, 2))
        with self.assertRaises(dpo.DPOError):
            self.model.sequence_log_prob(0, (0, 3))

    def test_sequence_log_prob_manual_product(self):
        seq = (1, 2)
        p0 = self.model.state_probs(0, self.vocab)  # BOS
        p1 = self.model.state_probs(0, 1)  # 이전 토큰 1
        expected = math.log(p0[1]) + math.log(p1[2])
        self.assertAlmostEqual(self.model.sequence_log_prob(0, seq), expected, places=12)
        self.assertAlmostEqual(self.model.sequence_prob(0, seq), math.exp(expected), places=12)

    def test_full_distribution_sums_to_one(self):
        seqs = dpo.all_sequences(self.vocab, self.length)
        probs = dpo.markov_prob_matrix(self.theta, self.prompts, self.vocab, seqs)
        for row in probs:
            self.assertAlmostEqual(sum(row), 1.0, places=12)
            self.assertTrue(all(v > 0.0 for v in row))

    def test_logprob_matrix_matches_model(self):
        seqs = dpo.all_sequences(self.vocab, self.length)
        matrix = dpo.markov_logprob_matrix(self.theta, self.prompts, self.vocab, seqs)
        for p in range(self.prompts):
            for idx, seq in enumerate(seqs):
                self.assertAlmostEqual(matrix[p][idx], self.model.sequence_log_prob(p, seq), places=12)

    def test_copy_independent(self):
        clone = self.model.copy()
        clone.theta[0] = 99.0
        self.assertNotEqual(clone.theta[0], self.model.theta[0])

    def test_markov_tables(self):
        probs, logs = dpo.markov_tables(self.theta, self.prompts, self.vocab)
        self.assertEqual(len(probs), self.prompts)
        self.assertEqual(len(probs[0]), self.vocab + 1)
        for p in range(self.prompts):
            for s in range(self.vocab + 1):
                self.assertAlmostEqual(sum(probs[p][s]), 1.0, places=12)
                for a, b in zip(probs[p][s], logs[p][s]):
                    self.assertAlmostEqual(a, math.exp(b), places=12)
        with self.assertRaises(dpo.DPOError):
            dpo.markov_tables(self.theta[:-1], self.prompts, self.vocab)

    def test_sequence_log_prob_state_shift_invariance(self):
        # BOS 상태의 로짓에 상수를 더해도 모든 시퀀스의 확률은 그대로
        shifted = list(self.theta)
        base = (0 * (self.vocab + 1) + self.vocab) * self.vocab
        for v in range(self.vocab):
            shifted[base + v] += 4.0
        for seq in [(0, 1), (1, 1), (2, 0)]:
            self.assertAlmostEqual(self.model.sequence_log_prob(0, seq), dpo.MarkovLM(shifted, self.vocab, self.length, self.prompts).sequence_log_prob(0, seq), places=10)

    def test_accumulate_grad_matches_log_prob_derivative(self):
        seqs = dpo.all_sequences(self.vocab, self.length)
        seq = seqs[4]
        probs, _ = dpo.markov_tables(self.theta, self.prompts, self.vocab)
        grad = [0.0] * len(self.theta)
        dpo.accumulate_markov_log_prob_grad(grad, probs, 1, seq, 1.0, self.vocab)
        eps = 1e-6
        for i in range(len(self.theta)):
            plus = list(self.theta)
            minus = list(self.theta)
            plus[i] += eps
            minus[i] -= eps
            num = (
                dpo.MarkovLM(plus, self.vocab, self.length, self.prompts).sequence_log_prob(1, seq)
                - dpo.MarkovLM(minus, self.vocab, self.length, self.prompts).sequence_log_prob(1, seq)
            ) / (2 * eps)
            self.assertAlmostEqual(grad[i], num, places=6)

    def test_accumulate_grad_scales_and_row_sum_zero(self):
        seq = (0, 1)
        probs, _ = dpo.markov_tables(self.theta, self.prompts, self.vocab)
        g1 = [0.0] * len(self.theta)
        g2 = [0.0] * len(self.theta)
        dpo.accumulate_markov_log_prob_grad(g1, probs, 0, seq, 1.0, self.vocab)
        dpo.accumulate_markov_log_prob_grad(g2, probs, 0, seq, -2.5, self.vocab)
        for a, b in zip(g1, g2):
            self.assertAlmostEqual(b, -2.5 * a, places=12)
        # 각 상태 행에서 (one-hot − p)의 합은 0
        for p in range(self.prompts):
            for s in range(self.vocab + 1):
                base = (p * (self.vocab + 1) + s) * self.vocab
                self.assertAlmostEqual(sum(g1[base:base + self.vocab]), 0.0, places=12)

    def test_markov_metrics(self):
        seqs = dpo.all_sequences(self.vocab, self.length)
        rng = random.Random(6)
        rewards = [[rng.gauss(0, 1) for _ in seqs] for _ in range(self.prompts)]
        log_rows = dpo.markov_logprob_matrix(self.theta, self.prompts, self.vocab, seqs)
        prob_rows = [[math.exp(v) for v in row] for row in log_rows]
        self.assertAlmostEqual(dpo.markov_expected_reward(prob_rows, rewards), dpo.tabular_expected_reward(prob_rows, rewards), places=12)
        self.assertEqual(dpo.markov_kl(prob_rows, log_rows, log_rows), 0.0)
        other_theta = list(self.theta)
        other_theta[0] += 0.5
        other_logs = dpo.markov_logprob_matrix(other_theta, self.prompts, self.vocab, seqs)
        other_probs = [[math.exp(v) for v in row] for row in other_logs]
        self.assertGreater(dpo.markov_kl(prob_rows, log_rows, other_logs), 0.0)
        self.assertGreater(dpo.markov_kl(other_probs, other_logs, log_rows), 0.0)

    def test_sequence_pair_accuracy(self):
        log_rows = [[-1.0, -2.0, -3.0], [-1.0, -2.0, -3.0]]
        ref_rows = [[-1.5, -1.5, -1.5], [-1.5, -1.5, -1.5]]
        pairs = [(0, 0, 1), (1, 0, 2)]
        self.assertEqual(dpo.sequence_pair_accuracy(log_rows, ref_rows, pairs), 1.0)
        self.assertEqual(dpo.sequence_pair_accuracy(log_rows, ref_rows, [(0, 1, 0), (1, 2, 0)]), 0.0)
        self.assertEqual(dpo.sequence_pair_accuracy(log_rows, ref_rows, [(0, 0, 1), (0, 1, 0)]), 0.5)
        with self.assertRaises(dpo.DPOError):
            dpo.sequence_pair_accuracy(log_rows, ref_rows, [])

    def test_optimal_sequence_policy_and_objective(self):
        seqs = dpo.all_sequences(self.vocab, self.length)
        rewards = [[(i % 4) - 1.5 for i in range(len(seqs))] for _ in range(self.prompts)]
        ref_logs = dpo.markov_logprob_matrix(self.theta, self.prompts, self.vocab, seqs)
        for beta in (0.3, 1.0, 2.5):
            probs, logs = dpo.optimal_sequence_policy(ref_logs, rewards, beta)
            for p in range(self.prompts):
                self.assertAlmostEqual(sum(probs[p]), 1.0, places=12)
                # log π* − log π_ref − r/β 가 프롬프트 안에서 상수
                vals = [logs[p][j] - ref_logs[p][j] - rewards[p][j] / beta for j in range(len(seqs))]
                for v in vals:
                    self.assertAlmostEqual(v, vals[0], places=9)
            j_policy = dpo.markov_expected_reward(probs, rewards) - beta * dpo.markov_kl(probs, logs, ref_logs)
            j_star = dpo.optimal_sequence_objective(ref_logs, rewards, beta)
            self.assertAlmostEqual(j_policy, j_star, places=9)

    def test_matrix_tv(self):
        a = [[0.5, 0.5], [1.0, 0.0]]
        b = [[0.5, 0.5], [0.0, 1.0]]
        self.assertAlmostEqual(dpo.matrix_tv(a, b), 0.5)
        self.assertEqual(dpo.matrix_tv(a, a), 0.0)


class TestSequenceDPO(unittest.TestCase):
    def setUp(self):
        self.vocab, self.length, self.prompts = 3, 2, 2
        self.seqs = dpo.all_sequences(self.vocab, self.length)
        rng = random.Random(21)
        self.ref_theta = [rng.gauss(0.0, 0.5) for _ in range(self.prompts * (self.vocab + 1) * self.vocab)]
        self.theta = [v + rng.gauss(0.0, 0.2) for v in self.ref_theta]
        self.ref_log_rows = dpo.markov_logprob_matrix(self.ref_theta, self.prompts, self.vocab, self.seqs)
        self.pairs = [(rng.randrange(self.prompts), *rng.sample(range(len(self.seqs)), 2)) for _ in range(12)]

    def test_sequence_dpo_grad_matches_numeric(self):
        res = dpo.sequence_dpo_grad(self.theta, self.ref_log_rows, self.pairs, self.seqs, self.prompts, self.vocab, 1.1)
        worst = _finite_grad_check(
            lambda th: dpo.sequence_dpo_grad(th, self.ref_log_rows, self.pairs, self.seqs, self.prompts, self.vocab, 1.1),
            self.theta,
        )
        self.assertLess(worst, 1e-6)
        self.assertEqual(len(res["grad"]), len(self.theta))
        self.assertGreater(res["n_pairs"], 0)

    def test_sequence_dpo_grad_at_ref_init(self):
        res = dpo.sequence_dpo_grad(self.ref_theta, self.ref_log_rows, self.pairs, self.seqs, self.prompts, self.vocab, 0.7)
        self.assertAlmostEqual(res["loss"], LN2, places=12)
        self.assertAlmostEqual(res["mean_weight"], 0.5, places=12)
        self.assertAlmostEqual(res["mean_margin"], 0.0, places=12)
        # β를 두 배로 하면 그래디언트도 두 배(마진 0이라 가중치는 그대로 0.5)
        res2 = dpo.sequence_dpo_grad(self.ref_theta, self.ref_log_rows, self.pairs, self.seqs, self.prompts, self.vocab, 1.4)
        for a, b in zip(res["grad"], res2["grad"]):
            self.assertAlmostEqual(b, 2.0 * a, places=12)
        self.assertAlmostEqual(sum(res["grad"]), 0.0, places=9)

    def test_sequence_dpo_grad_unweighted_and_errors(self):
        beta = 1.0
        weighted = dpo.sequence_dpo_grad(self.theta, self.ref_log_rows, self.pairs, self.seqs, self.prompts, self.vocab, beta)
        unweighted = dpo.sequence_dpo_grad(self.theta, self.ref_log_rows, self.pairs, self.seqs, self.prompts, self.vocab, beta, weight_mode="unweighted")
        self.assertAlmostEqual(unweighted["mean_weight"], 1.0, places=12)
        self.assertAlmostEqual(unweighted["mean_margin"], weighted["mean_margin"], places=12)
        self.assertLess(weighted["mean_weight"], 1.0)
        self.assertNotAlmostEqual(sum(abs(x) for x in unweighted["grad"]), sum(abs(x) for x in weighted["grad"]), places=6)
        with self.assertRaises(dpo.DPOError):
            dpo.sequence_dpo_grad(self.theta, self.ref_log_rows, [], self.seqs, self.prompts, self.vocab, beta)
        with self.assertRaises(dpo.DPOError):
            dpo.sequence_dpo_grad(self.theta, self.ref_log_rows, [(0, 1, 1)], self.seqs, self.prompts, self.vocab, beta)
        with self.assertRaises(dpo.DPOError):
            dpo.sequence_dpo_grad(self.theta, self.ref_log_rows, [(5, 1, 2)], self.seqs, self.prompts, self.vocab, beta)
        with self.assertRaises(dpo.DPOError):
            dpo.sequence_dpo_grad(self.theta, self.ref_log_rows, self.pairs, self.seqs, self.prompts, self.vocab, beta, weight_mode="x")

    def test_sequence_sft_grad_matches_numeric_and_chosen_only(self):
        res = dpo.sequence_sft_grad(self.theta, self.pairs, self.seqs, self.prompts, self.vocab)
        worst = _finite_grad_check(
            lambda th: dpo.sequence_sft_grad(th, self.pairs, self.seqs, self.prompts, self.vocab),
            self.theta,
        )
        self.assertLess(worst, 1e-6)
        # rejected만 바꾼 쌍은 SFT 그래디언트에 영향을 주지 않는다
        swapped_pairs = [(p, w, (l + 1) % len(self.seqs) if (l + 1) % len(self.seqs) != w else (l + 2) % len(self.seqs)) for p, w, l in self.pairs]
        res2 = dpo.sequence_sft_grad(self.theta, swapped_pairs, self.seqs, self.prompts, self.vocab)
        for a, b in zip(res["grad"], res2["grad"]):
            self.assertAlmostEqual(a, b, places=12)
        with self.assertRaises(dpo.DPOError):
            dpo.sequence_sft_grad(self.theta, [], self.seqs, self.prompts, self.vocab)

    def test_sequence_objective_and_optimal(self):
        rewards = [[float(j % 3) for j in range(len(self.seqs))] for _ in range(self.prompts)]
        obj = dpo.sequence_objective(self.theta, self.ref_log_rows, rewards, self.seqs, self.prompts, self.vocab, 0.8)
        self.assertIn("expected_reward", obj)
        self.assertIn("kl", obj)
        self.assertAlmostEqual(obj["objective"], obj["expected_reward"] - 0.8 * obj["kl"], places=10)
        self.assertEqual(set(dpo.sequence_objective(self.ref_theta, self.ref_log_rows, rewards, self.seqs, self.prompts, self.vocab, 0.8).keys()), {"expected_reward", "kl", "objective"})

    def test_train_sequence_policy_dpo_and_sft(self):
        rewards = [[float(j % 4) for j in range(len(self.seqs))] for _ in range(self.prompts)]
        pairs = []
        for p in range(self.prompts):
            for _ in range(10):
                a, b = sorted(random.Random(p + len(pairs)).sample(range(len(self.seqs)), 2))
                pairs.append((p, a if rewards[p][a] >= rewards[p][b] else b, b if rewards[p][a] >= rewards[p][b] else a))
        ev = lambda th: {"kl": dpo.sequence_objective(th, self.ref_log_rows, rewards, self.seqs, self.prompts, self.vocab, 0.5)["kl"]}
        theta_dpo, hist_dpo = dpo.train_sequence_policy(
            self.ref_theta, pairs, self.seqs, self.prompts, self.vocab, mode="dpo", beta=0.5, steps=40, lr=0.05,
            record_every=20, eval_fn=ev,
        )
        self.assertEqual(len(hist_dpo), 3)
        self.assertEqual(hist_dpo[0]["step"], 0.0)
        self.assertAlmostEqual(hist_dpo[0]["kl"], 0.0, places=9)
        self.assertGreater(hist_dpo[-1]["kl"], 0.0)
        last_loss = dpo.sequence_dpo_grad(theta_dpo, self.ref_log_rows, pairs, self.seqs, self.prompts, self.vocab, 0.5)["loss"]
        first_loss = dpo.sequence_dpo_grad(self.ref_theta, self.ref_log_rows, pairs, self.seqs, self.prompts, self.vocab, 0.5)["loss"]
        self.assertLess(last_loss, first_loss)
        theta_sft, hist_sft = dpo.train_sequence_policy(
            self.ref_theta, pairs, self.seqs, self.prompts, self.vocab, mode="sft", steps=40, lr=0.05, record_every=20,
        )
        self.assertNotEqual(theta_sft, theta_dpo)
        self.assertLess(dpo.sequence_sft_grad(theta_sft, pairs, self.seqs, self.prompts, self.vocab)["loss"], dpo.sequence_sft_grad(self.ref_theta, pairs, self.seqs, self.prompts, self.vocab)["loss"])
        self.assertIn("mean_weight", hist_dpo[-1])
        self.assertEqual(hist_sft[-1]["mean_weight"], 1.0)

    def test_train_sequence_policy_errors(self):
        with self.assertRaises(dpo.DPOError):
            dpo.train_sequence_policy(self.ref_theta, self.pairs, self.seqs, self.prompts, self.vocab, mode="ppo", steps=2)
        with self.assertRaises(dpo.DPOError):
            dpo.train_sequence_policy(self.ref_theta[:-1], self.pairs, self.seqs, self.prompts, self.vocab, steps=2)
        with self.assertRaises(dpo.DPOError):
            dpo.train_sequence_policy(self.ref_theta, self.pairs, self.seqs, self.prompts, self.vocab, steps=0)
        with self.assertRaises(dpo.DPOError):
            dpo.train_sequence_policy(self.ref_theta, [], self.seqs, self.prompts, self.vocab, steps=1)


# ---------------------------------------------------------------------------
# experiment.py 도우미
# ---------------------------------------------------------------------------
class TestExperimentHelpers(unittest.TestCase):
    def test_mean_stdev(self):
        self.assertEqual(exp.mean([1.0, 2.0, 3.0]), 2.0)
        self.assertEqual(exp.stdev([3.0]), 0.0)
        self.assertEqual(exp.stdev([]), 0.0)
        self.assertAlmostEqual(exp.stdev([1.0, 2.0, 3.0]), 1.0, places=12)

    def test_round_clean(self):
        self.assertEqual(exp._round(0.0), 0.0)
        self.assertIsNone(exp._round(float("nan")))
        self.assertIsNone(exp._round(float("inf")))
        self.assertAlmostEqual(exp._round(3.743214e-5), 3.74321e-5, places=12)
        cleaned = exp._clean({"a": 1.23456789, "b": [0.000123456789, 2], "c": float("nan"), "d": True, "e": "x", "f": None})
        self.assertEqual(cleaned["a"], 1.23457)  # type: ignore[index]
        self.assertEqual(cleaned["b"], [0.000123457, 2])  # type: ignore[index]
        self.assertIsNone(cleaned["c"])  # type: ignore[index]
        self.assertIs(cleaned["d"], True)  # type: ignore[index]
        self.assertEqual(cleaned["e"], "x")  # type: ignore[index]
        self.assertIsNone(cleaned["f"])  # type: ignore[index]

    def test_save_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "res.json")
            saved = exp.save_results({"x": 0.123456789, "nested": {"y": [1, 2.5]}}, path)
            self.assertEqual(saved, path)
            loaded = exp.load_results(path)
            self.assertEqual(loaded["x"], 0.123457)
            self.assertEqual(loaded["nested"]["y"], [1, 2.5])

    def test_sample_bt_pairs(self):
        rewards = [[1.0, 0.0, -1.0], [0.2, 0.8, 0.1]]
        pairs_a, outcomes_a = exp.sample_bt_pairs(rewards, 200, 123)
        pairs_b, outcomes_b = exp.sample_bt_pairs(rewards, 200, 123)
        self.assertEqual(pairs_a, pairs_b)
        self.assertEqual(outcomes_a, outcomes_b)
        self.assertEqual(len(pairs_a), 200)
        self.assertEqual(len(outcomes_a), 200)
        self.assertTrue(all(p in (0, 1) and w != l and 0 <= w < 3 and 0 <= l < 3 for p, w, l in pairs_a))
        self.assertTrue(all(o in (0, 1) for o in outcomes_a))
        # outcome=1이면 chosen이 a, 0이면 b — 보상이 큰 쪽이 chosen으로 더 자주 뽑힌다
        chosen_rewards = [rewards[p][w] for p, w, l in pairs_a]
        self.assertGreater(mean_of(chosen_rewards), 0.0)
        with self.assertRaises(ValueError):
            exp.sample_bt_pairs([[1.0]], 10, 1)

    def test_sample_bt_ordered(self):
        rewards = [[1.0, 0.0, -1.0], [0.2, 0.8, 0.1]]
        rows = exp.sample_bt_ordered(rewards, 300, 77)
        rows2 = exp.sample_bt_ordered(rewards, 300, 77)
        self.assertEqual(rows, rows2)
        self.assertEqual(len(rows), 300)
        self.assertTrue(all(0 <= p < 2 and 0 <= a < 3 and 0 <= b < 3 and a != b and y in (0, 1) for p, a, b, y in rows))
        frac = exp.mean([float(y) for _, _, _, y in rows])
        self.assertGreater(frac, 0.3)
        self.assertLess(frac, 0.7)

    def test_bayes_pair_ceiling(self):
        rewards = [[1.0, -1.0]]
        ceiling = exp.bayes_pair_ceiling(rewards, [(0, 0, 1), (0, 1, 0)])
        self.assertAlmostEqual(ceiling, dpo.sigmoid(2.0))
        self.assertGreaterEqual(exp.bayes_pair_ceiling(rewards, [(0, 0, 1)]), 0.5)

    def test_e1_feature_and_reward_helpers(self):
        f1 = exp.make_e1_features()
        f2 = exp.make_e1_features()
        self.assertEqual(f1, f2)
        self.assertEqual(len(f1), exp.E1_PROMPTS)
        self.assertEqual(len(f1[0]), exp.E1_RESPONSES)
        self.assertEqual(len(f1[0][0]), exp.E1_DIM)
        rewards = exp.e1_rewards(f1)
        self.assertAlmostEqual(rewards[0][0], sum(w * v for w, v in zip(exp.E1_TRUE_WEIGHTS, f1[0][0])), places=12)
        diffs = exp.e1_pair_diffs(f1, [(0, 2, 1)])
        self.assertEqual(diffs, [[a - b for a, b in zip(f1[0][2], f1[0][1])]])
        ref = exp.e1_ref_logits()
        self.assertEqual(len(ref), exp.E1_PROMPTS)
        self.assertEqual(len(ref[0]), exp.E1_RESPONSES)

    def test_calibration_bins(self):
        probs = [0.05, 0.08, 0.55, 0.62, 0.95]
        labels = [0, 1, 1, 0, 1]
        bins = exp._calibration_bins(probs, labels, n_bins=10)
        self.assertEqual([b["bin_low"] for b in bins], [0.0, 0.5, 0.6, 0.9])
        by_low = {b["bin_low"]: b for b in bins}
        self.assertEqual(by_low[0.0]["count"], 2)
        self.assertAlmostEqual(by_low[0.0]["pred_mean"], 0.065)
        self.assertAlmostEqual(by_low[0.0]["empirical"], 0.5)
        self.assertEqual(by_low[0.5]["count"], 1)
        self.assertEqual(by_low[0.6]["count"], 1)
        self.assertEqual(by_low[0.9]["count"], 1)
        self.assertEqual(sum(b["count"] for b in bins), len(probs))
        self.assertEqual(exp._calibration_bins([1.0], [1], n_bins=4)[0]["bin_low"], 0.75)

    def test_sequence_rewards_hand_computed(self):
        seq = (1, 2, 3)
        # prompt 0: count(1)=1*1.0, count(4)=0, bigram (2,3) 있음 +0.8, 마지막==0 아님 → 1.8 * scale
        self.assertAlmostEqual(exp.sequence_rewards_for(seq, 0), exp.E3_REWARD_SCALE * 1.8)
        # prompt 1: count(2)=1*1.1, count(0)=0, bigram (4,1) 없음, 첫 토큰 3 아님 → 1.1 * scale
        self.assertAlmostEqual(exp.sequence_rewards_for(seq, 1), exp.E3_REWARD_SCALE * 1.1)
        seq2 = (3, 4, 1)
        # prompt 1: count(2)=0, count(0)=0, bigram (4,1) 있음 +0.9, 첫 토큰 3 +0.6 → 1.5 * scale
        self.assertAlmostEqual(exp.sequence_rewards_for(seq2, 1), exp.E3_REWARD_SCALE * 1.5)
        seqs = dpo.all_sequences(exp.E3_VOCAB, exp.E3_LENGTH)
        rewards = exp.e3_rewards(seqs)
        self.assertEqual(len(rewards), exp.E3_PROMPTS)
        self.assertEqual(len(rewards[0]), len(seqs))

    def test_e3_ref_theta_shape(self):
        theta = exp.e3_ref_theta()
        self.assertEqual(len(theta), exp.E3_PROMPTS * (exp.E3_VOCAB + 1) * exp.E3_VOCAB)

    def test_sample_bt_sequence_pairs(self):
        seqs = dpo.all_sequences(exp.E3_VOCAB, exp.E3_LENGTH)
        rewards = exp.e3_rewards(seqs)
        pairs_a = exp.sample_bt_sequence_pairs(rewards, 50, 321)
        pairs_b = exp.sample_bt_sequence_pairs(rewards, 50, 321)
        self.assertEqual(pairs_a, pairs_b)
        self.assertEqual(len(pairs_a), 50)
        self.assertTrue(all(0 <= p < exp.E3_PROMPTS and 0 <= w < len(seqs) and 0 <= l < len(seqs) and w != l for p, w, l in pairs_a))

    def test_histogram_edges(self):
        edges = [-4.0, -2.0, 0.0, 2.0]
        counts = exp._histogram([-5.0, -4.0, -3.0, -1.0, 0.0, 1.9, 2.0, 10.0], edges)
        self.assertEqual(len(counts), len(edges))  # 구간 3개 + 범위 밖 1개
        self.assertEqual(counts, [2, 1, 2, 3])
        self.assertEqual(sum(counts), 8)
        self.assertEqual(exp._histogram([], edges), [0, 0, 0, 0])

    def test_average_histories(self):
        runs = [
            [{"step": 0.0, "a": 1.0, "b": 2.0}, {"step": 1.0, "a": 3.0, "b": 4.0}],
            [{"step": 0.0, "a": 3.0, "b": 4.0}, {"step": 1.0, "a": 5.0, "b": 6.0}],
        ]
        avg = exp._average_histories(runs)
        self.assertEqual([p["step"] for p in avg], [0.0, 1.0])
        self.assertEqual(avg[0]["a"], 2.0)
        self.assertEqual(avg[1]["b"], 5.0)
        self.assertEqual(exp._average_histories([]), [])

    def test_compute_margin_grid(self):
        grid = exp.compute_margin_grid()
        self.assertEqual(len(grid["margins"]), 33)
        self.assertEqual(grid["margins"][0], -4.0)
        self.assertEqual(grid["margins"][-1], 4.0)
        mid = grid["margins"].index(0.0)
        self.assertAlmostEqual(grid["dpo_loss"][mid], LN2, places=12)
        self.assertAlmostEqual(grid["grad_weight"][mid], 0.5, places=12)
        weights = grid["grad_weight"]
        self.assertTrue(all(a > b for a, b in zip(weights, weights[1:])))
        self.assertEqual(grid["constant_weight"], [1.0] * 33)
        losses = grid["dpo_loss"]
        self.assertTrue(all(a > b for a, b in zip(losses, losses[1:])))

    def test_pair_margins_and_eval_factory(self):
        seqs = dpo.all_sequences(exp.E3_VOCAB, exp.E3_LENGTH)
        rewards = exp.e3_rewards(seqs)
        ref_theta = exp.e3_ref_theta()
        ref_logs = dpo.markov_logprob_matrix(ref_theta, exp.E3_PROMPTS, exp.E3_VOCAB, seqs)
        pairs = exp.sample_bt_sequence_pairs(rewards, 20, 5)
        margins = exp._pair_margins(ref_theta, ref_logs, pairs, seqs, 1.0)
        self.assertTrue(all(abs(m) < 1e-12 for m in margins))
        eval_fn = exp._sequence_eval_factory(ref_logs, rewards, seqs, pairs, pairs, 1.0)
        d = eval_fn(ref_theta)
        self.assertEqual(d["kl"], 0.0)
        self.assertEqual(d["heldout_accuracy"], 0.0)
        self.assertEqual(d["train_accuracy"], 0.0)
        self.assertAlmostEqual(d["objective"], d["expected_reward"], places=9)

    def test_sequence_final_metrics(self):
        seqs = dpo.all_sequences(exp.E3_VOCAB, exp.E3_LENGTH)
        rewards = exp.e3_rewards(seqs)
        ref_theta = exp.e3_ref_theta()
        ref_logs = dpo.markov_logprob_matrix(ref_theta, exp.E3_PROMPTS, exp.E3_VOCAB, seqs)
        pairs = exp.sample_bt_sequence_pairs(rewards, 20, 9)
        m = exp._sequence_final_metrics(ref_theta, ref_logs, rewards, seqs, pairs, pairs, 1.0)
        self.assertAlmostEqual(m["kl"], 0.0, places=9)
        ref_probs = [[math.exp(v) for v in row] for row in ref_logs]
        self.assertAlmostEqual(m["objective"], dpo.markov_expected_reward(ref_probs, rewards), places=9)
        self.assertGreater(m["optimal_objective"], m["objective"])
        self.assertEqual(m["heldout_accuracy"], 0.0)
        self.assertAlmostEqual(m["objective_gap"], m["optimal_objective"] - m["objective"], places=9)
        self.assertGreater(m["tv_to_optimal"], 0.0)

    def test_summary(self):
        s = exp._summary([1.0, 2.0, 3.0])
        self.assertEqual(s["mean"], 2.0)
        self.assertEqual(s["values"], [1.0, 2.0, 3.0])
        self.assertAlmostEqual(s["std"], 1.0, places=12)
        self.assertEqual(exp._summary([5.0])["std"], 0.0)


# ---------------------------------------------------------------------------
# 저장된 결과 JSON 검증
# ---------------------------------------------------------------------------
@unittest.skipUnless(os.path.exists(RESULT_PATH), "day19_results.json 없음 — experiment.py 먼저 실행")
class TestSavedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = exp.load_results(RESULT_PATH)

    def test_meta(self):
        meta = self.data["meta"]
        self.assertEqual(meta["day"], 19)
        self.assertEqual(meta["seed"], exp.SEED)
        self.assertTrue(meta["stdlib_only"])
        self.assertGreater(meta["elapsed_s"], 0.0)
        self.assertIn("DPO", meta["title"])

    def test_top_level_sections(self):
        for key in ("meta", "bt_reward_model", "dpo_bandit", "dpo_sequences", "gradient_weighting"):
            self.assertIn(key, self.data)
        self.assertNotIn("numpy", json.dumps(self.data["meta"]).lower())

    def test_bt_rm_scaling(self):
        e1 = self.data["bt_reward_model"]
        self.assertGreater(e1["bayes_ceiling"], 0.70)
        self.assertLess(e1["bayes_ceiling"], 0.95)
        scaling = e1["scaling"]
        self.assertEqual([row["n_pairs"] for row in scaling], list(exp.E1_SIZES))
        for row in scaling:
            for key in ("rm_accuracy", "rm_log_loss", "rm_brier", "dpo_accuracy"):
                self.assertGreaterEqual(row[key]["mean"], 0.0)
                self.assertGreaterEqual(row[key]["std"], 0.0)
            self.assertGreater(row["rm_accuracy"]["mean"], 0.45)
            self.assertLessEqual(row["rm_accuracy"]["mean"], 1.0)
            self.assertGreater(row["dpo_accuracy"]["mean"], 0.4)
        self.assertGreater(scaling[-1]["rm_accuracy"]["mean"], scaling[0]["rm_accuracy"]["mean"] + 0.05)
        self.assertGreater(scaling[-1]["dpo_accuracy"]["mean"], scaling[0]["dpo_accuracy"]["mean"] + 0.15)
        self.assertGreater(scaling[-1]["rm_accuracy"]["mean"], 0.73)
        self.assertGreater(scaling[-1]["dpo_accuracy"]["mean"], 0.70)
        self.assertGreater(scaling[0]["rm_log_loss"]["mean"], scaling[-1]["rm_log_loss"]["mean"])
        self.assertGreater(scaling[0]["rm_brier"]["mean"], scaling[-1]["rm_brier"]["mean"])
        self.assertLess(scaling[-1]["rm_gap_to_ceiling"], 0.05)
        self.assertLess(scaling[-1]["dpo_gap_to_ceiling"], 0.05)
        self.assertAlmostEqual(e1["scaling"][-1]["rm_gap_to_ceiling"], e1["bayes_ceiling"] - scaling[-1]["rm_accuracy"]["mean"], places=4)

    def test_bt_rm_calibration(self):
        calib = self.data["bt_reward_model"]["calibration"]
        self.assertEqual(calib["n_pairs"], exp.E1_CALIBRATION_SIZE)
        self.assertEqual(calib["seed"], exp.E1_CALIBRATION_SEED)
        bins = calib["bins"]
        self.assertGreaterEqual(len(bins), 8)
        self.assertLessEqual(len(bins), exp.CALIBRATION_BINS)
        self.assertEqual(sum(b["count"] for b in bins), exp.E1_TEST_PAIRS)
        for b in bins:
            self.assertGreater(b["count"], 0)
            self.assertGreaterEqual(b["pred_mean"], 0.0)
            self.assertLessEqual(b["pred_mean"], 1.0)
            self.assertGreaterEqual(b["empirical"], 0.0)
            self.assertLessEqual(b["empirical"], 1.0)
            self.assertAlmostEqual(b["empirical"], b["pred_mean"], delta=0.25)
        self.assertAlmostEqual(calib["mean_predicted"], calib["positive_rate"], delta=0.03)
        self.assertGreater(calib["brier"], 0.0)
        self.assertLess(calib["brier"], 0.25)
        self.assertGreater(calib["log_loss"], 0.0)
        self.assertLess(calib["log_loss"], 1.0)

    def test_bt_rm_weight_recovery(self):
        wr = self.data["bt_reward_model"]["weight_recovery"]
        self.assertEqual(len(wr["true"]), exp.E1_DIM)
        self.assertEqual(len(wr["learned"]), exp.E1_DIM)
        self.assertGreater(wr["cosine"], 0.99)
        self.assertLess(wr["mae_vs_scaled_true"], 0.1)
        self.assertGreater(wr["ls_scale"], 0.85)
        self.assertLess(wr["ls_scale"], 1.15)
        # 학습 가중치가 참 가중치와 같은 부호
        self.assertTrue(all(a * b > 0 for a, b in zip(wr["true"], wr["learned"])))

    def test_bandit_beta_results(self):
        e2 = self.data["dpo_bandit"]
        results = e2["beta_results"]
        self.assertEqual([r["beta"] for r in results], list(exp.E2_BETAS))
        for r in results:
            beta = r["beta"]
            self.assertGreaterEqual(r["kl"], 0.0)
            self.assertGreaterEqual(r["heldout_accuracy"], 0.6)
            self.assertLessEqual(r["heldout_accuracy"], 1.0)
            self.assertAlmostEqual(r["objective"], r["expected_reward"] - beta * r["kl"], places=4)
            self.assertGreaterEqual(r["optimal_objective"], r["objective"] - 1e-5)
            self.assertGreaterEqual(r["objective_gap"], 0.0)
            self.assertLess(r["objective_gap"], 0.01)
            self.assertGreaterEqual(r["tv_to_optimal"], 0.0)
            self.assertLess(r["tv_to_optimal"], 0.06)
            self.assertGreater(r["implicit_reward_correlation"], 0.98)
            self.assertLess(r["implicit_reward_centered_mae"], 0.1)
            self.assertAlmostEqual(r["optimal_objective"], r["optimal_expected_reward"] - beta * r["optimal_kl"], places=4)

    def test_bandit_beta_monotonicity(self):
        results = self.data["dpo_bandit"]["beta_results"]
        self.assertTrue(all(a["beta"] < b["beta"] for a, b in zip(results, results[1:])))
        for key in ("kl", "optimal_kl", "expected_reward", "optimal_expected_reward"):
            values = [r[key] for r in results]
            self.assertTrue(all(a > b for a, b in zip(values, values[1:])), key)
        # held-out 정확도는 β와 무관(부호만 보므로)
        accs = [r["heldout_accuracy"] for r in results]
        self.assertTrue(all(abs(a - accs[0]) < 1e-9 for a in accs))

    def test_bandit_frontier(self):
        e2 = self.data["dpo_bandit"]
        frontier = e2["frontier"]
        self.assertEqual(len(frontier), len(exp.E2_FRONTIER_BETAS))
        self.assertTrue(all(a["beta"] < b["beta"] for a, b in zip(frontier, frontier[1:])))
        # β가 커질수록 KL↓, 보상↓, 목표 J↓
        for key in ("kl", "expected_reward", "objective"):
            values = [f[key] for f in frontier]
            self.assertTrue(all(a > b for a, b in zip(values, values[1:])), key)
        self.assertGreaterEqual(frontier[0]["kl"], max(r["optimal_kl"] for r in e2["beta_results"]) - 1e-6)
        self.assertLessEqual(frontier[-1]["kl"], min(r["optimal_kl"] for r in e2["beta_results"]) + 1e-6)

    def test_bandit_reference_policy(self):
        e2 = self.data["dpo_bandit"]
        self.assertEqual(len(e2["ref_probs"]), exp.E2_PROMPTS)
        for row in e2["ref_probs"]:
            self.assertAlmostEqual(sum(row), 1.0, delta=1e-4)
        self.assertAlmostEqual(e2["ref_expected_reward"], dpo.tabular_expected_reward(e2["ref_probs"], e2["rewards"]), places=4)
        best_reward = sum(max(row) for row in e2["rewards"]) / exp.E2_PROMPTS
        self.assertGreater(best_reward, e2["ref_expected_reward"])
        self.assertLessEqual(max(r["expected_reward"] for r in e2["beta_results"]), best_reward + 1e-6)

    def test_bandit_training_curve(self):
        curve = self.data["dpo_bandit"]["training_curve"]
        self.assertEqual(curve["beta"], exp.E2_CURVE_BETA)
        pts = curve["points"]
        self.assertEqual(len(pts), exp.E2_STEPS // exp.E2_CURVE_EVERY + 1)
        self.assertEqual(pts[0]["step"], 0.0)
        self.assertEqual(pts[0]["kl"], 0.0)
        self.assertEqual(pts[-1]["step"], float(exp.E2_STEPS))
        final = next(r for r in self.data["dpo_bandit"]["beta_results"] if r["beta"] == exp.E2_CURVE_BETA)
        opt_obj = final["optimal_objective"]
        gaps = [opt_obj - p["objective"] for p in pts]
        self.assertGreater(gaps[0], gaps[-1] + 0.3)
        self.assertGreater(gaps[0], 0.3)
        self.assertLess(gaps[-1], 0.01)
        self.assertAlmostEqual(pts[-1]["objective"], final["objective"], places=5)
        self.assertAlmostEqual(pts[-1]["kl"], final["kl"], places=5)
        self.assertAlmostEqual(pts[-1]["heldout_accuracy"], final["heldout_accuracy"], places=6)
        # 기울기 가중치가 학습 중 감소(마진이 커지면 꺼진다)
        self.assertGreater(pts[1]["mean_weight"], pts[-1]["mean_weight"])

    def test_bandit_implicit_vs_true(self):
        rows = self.data["dpo_bandit"]["implicit_vs_true"]
        self.assertEqual(len(rows), exp.E2_PROMPTS * (exp.E2_RESPONSES * (exp.E2_RESPONSES - 1) // 2))
        corr = dpo.pearson_correlation([r["true_diff"] for r in rows], [r["implicit_diff"] for r in rows])
        self.assertGreater(corr, 0.95)
        # 차이의 부호가 같은 쌍이 대부분
        same_sign = sum(1 for r in rows if (r["true_diff"] > 0) == (r["implicit_diff"] > 0))
        self.assertEqual(same_sign, len(rows))

    def test_sequences_config_and_distribution(self):
        e3 = self.data["dpo_sequences"]
        self.assertEqual(e3["config"]["n_sequences"], exp.E3_VOCAB ** exp.E3_LENGTH)
        self.assertEqual(e3["config"]["n_params"], exp.E3_PROMPTS * (exp.E3_VOCAB + 1) * exp.E3_VOCAB)
        self.assertEqual(len(e3["rewards"]), exp.E3_PROMPTS)
        self.assertEqual(len(e3["ref_log_rows"]), exp.E3_PROMPTS)
        for row in e3["ref_log_rows"]:
            self.assertEqual(len(row), exp.E3_VOCAB ** exp.E3_LENGTH)
            self.assertAlmostEqual(sum(math.exp(v) for v in row), 1.0, places=5)
        self.assertGreater(e3["bayes_ceiling"], 0.75)
        self.assertLess(e3["bayes_ceiling"], 0.9)
        self.assertGreater(e3["ref_summary"]["reward_max"], e3["ref_summary"]["reward_min"])
        self.assertEqual(e3["ref_summary"]["n_params"], e3["config"]["n_params"])

    def test_sequences_beta_results(self):
        e3 = self.data["dpo_sequences"]
        results = e3["beta_results"]
        self.assertEqual([r["beta"] for r in results], list(exp.E3_BETAS))
        for r in results:
            beta = r["beta"]
            self.assertAlmostEqual(r["objective"], r["expected_reward"] - beta * r["kl"], places=4)
            self.assertGreaterEqual(r["objective_gap"], 0.0)
            self.assertLess(r["objective_gap"], 0.5)
            self.assertGreater(r["kl"], 0.0)
            self.assertGreaterEqual(r["tv_to_optimal"], 0.0)
            self.assertLessEqual(r["tv_to_optimal"], 1.0)
            self.assertGreater(r["heldout_accuracy"], 0.75)
            self.assertLess(r["heldout_accuracy"], e3["bayes_ceiling"] + 0.02)
            self.assertGreater(r["train_accuracy"], r["heldout_accuracy"] - 0.01)
            self.assertGreaterEqual(r["heldout_accuracy_std"], 0.0)
            self.assertLess(r["final_mean_weight"], 0.5)
            self.assertAlmostEqual(r["optimal_objective"], r["optimal_expected_reward"] - beta * r["optimal_kl"], places=4)

    def test_sequences_beta_monotonicity(self):
        results = self.data["dpo_sequences"]["beta_results"]
        for key in ("kl", "optimal_kl", "expected_reward", "optimal_expected_reward"):
            values = [r[key] for r in results]
            self.assertTrue(all(a > b for a, b in zip(values, values[1:])), key)

    def test_sequences_sft_baseline(self):
        e3 = self.data["dpo_sequences"]
        sft = e3["sft_baseline"]
        self.assertEqual(sft["method"], "sft")
        self.assertGreater(sft["kl"], 0.5)
        self.assertLess(sft["heldout_accuracy"], 0.7)
        self.assertLess(sft["heldout_accuracy"], min(r["heldout_accuracy"] for r in e3["beta_results"]) - 0.1)
        self.assertLess(sft["objective"], min(r["objective"] for r in e3["beta_results"]))
        self.assertGreater(sft["tv_to_optimal"], 0.4)
        self.assertLess(sft["expected_reward"], min(r["expected_reward"] for r in e3["beta_results"]))
        self.assertEqual(len(e3["sft_per_seed"]), len(exp.E3_SEEDS))

    def test_sequences_curves(self):
        e3 = self.data["dpo_sequences"]
        curves = e3["curves"]
        steps = curves["steps"]
        self.assertEqual(len(steps), exp.E3_STEPS // exp.E3_RECORD_EVERY + 1)
        self.assertEqual(steps[0], 0.0)
        self.assertEqual(steps[-1], float(exp.E3_STEPS))
        for key in curves["dpo"]:
            self.assertEqual(len(curves["dpo"][key]), len(steps))
        self.assertEqual(set(curves["dpo"].keys()), {str(b) for b in exp.E3_BETAS})
        self.assertEqual(len(curves["sft"]), len(steps))
        for beta_res in e3["beta_results"]:
            pts = curves["dpo"][str(beta_res["beta"])]
            self.assertAlmostEqual(pts[0]["kl"], 0.0, places=6)
            self.assertAlmostEqual(pts[0]["heldout_accuracy"], 0.0, places=6)
            self.assertAlmostEqual(pts[-1]["heldout_accuracy"], beta_res["heldout_accuracy"], places=5)
            self.assertAlmostEqual(pts[-1]["kl"], beta_res["kl"], places=4)
            self.assertAlmostEqual(pts[-1]["objective"], beta_res["objective"], places=4)
        sft_pts = curves["sft"]
        self.assertAlmostEqual(sft_pts[-1]["heldout_accuracy"], e3["sft_baseline"]["heldout_accuracy"], places=5)
        self.assertLess(sft_pts[-1]["kl"], 2.0)

    def test_sequences_margin_histogram(self):
        e3 = self.data["dpo_sequences"]
        hist = e3["margin_histogram"]
        bins = hist["bins"]
        self.assertEqual(len(hist["init"]), len(bins))
        self.assertEqual(len(hist["final"]), len(bins))
        self.assertEqual(sum(hist["init"]), exp.E3_TRAIN_PAIRS)
        self.assertEqual(sum(hist["final"]), exp.E3_TRAIN_PAIRS)
        # 시작은 θ=π_ref라 모든 마진이 0 → [0, 2) 구간에 전부
        self.assertEqual(hist["init"][bins.index(0.0)], exp.E3_TRAIN_PAIRS)
        self.assertGreater(hist["final_mean"], 1.5)
        self.assertGreater(hist["final"][bins.index(0.0)], 0)
        self.assertTrue(all(c >= 0 for c in hist["final"]))

    def test_gradient_weighting_grid(self):
        grid = self.data["gradient_weighting"]["margin_grid"]
        self.assertEqual(len(grid["margins"]), 33)
        self.assertEqual(grid["margins"][0], exp.E4_MARGIN_MIN)
        self.assertEqual(grid["margins"][-1], exp.E4_MARGIN_MAX)
        mid = grid["margins"].index(0.0)
        self.assertAlmostEqual(grid["dpo_loss"][mid], LN2, places=5)
        self.assertAlmostEqual(grid["grad_weight"][mid], 0.5, places=6)
        self.assertEqual(grid["constant_weight"], [1.0] * 33)
        self.assertTrue(all(a > b for a, b in zip(grid["grad_weight"], grid["grad_weight"][1:])))
        self.assertTrue(all(a > b for a, b in zip(grid["dpo_loss"], grid["dpo_loss"][1:])))

    def test_gradient_weighting_variants(self):
        e4 = self.data["gradient_weighting"]
        variants = e4["variants"]
        self.assertEqual(len(variants), 2 * len(exp.E2_UNWEIGHTED_BETAS))
        by_key = {(v["beta"], v["mode"]): v for v in variants}
        for beta in exp.E2_UNWEIGHTED_BETAS:
            dpo_v = by_key[(beta, "dpo")]
            unw = by_key[(beta, "unweighted")]
            self.assertLess(dpo_v["final"]["objective_gap"], 0.01)
            self.assertGreater(unw["final"]["objective_gap"], dpo_v["final"]["objective_gap"] * 10)
            self.assertGreater(unw["final"]["kl"], dpo_v["final"]["kl"])
            self.assertEqual(unw["final"]["mean_weight"], 1.0)
            self.assertLess(dpo_v["final"]["mean_weight"], 0.5)
            self.assertGreater(unw["final"]["mean_margin"], 10.0)
            self.assertLess(unw["final"]["objective"], dpo_v["final"]["objective"])
            self.assertGreater(unw["final"]["tv_to_optimal"], dpo_v["final"]["tv_to_optimal"])
            # DPO는 목표 갭이 줄어들며 수렴
            dpo_gaps = [p["objective_gap"] for p in dpo_v["curve"]]
            self.assertGreater(dpo_gaps[0], dpo_gaps[-1] + 0.1)
            self.assertLess(dpo_gaps[-1], 0.01)
            # unweighted는 중간에 최선을 찍고 다시 나빠진다(과최적화)
            unw_gaps = [p["objective_gap"] for p in unw["curve"]]
            self.assertLess(min(unw_gaps), unw_gaps[-1])
            self.assertGreater(unw_gaps[-1], min(unw_gaps) * 1.2)
            self.assertEqual(len(dpo_v["curve"]), exp.E4_STEPS // exp.E2_UNWEIGHTED_EVERY + 1)
            self.assertEqual(dpo_v["curve"][0]["step"], 0.0)
            self.assertEqual(dpo_v["curve"][-1]["step"], float(exp.E4_STEPS))


# ---------------------------------------------------------------------------
# 그림 파일
# ---------------------------------------------------------------------------
@unittest.skipUnless(os.path.exists(RESULT_PATH), "day19_results.json 없음 — experiment.py 먼저 실행")
class TestFigures(unittest.TestCase):
    def test_figure_files_exist(self):
        for name in ("day19_bt_rm_vs_dpo.png", "day19_dpo_frontier_sequences.png"):
            path = os.path.join(FIGURE_DIR, name)
            self.assertTrue(os.path.exists(path), name)
            self.assertGreater(os.path.getsize(path), 100_000)
            with open(path, "rb") as fh:
                self.assertEqual(fh.read(8), b"\x89PNG\r\n\x1a\n")

    def test_plot_functions_regenerate_to_temp(self):
        try:
            import matplotlib  # noqa: F401
        except Exception:  # pragma: no cover
            self.skipTest("matplotlib 미설치")
        try:
            from . import plot_results as plot
        except ImportError:
            import plot_results as plot  # type: ignore[no-redef]
        data = exp.load_results(RESULT_PATH)
        plot._set_korean_font()
        with tempfile.TemporaryDirectory() as tmp:
            p1 = plot.plot_bt_rm_vs_dpo(data, os.path.join(tmp, "a.png"))
            p2 = plot.plot_frontier_and_sequences(data, os.path.join(tmp, "b.png"))
            for p in (p1, p2):
                self.assertTrue(os.path.exists(p))
                self.assertGreater(os.path.getsize(p), 50_000)


if __name__ == "__main__":
    unittest.main()
