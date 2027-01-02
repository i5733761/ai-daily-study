"""Day 20 - experiment.py 도우미·축소 실험·저장 JSON·그림 검증."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import unittest

try:  # 패키지로 import 될 때
    from . import experiment as exp
    from . import ppo
except ImportError:  # 폴더 안에서 단독 실행될 때
    import experiment as exp  # type: ignore[no-redef]
    import ppo  # type: ignore[no-redef]

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_PATH = os.path.join(HERE, "results", "day20_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")

SAMPLE_REWARDS = [
    [1.0, 0.35, 0.10, 0.60, -0.30],
    [0.20, 0.95, 0.50, 0.05, -0.40],
]
TINY_PI_LOGITS = [[0.5, 0.0], [0.0, 0.5]]
TINY_REWARDS = [[0.2, 0.05], [0.5, 0.15]]
TINY_TRANS = [[[1.0, 0.0], [0.4, 0.6]], [[0.0, 1.0], [0.65, 0.35]]]
TINY_TERMINAL = [0.0, 1.5]


# ---------------------------------------------------------------------------
# 도우미
# ---------------------------------------------------------------------------
class TestExperimentHelpers(unittest.TestCase):
    def test_mean_stdev(self):
        self.assertAlmostEqual(exp.mean([1.0, 3.0, 5.0]), 3.0)
        self.assertEqual(exp.stdev([2.0]), 0.0)
        self.assertAlmostEqual(exp.stdev([2.0, 4.0]), math.sqrt(2.0))

    def test_round_and_clean(self):
        self.assertEqual(exp._round(0.0), 0.0)
        self.assertIsNone(exp._round(float("nan")))
        self.assertIsNone(exp._round(float("inf")))
        self.assertEqual(exp._round(1.23456789e-5, 4), float(f"{1.23456789e-5:.4g}"))
        cleaned = exp._clean({"a": 1.23456789, "b": [1, True, None, "x", 0.000123456789]})
        self.assertEqual(cleaned["a"], exp._round(1.23456789))
        self.assertEqual(cleaned["b"][0], 1)
        self.assertIs(cleaned["b"][1], True)
        self.assertIsNone(cleaned["b"][2])
        self.assertEqual(cleaned["b"][3], "x")
        self.assertEqual(cleaned["b"][4], exp._round(0.000123456789))

    def test_save_load_round_trip(self):
        payload = {"meta": {"day": 20}, "x": [1.5, 2.5], "flag": True}
        with tempfile.TemporaryDirectory() as tmp:
            path = exp.save_results(payload, os.path.join(tmp, "sub", "r.json"))
            self.assertTrue(os.path.exists(path))
            loaded = exp.load_results(path)
            self.assertEqual(loaded["meta"]["day"], 20)
            self.assertEqual(loaded["x"], [1.5, 2.5])
            self.assertIs(loaded["flag"], True)
            with open(path, encoding="utf-8") as fh:
                raw = json.load(fh)
            self.assertIn("meta", raw)

    def test_summary(self):
        s = exp._summary([1.0, 2.0, 3.0])
        self.assertAlmostEqual(s["mean"], 2.0)
        self.assertAlmostEqual(s["std"], 1.0)
        self.assertEqual(s["values"], [1.0, 2.0, 3.0])

    def test_optimal_actions(self):
        self.assertEqual(exp._optimal_actions([[0.1, 0.9, 0.5], [2.0, -1.0]]), [1, 0])


# ---------------------------------------------------------------------------
# 실험 1 도우미
# ---------------------------------------------------------------------------
class TestClipEpochHelpers(unittest.TestCase):
    def test_sample_clip_batch_counts_and_advantages(self):
        samples, observed = exp.sample_clip_batch(SAMPLE_REWARDS, 12, 0.8, seed=5)
        self.assertEqual(len(samples), 24)
        self.assertEqual(len(observed), 24)
        for p in range(2):
            obs_p = [r for pp, _, r in observed if pp == p]
            self.assertEqual(len(obs_p), 12)
            adv_p = [a for pp, _, a in samples if pp == p]
            self.assertAlmostEqual(sum(adv_p), 0.0, places=9)
        self.assertTrue(all(0 <= a < 5 for _, a, _ in samples))

    def test_sample_clip_batch_zero_noise_uses_true_rewards(self):
        samples, observed = exp.sample_clip_batch(SAMPLE_REWARDS, 20, 0.0, seed=6)
        for p, a, r in observed:
            self.assertAlmostEqual(r, SAMPLE_REWARDS[p][a], places=12)
        for p, a, adv in samples:
            batch_vals = [r for pp, _, r in observed if pp == p]
            self.assertAlmostEqual(adv, SAMPLE_REWARDS[p][a] - sum(batch_vals) / len(batch_vals), places=12)

    def test_sample_clip_batch_reproducible(self):
        s1, o1 = exp.sample_clip_batch(SAMPLE_REWARDS, 8, 0.8, seed=7)
        s2, o2 = exp.sample_clip_batch(SAMPLE_REWARDS, 8, 0.8, seed=7)
        s3, o3 = exp.sample_clip_batch(SAMPLE_REWARDS, 8, 0.8, seed=8)
        self.assertEqual(s1, s2)
        self.assertEqual(o1, o2)
        self.assertNotEqual(o1, o3)

    def test_sample_clip_batch_errors(self):
        with self.assertRaises(ppo.PPOError):
            exp.sample_clip_batch(SAMPLE_REWARDS, 0, 0.8, seed=1)
        with self.assertRaises(ppo.PPOError):
            exp.sample_clip_batch(SAMPLE_REWARDS, 4, -0.1, seed=1)
        with self.assertRaises(ppo.PPOError):
            exp.sample_clip_batch([], 4, 0.8, seed=1)

    def test_train_clip_epochs_run_structure(self):
        samples, observed = exp.sample_clip_batch(SAMPLE_REWARDS, 10, 0.0, seed=11)
        hist = exp.train_clip_epochs_run(SAMPLE_REWARDS, samples, observed, 0.2, epochs=6, lr=0.1)
        self.assertEqual(len(hist), 7)
        self.assertEqual(hist[0]["epoch"], 0.0)
        self.assertEqual(hist[-1]["epoch"], 6.0)
        for key in exp.FINAL_KEYS:
            self.assertIn(key, hist[-1])
        self.assertEqual(hist[0]["kl_to_old"], 0.0)
        self.assertEqual(hist[0]["clip_fraction"], 0.0)
        self.assertAlmostEqual(hist[0]["mean_ratio"], 1.0, places=12)
        self.assertAlmostEqual(hist[0]["entropy"], math.log(5), places=12)
        self.assertAlmostEqual(hist[0]["prob_on_optimal"], 0.2, places=12)
        self.assertAlmostEqual(hist[0]["expected_reward"],
                               sum(sum(r) for r in SAMPLE_REWARDS) / 10, places=12)
        for h in hist:
            self.assertGreaterEqual(h["kl_to_old"], 0.0)
            self.assertAlmostEqual(h["overfit_gap"], h["batch_is_estimate"] - h["expected_reward"], places=10)
            self.assertGreater(h["mean_ratio"], 0.0)

    def test_unclipped_never_clips(self):
        samples, observed = exp.sample_clip_batch(SAMPLE_REWARDS, 10, 0.8, seed=12)
        hist = exp.train_clip_epochs_run(SAMPLE_REWARDS, samples, observed, None, epochs=15, lr=0.1)
        for h in hist:
            self.assertEqual(h["clip_fraction"], 0.0)
            self.assertEqual(h["clipped_positive_fraction"], 0.0)
            self.assertEqual(h["clipped_negative_fraction"], 0.0)
        self.assertGreater(hist[-1]["max_abs_log_ratio"], 0.5)
        self.assertLess(hist[-1]["entropy"], hist[0]["entropy"])

    def test_clip_region_becomes_active(self):
        samples, observed = exp.sample_clip_batch(SAMPLE_REWARDS, 10, 0.8, seed=13)
        hist = exp.train_clip_epochs_run(SAMPLE_REWARDS, samples, observed, 0.2, epochs=30, lr=0.1)
        self.assertEqual(hist[0]["clip_fraction"], 0.0)
        self.assertGreater(max(h["clip_fraction"] for h in hist), 0.3)
        self.assertLess(hist[-1]["kl_to_old"], 0.3)
        self.assertAlmostEqual(hist[-1]["clip_fraction"],
                               hist[-1]["clipped_positive_fraction"] + hist[-1]["clipped_negative_fraction"], places=10)

    def test_train_clip_epochs_run_errors(self):
        samples, observed = exp.sample_clip_batch(SAMPLE_REWARDS, 4, 0.0, seed=14)
        with self.assertRaises(ppo.PPOError):
            exp.train_clip_epochs_run(SAMPLE_REWARDS, samples, observed, -0.1, epochs=2, lr=0.1)
        with self.assertRaises(ppo.PPOError):
            exp.train_clip_epochs_run(SAMPLE_REWARDS, samples, observed, 0.2, epochs=0, lr=0.1)

    def test_aggregate_clip_curves(self):
        samples, observed = exp.sample_clip_batch(SAMPLE_REWARDS, 6, 0.5, seed=15)
        run = exp.train_clip_epochs_run(SAMPLE_REWARDS, samples, observed, 0.2, epochs=4, lr=0.1)
        agg = exp.aggregate_clip_curves([run, run])
        self.assertEqual(agg["epochs"], [0.0, 1.0, 2.0, 3.0, 4.0])
        for key in exp.CURVE_KEYS:
            self.assertEqual(len(agg[key]["mean"]), 5)
            self.assertEqual(len(agg[key]["std"]), 5)
            for a, b in zip(agg[key]["mean"], [h[key] for h in run]):
                self.assertAlmostEqual(a, b, places=12)
            for s in agg[key]["std"]:
                self.assertEqual(s, 0.0)
        with self.assertRaises(ppo.PPOError):
            exp.aggregate_clip_curves([])

    def test_clip_surrogate_curve_shape_and_values(self):
        cur = exp.clip_surrogate_curve()
        self.assertEqual(cur["clip_eps"], 0.2)
        self.assertEqual(len(cur["rho"]), 101)
        self.assertEqual(cur["rho"][0], 0.0)
        self.assertEqual(cur["rho"][-1], 2.0)
        pos, neg = cur["adv_pos"], cur["adv_neg"]
        self.assertAlmostEqual(pos["surrogate"][-1], 1.2)
        self.assertAlmostEqual(pos["surrogate_unclipped"][-1], 2.0)
        self.assertEqual(pos["grad_coeff"][-1], 0.0)
        self.assertEqual(pos["clipped"][-1], 1.0)
        self.assertAlmostEqual(neg["surrogate"][-1], -2.0)  # Â<0, ρ=2: unclipped가 더 작다
        self.assertAlmostEqual(neg["grad_coeff"][-1], 2.0)
        self.assertEqual(neg["clipped"][-1], 0.0)
        # ρ=0.5: Â=+1은 경계 안(0.5), Â=−1은 클립(−0.8)
        i = cur["rho"].index(0.5)
        self.assertAlmostEqual(pos["surrogate"][i], 0.5)
        self.assertAlmostEqual(neg["surrogate"][i], -0.8)
        self.assertEqual(neg["grad_coeff"][i], 0.0)
        self.assertAlmostEqual(pos["grad_coeff"][i], -0.5)
        # 내부 구간에서는 클립값 == unclipped값
        for name in ("adv_pos", "adv_neg"):
            for r, s_val, u_val in zip(cur["rho"], cur[name]["surrogate"], cur[name]["surrogate_unclipped"]):
                if 0.8 <= r <= 1.2:
                    self.assertAlmostEqual(s_val, u_val, places=12)


# ---------------------------------------------------------------------------
# 실험 2 도우미
# ---------------------------------------------------------------------------
class TestGAEExperimentHelpers(unittest.TestCase):
    def test_sample_mdp_trajectories_shapes_and_determinism(self):
        pi = [ppo.softmax(r) for r in TINY_PI_LOGITS]
        t1 = exp.sample_mdp_trajectories(pi, TINY_REWARDS, TINY_TRANS, 4, 50, [0.5, 0.5], seed=21)
        t2 = exp.sample_mdp_trajectories(pi, TINY_REWARDS, TINY_TRANS, 4, 50, [0.5, 0.5], seed=21)
        self.assertEqual(t1, t2)
        self.assertEqual(len(t1), 50)
        for states, actions, rews in t1:
            self.assertEqual(len(states), 5)
            self.assertEqual(len(actions), 4)
            self.assertEqual(len(rews), 4)
            self.assertTrue(all(s in (0, 1) for s in states))
            self.assertTrue(all(a in (0, 1) for a in actions))
            for s, a, r in zip(states, actions, rews):
                self.assertEqual(r, TINY_REWARDS[s][a])

    def test_critic_tables_properties(self):
        pi = [ppo.softmax(r) for r in TINY_PI_LOGITS]
        dp = ppo.finite_horizon_values(pi, TINY_REWARDS, TINY_TRANS, TINY_TERMINAL, 0.9, 4)
        v_true = dp["values"]
        critics = exp.critic_tables(v_true, 4, 0.4, 2028)
        self.assertEqual(set(critics.keys()), {"exact", "half", "zero", "noisy"})
        self.assertEqual(critics["exact"], v_true)
        for name in ("half", "zero", "noisy"):
            self.assertEqual(critics[name][4], TINY_TERMINAL)  # 종료 시점은 정확
            self.assertEqual(len(critics[name]), 5)
        for t in range(4):
            for s in range(2):
                self.assertAlmostEqual(critics["half"][t][s], 0.5 * v_true[t][s], places=12)
        self.assertTrue(all(v == 0.0 for row in critics["zero"][:4] for v in row))
        self.assertNotEqual(critics["noisy"][:4], v_true[:4])

    def test_value_mae(self):
        pi = [ppo.softmax(r) for r in TINY_PI_LOGITS]
        dp = ppo.finite_horizon_values(pi, TINY_REWARDS, TINY_TRANS, TINY_TERMINAL, 0.9, 4)
        v_true = dp["values"]
        critics = exp.critic_tables(v_true, 4, 0.4, 2028)
        self.assertEqual(exp.value_mae(v_true, v_true, 4), 0.0)
        self.assertAlmostEqual(exp.value_mae(critics["zero"], v_true, 4),
                               sum(v_true[t][s] for t in range(4) for s in range(2)) / 8, places=12)
        self.assertGreater(exp.value_mae(critics["half"], v_true, 4), 0.0)

    def test_evaluate_gae_critic_tiny(self):
        pi = [ppo.softmax(r) for r in TINY_PI_LOGITS]
        dp = ppo.finite_horizon_values(pi, TINY_REWARDS, TINY_TRANS, TINY_TERMINAL, 0.9, 4)
        v_true = dp["values"]
        critics = exp.critic_tables(v_true, 4, 0.4, 2028)
        trajs = exp.sample_mdp_trajectories(pi, TINY_REWARDS, TINY_TRANS, 4, 400, [0.5, 0.5], seed=22)
        rows = exp.evaluate_gae_critic(pi, TINY_REWARDS, TINY_TRANS, v_true, critics["half"], trajs,
                                       dp["advantages"], 0.9, (0.0, 1.0), 4)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertIn("analytic_bias", row)
            self.assertAlmostEqual(row["mse"], row["bias_sq"] + row["variance"], places=10)
            self.assertGreaterEqual(row["variance"], 0.0)
            self.assertAlmostEqual(row["bias"], row["analytic_bias"], delta=0.06)
            self.assertAlmostEqual(row["rmse"], math.sqrt(row["mse"]), places=12)
        # half critic: λ=1이 λ=0보다 편향이 크다
        self.assertGreater(rows[1]["bias"], rows[0]["bias"])
        rows_exact = exp.evaluate_gae_critic(pi, TINY_REWARDS, TINY_TRANS, v_true, v_true, trajs,
                                             dp["advantages"], 0.9, (1.0,), 4)
        self.assertLess(abs(rows_exact[0]["bias"]), 0.06)
        self.assertAlmostEqual(rows_exact[0]["analytic_bias"], 0.0, places=12)

    def test_bandit_reference_summary(self):
        ref_probs = [ppo.softmax(r) for r in exp.E3_REF_LOGITS]
        summary = exp.bandit_reference_summary(exp.E3_REWARDS, exp.E3_REF_LOGITS)
        self.assertEqual(summary["ref_kl"], 0.0)
        self.assertAlmostEqual(summary["ref_expected_reward"], ppo.bandit_expected_reward(ref_probs, exp.E3_REWARDS), places=12)
        self.assertAlmostEqual(summary["ref_expected_reward"], 0.37498929756718824, places=10)
        self.assertAlmostEqual(summary["max_expected_reward"], 1.2, places=12)
        self.assertAlmostEqual(summary["ref_entropy"], sum(ppo.entropy(r) for r in ref_probs) / 3, places=12)


# ---------------------------------------------------------------------------
# 저장된 결과 JSON
# ---------------------------------------------------------------------------
@unittest.skipUnless(os.path.exists(RESULT_PATH), "day20_results.json 없음 — experiment.py 먼저 실행")
class TestSavedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = exp.load_results(RESULT_PATH)

    # --- meta · 구조 ---
    def test_meta(self):
        meta = self.data["meta"]
        self.assertEqual(meta["day"], 20)
        self.assertEqual(meta["seed"], exp.SEED)
        self.assertTrue(meta["stdlib_only"])
        self.assertGreater(meta["elapsed_s"], 0.0)
        self.assertIn("PPO", meta["title"])
        self.assertIn("GAE", meta["title"])

    def test_top_level_sections(self):
        for key in ("meta", "ppo_clip_epochs", "gae_bias_variance", "ppo_kl_optimum"):
            self.assertIn(key, self.data)
        self.assertNotIn("numpy", json.dumps(self.data["meta"]).lower())

    # --- 실험 1 ---
    def test_e1_config_and_reward_scale(self):
        e1 = self.data["ppo_clip_epochs"]
        self.assertEqual(e1["config"]["prompts"], 4)
        self.assertEqual(e1["config"]["responses"], 5)
        self.assertEqual(e1["config"]["epochs"], exp.E1_EPOCHS)
        self.assertEqual(len(e1["rewards"]), 4)
        self.assertEqual(e1["optimal_actions"], [0, 1, 2, 3])
        self.assertAlmostEqual(e1["init_expected_reward"], 0.3425, places=6)
        self.assertAlmostEqual(e1["optimal_expected_reward"], 0.975, places=6)
        self.assertEqual(len(e1["batch"]["true_reward_values"]), len(exp.E1_SEEDS))
        self.assertLess(abs(e1["batch"]["true_reward_mean"] - e1["init_expected_reward"]), 0.05)

    def test_e1_variants_and_curves_shape(self):
        e1 = self.data["ppo_clip_epochs"]
        self.assertEqual(list(e1["variants"].keys()), [name for name, _ in exp.E1_VARIANTS])
        for name, eps in exp.E1_VARIANTS:
            v = e1["variants"][name]
            self.assertEqual(v["clip_eps"], eps)
            cur = v["curves"]
            self.assertEqual(cur["epochs"], [float(e) for e in range(exp.E1_EPOCHS + 1)])
            for key in exp.CURVE_KEYS:
                self.assertEqual(len(cur[key]["mean"]), exp.E1_EPOCHS + 1, key)
                self.assertEqual(len(cur[key]["std"]), exp.E1_EPOCHS + 1, key)
            for key in exp.FINAL_KEYS:
                self.assertIn(key, v["final"])
                self.assertEqual(len(v["final"][key]["values"]), len(exp.E1_SEEDS))
                self.assertAlmostEqual(v["final"][key]["mean"], exp.mean(v["final"][key]["values"]), places=4)

    def test_e1_initial_epoch_and_final_consistency(self):
        e1 = self.data["ppo_clip_epochs"]
        for name, _ in exp.E1_VARIANTS:
            cur = e1["variants"][name]["curves"]
            self.assertAlmostEqual(cur["expected_reward"]["mean"][0], e1["init_expected_reward"], places=6)
            self.assertAlmostEqual(cur["kl_to_old"]["mean"][0], 0.0, places=6)
            self.assertAlmostEqual(cur["clip_fraction"]["mean"][0], 0.0, places=6)
            self.assertAlmostEqual(cur["entropy"]["mean"][0], math.log(5), places=4)
            self.assertAlmostEqual(cur["prob_on_optimal"]["mean"][0], 0.2, places=6)
            final = e1["variants"][name]["final"]
            for key in ("expected_reward", "kl_to_old", "entropy", "clip_fraction", "overfit_gap"):
                self.assertAlmostEqual(cur[key]["mean"][-1], final[key]["mean"], places=5, msg=key)

    def test_e1_kl_entropy_and_ratio_ordering(self):
        v = self.data["ppo_clip_epochs"]["variants"]
        kls = [v["unclipped"]["final"]["kl_to_old"]["mean"], v["eps_0.5"]["final"]["kl_to_old"]["mean"],
               v["eps_0.2"]["final"]["kl_to_old"]["mean"], v["eps_0.1"]["final"]["kl_to_old"]["mean"]]
        self.assertTrue(all(a > b for a, b in zip(kls, kls[1:])), kls)
        self.assertGreater(v["unclipped"]["final"]["kl_to_old"]["mean"], 1.0)
        self.assertLess(v["eps_0.2"]["final"]["kl_to_old"]["mean"], 0.25)
        ents = [v["unclipped"]["final"]["entropy"]["mean"], v["eps_0.5"]["final"]["entropy"]["mean"],
                v["eps_0.2"]["final"]["entropy"]["mean"], v["eps_0.1"]["final"]["entropy"]["mean"]]
        self.assertTrue(all(a < b for a, b in zip(ents, ents[1:])), ents)
        self.assertLess(v["unclipped"]["final"]["entropy"]["mean"], 0.5)
        logs = [v["unclipped"]["final"]["max_abs_log_ratio"]["mean"], v["eps_0.5"]["final"]["max_abs_log_ratio"]["mean"],
                v["eps_0.2"]["final"]["max_abs_log_ratio"]["mean"], v["eps_0.1"]["final"]["max_abs_log_ratio"]["mean"]]
        self.assertTrue(all(a > b for a, b in zip(logs, logs[1:])), logs)
        self.assertGreater(v["unclipped"]["final"]["max_abs_log_ratio"]["mean"], 3.0)

    def test_e1_clip_fraction_and_gradient_off(self):
        v = self.data["ppo_clip_epochs"]["variants"]
        self.assertEqual(v["unclipped"]["final"]["clip_fraction"]["mean"], 0.0)
        self.assertEqual(v["unclipped"]["final"]["clipped_positive_fraction"]["mean"], 0.0)
        self.assertEqual(v["unclipped"]["final"]["clipped_negative_fraction"]["mean"], 0.0)
        for name in ("eps_0.1", "eps_0.2", "eps_0.5"):
            f = v[name]["final"]
            self.assertGreater(f["clip_fraction"]["mean"], 0.4)
            self.assertAlmostEqual(f["clip_fraction"]["mean"],
                                   f["clipped_positive_fraction"]["mean"] + f["clipped_negative_fraction"]["mean"], places=5)
            self.assertGreater(f["clipped_positive_fraction"]["mean"], 0.1)
            self.assertGreater(f["clipped_negative_fraction"]["mean"], 0.1)
        self.assertGreater(v["eps_0.2"]["final"]["mean_approx_kl"]["mean"], 0.05)

    def test_e1_overfit_gap_and_reward_ordering(self):
        v = self.data["ppo_clip_epochs"]["variants"]
        gaps = [v[n]["final"]["overfit_gap"]["mean"] for n in ("unclipped", "eps_0.5", "eps_0.2", "eps_0.1")]
        self.assertTrue(all(a > b for a, b in zip(gaps, gaps[1:])), gaps)
        self.assertGreater(gaps[0], 0.35)
        self.assertLess(gaps[-1], 0.25)
        rewards = [v[n]["final"]["expected_reward"]["mean"] for n in ("unclipped", "eps_0.5", "eps_0.2", "eps_0.1")]
        self.assertTrue(all(a > b for a, b in zip(rewards, rewards[1:])), rewards)
        for name, _ in exp.E1_VARIANTS:
            f = v[name]["final"]
            self.assertGreater(f["expected_reward"]["mean"], self.data["ppo_clip_epochs"]["init_expected_reward"])
            self.assertGreater(f["batch_is_estimate"]["mean"], f["expected_reward"]["mean"])
            self.assertLess(f["prob_on_optimal"]["mean"], 0.7)
            self.assertGreater(f["prob_on_optimal"]["mean"], 0.2)
        self.assertEqual(v["unclipped"]["seeds_below_initial"], 0)
        self.assertEqual(v["eps_0.2"]["seeds_below_initial"], 0)

    def test_e1_surrogate_curve_in_json(self):
        sc = self.data["ppo_clip_epochs"]["surrogate_curve"]
        self.assertEqual(sc["clip_eps"], 0.2)
        self.assertEqual(len(sc["rho"]), 101)
        self.assertAlmostEqual(sc["adv_pos"]["surrogate"][-1], 1.2, places=6)
        self.assertAlmostEqual(sc["adv_neg"]["surrogate"][-1], -2.0, places=6)
        self.assertEqual(sc["adv_pos"]["grad_coeff"][-1], 0.0)
        self.assertAlmostEqual(sc["adv_neg"]["grad_coeff"][-1], 2.0, places=6)
        self.assertEqual(sc["adv_pos"]["clipped"][-1], 1.0)

    # --- 실험 2 ---
    def test_e2_config(self):
        e2 = self.data["gae_bias_variance"]
        cfg = e2["config"]
        self.assertEqual(cfg["horizon"], 4)
        self.assertEqual(cfg["gamma"], 0.9)
        self.assertEqual(cfg["n_trajectories"], exp.E2_TRAJECTORIES)
        self.assertEqual(cfg["lambdas"], [float(l) for l in exp.E2_LAMBDAS])
        self.assertEqual(len(e2["true_values"]), 5)
        self.assertEqual(e2["true_values"][4], e2["terminal_values"])
        self.assertEqual(len(e2["true_advantages"]), 4)

    def test_e2_bellman_and_advantage_properties(self):
        e2 = self.data["gae_bias_variance"]
        pi = e2["policy_probs"]
        vals = e2["true_values"]
        q = e2["true_q"]
        adv = e2["true_advantages"]
        for t in range(4):
            for s in range(2):
                self.assertAlmostEqual(sum(pi[s][a] * q[t][s][a] for a in range(2)), vals[t][s], places=4)
                self.assertAlmostEqual(sum(pi[s][a] * adv[t][s][a] for a in range(2)), 0.0, places=4)
        self.assertAlmostEqual(vals[0][0], 0.937373, places=5)
        self.assertLess(vals[4][0], vals[4][1])

    def test_e2_critics_structure_and_mae_ordering(self):
        critics = self.data["gae_bias_variance"]["critics"]
        self.assertEqual(set(critics.keys()), {"exact", "half", "zero", "noisy"})
        self.assertEqual(critics["exact"]["value_mae"], 0.0)
        self.assertGreater(critics["half"]["value_mae"], critics["noisy"]["value_mae"])
        self.assertGreater(critics["zero"]["value_mae"], critics["half"]["value_mae"])
        for name, c in critics.items():
            self.assertEqual(len(c["rows"]), len(exp.E2_LAMBDAS), name)
            self.assertEqual(c["value_table"][4], [0.0, 1.5])

    def test_e2_rows_consistency(self):
        critics = self.data["gae_bias_variance"]["critics"]
        for name, c in critics.items():
            prev_abs = None
            for row in c["rows"]:
                self.assertAlmostEqual(row["mse"], row["bias_sq"] + row["variance"], places=4)
                self.assertAlmostEqual(row["bias_sq"], row["bias"] ** 2, places=4)
                self.assertGreaterEqual(row["variance"], 0.0)
                self.assertAlmostEqual(row["rmse"], math.sqrt(row["mse"]), places=4)
                self.assertLess(abs(row["bias"] - row["analytic_bias"]), 0.01, msg=f"{name} lam={row['lam']}")
                if name != "exact":
                    if prev_abs is not None:
                        self.assertGreater(abs(row["bias"]), prev_abs, msg=name)
                    prev_abs = abs(row["bias"])

    def test_e2_exact_critic_zero_bias_and_increasing_mse(self):
        rows = self.data["gae_bias_variance"]["critics"]["exact"]["rows"]
        for row in rows:
            self.assertAlmostEqual(row["bias"], 0.0, places=2)
            self.assertAlmostEqual(row["analytic_bias"], 0.0, places=5)
        mses = [r["mse"] for r in rows]
        self.assertTrue(all(a < b for a, b in zip(mses, mses[1:])), mses)
        self.assertAlmostEqual(mses[0], 0.0629, places=3)
        self.assertAlmostEqual(mses[-1], 0.2992, places=3)

    def test_e2_bias_grows_with_lambda_for_biased_critics(self):
        critics = self.data["gae_bias_variance"]["critics"]
        for name in ("half", "zero"):
            rows = critics[name]["rows"]
            self.assertAlmostEqual(rows[0]["analytic_bias"], critics[name]["rows"][0]["bias"], delta=0.01)
            self.assertGreater(rows[-1]["bias"], rows[0]["bias"] + 0.2)
        half = critics["half"]["rows"]
        self.assertAlmostEqual(half[0]["bias"], 0.1605, places=2)
        self.assertAlmostEqual(half[-1]["bias"], 0.4309, places=2)

    def test_e2_noisy_critic_u_shape(self):
        rows = self.data["gae_bias_variance"]["critics"]["noisy"]["rows"]
        mses = [r["mse"] for r in rows]
        best_idx = min(range(len(mses)), key=lambda i: mses[i])
        self.assertEqual(rows[best_idx]["lam"], 0.25)
        self.assertEqual(best_idx, 1)
        self.assertLess(mses[best_idx], mses[0])
        self.assertLess(mses[best_idx], mses[-1])
        # λ가 커지면 편향²과 분산이 모두 커진다
        self.assertGreater(rows[-1]["bias_sq"], rows[0]["bias_sq"])
        self.assertGreater(rows[-1]["variance"], rows[0]["variance"])

    # --- 실험 3 ---
    def test_e3_config_and_bandit(self):
        e3 = self.data["ppo_kl_optimum"]
        self.assertEqual(e3["config"]["betas"], [float(b) for b in exp.E3_BETAS])
        self.assertEqual(e3["config"]["kl_mode_primary"], "reward")
        b = e3["bandit"]
        self.assertEqual(b["rewards"], exp.E3_REWARDS)
        self.assertEqual(b["ref_logits"], exp.E3_REF_LOGITS)
        self.assertAlmostEqual(b["ref_kl"], 0.0)
        self.assertAlmostEqual(b["ref_expected_reward"], 0.374989, places=6)
        self.assertAlmostEqual(b["max_expected_reward"], 1.2, places=6)

    def test_e3_beta_results_structure(self):
        e3 = self.data["ppo_kl_optimum"]
        results = e3["beta_results"]
        self.assertEqual([r["beta"] for r in results], [float(b) for b in exp.E3_BETAS])
        for r in results:
            for key in ("expected_reward", "kl_ref", "objective", "objective_gap", "tv_to_optimal"):
                self.assertEqual(len(r[key]["values"]), len(exp.E3_SEEDS), msg=f"{r['beta']} {key}")
            self.assertEqual(len(r["per_seed"]), len(exp.E3_SEEDS))

    def test_e3_objective_consistency_and_gap(self):
        for r in self.data["ppo_kl_optimum"]["beta_results"]:
            beta = r["beta"]
            self.assertAlmostEqual(r["objective"]["mean"],
                                   r["expected_reward"]["mean"] - beta * r["kl_ref"]["mean"], places=4)
            self.assertAlmostEqual(r["objective_gap"]["mean"],
                                   r["optimal_objective"] - r["objective"]["mean"], places=4)
            self.assertAlmostEqual(r["optimal_objective"],
                                   r["optimal_expected_reward"] - beta * r["optimal_kl"], places=4)
            self.assertGreater(r["objective_gap"]["mean"], 0.0)
            self.assertLess(r["objective_gap"]["mean"], 0.01, msg=str(beta))
            self.assertLess(r["tv_to_optimal"]["mean"], 0.05)
            self.assertGreater(r["entropy"]["mean"], 0.0)

    def test_e3_monotonicity_along_beta(self):
        results = self.data["ppo_kl_optimum"]["beta_results"]
        for key in ("kl_ref", "expected_reward", "optimal_kl", "optimal_expected_reward",
                    "optimal_objective", "objective", "objective_gap"):
            vals = [r[key]["mean"] if isinstance(r[key], dict) else r[key] for r in results]
            if key == "objective_gap":
                continue  # 작은 β에서 조금 더 작은 경향이지만 단조는 아니다(수치 잡음)
            self.assertTrue(all(a > b for a, b in zip(vals, vals[1:])), key)
        entries = [r["entropy"]["mean"] for r in results]
        self.assertTrue(all(a < b for a, b in zip(entries, entries[1:])), entries)

    def test_e3_controls(self):
        e3 = self.data["ppo_kl_optimum"]
        controls = {c["name"]: c for c in e3["controls"]}
        self.assertEqual(set(controls.keys()), {"no_kl", "kl_in_loss"})
        no_kl = controls["no_kl"]
        self.assertGreater(no_kl["objective_gap"]["mean"], 0.1)
        self.assertGreater(no_kl["kl_ref"]["mean"], 1.0)
        self.assertGreater(no_kl["expected_reward"]["mean"], 1.15)
        self.assertGreater(no_kl["tv_to_optimal"]["mean"], 0.2)
        self.assertLess(no_kl["entropy"]["mean"], 0.1)
        kl_loss = controls["kl_in_loss"]
        self.assertLess(kl_loss["objective_gap"]["mean"], 0.01)
        self.assertLess(kl_loss["tv_to_optimal"]["mean"], 0.06)
        self.assertLess(abs(kl_loss["kl_ref"]["mean"] - e3["curves"]["optimal"]["kl"]), 0.06)
        for c in (no_kl, kl_loss):
            self.assertEqual(c["beta_eval"], exp.E3_CONTROL_BETA)
            self.assertAlmostEqual(c["objective"]["mean"],
                                   c["expected_reward"]["mean"] - exp.E3_CONTROL_BETA * c["kl_ref"]["mean"], places=4)

    def test_e3_curves(self):
        e3 = self.data["ppo_kl_optimum"]
        cur = e3["curves"]
        steps = cur["kl_reward"]["iterations"]
        self.assertEqual(len(steps), exp.E3_ITERATIONS // exp.E3_RECORD_EVERY + 1)
        self.assertEqual(steps[0], 0.0)
        self.assertEqual(steps[-1], float(exp.E3_ITERATIONS))
        for name in ("kl_reward", "no_kl"):
            for key in ("expected_reward", "kl_ref", "objective", "objective_gap", "tv_to_optimal", "entropy"):
                self.assertEqual(len(cur[name][key]["mean"]), len(steps), msg=f"{name} {key}")
            self.assertAlmostEqual(cur[name]["expected_reward"]["mean"][0], 0.374989, places=5)
            self.assertAlmostEqual(cur[name]["kl_ref"]["mean"][0], 0.0, places=6)
        # KL 페널티: 시작 갭 = J* − J(π_ref)
        self.assertAlmostEqual(cur["kl_reward"]["objective_gap"]["mean"][0], 0.38333, places=3)
        self.assertAlmostEqual(cur["kl_reward"]["objective_gap"]["mean"][0],
                               e3["curves"]["optimal"]["objective"] - 0.374989, places=4)
        # 곡선 끝 = β=0.5 최종 결과
        final = next(r for r in e3["beta_results"] if abs(r["beta"] - e3["config"]["curve_beta"]) < 1e-12)
        self.assertAlmostEqual(cur["kl_reward"]["objective_gap"]["mean"][-1], final["objective_gap"]["mean"], places=5)
        self.assertAlmostEqual(cur["kl_reward"]["kl_ref"]["mean"][-1], final["kl_ref"]["mean"], places=5)
        self.assertLess(cur["kl_reward"]["objective_gap"]["mean"][-1], 0.001)
        self.assertGreater(cur["no_kl"]["objective_gap"]["mean"][-1], 0.1)
        self.assertGreater(cur["no_kl"]["kl_ref"]["mean"][-1], 1.0)
        self.assertAlmostEqual(cur["kl_reward"]["objective_gap"]["mean"][-1], e3["curves"]["optimal"]["objective"] - final["objective"]["mean"], places=4)

    def test_e3_frontier(self):
        e3 = self.data["ppo_kl_optimum"]
        fr = e3["frontier"]
        self.assertEqual(len(fr), len(exp.E3_FRONTIER_BETAS))
        self.assertAlmostEqual(fr[0]["beta"], 0.05, places=6)
        self.assertAlmostEqual(fr[-1]["beta"], 5.0, places=6)
        kls = [p["kl"] for p in fr]
        rewards = [p["expected_reward"] for p in fr]
        # β가 커지면 KL과 기대 보상이 함께 줄어든다
        self.assertTrue(all(a > b for a, b in zip(kls, kls[1:])))
        self.assertTrue(all(a > b for a, b in zip(rewards, rewards[1:])))
        self.assertAlmostEqual(fr[0]["kl"], 1.21048, places=3)
        self.assertAlmostEqual(fr[-1]["kl"], 0.0104243, places=5)
        for p in fr:
            self.assertAlmostEqual(p["objective"], p["expected_reward"] - p["beta"] * p["kl"], places=4)
        # PPO β 포인트가 프론티어 근처에 있다
        for r in e3["beta_results"]:
            idx = min(range(len(fr)), key=lambda i: abs(fr[i]["beta"] - r["beta"]))
            self.assertAlmostEqual(r["kl_ref"]["mean"], fr[idx]["kl"], delta=0.05)
            self.assertAlmostEqual(r["expected_reward"]["mean"], fr[idx]["expected_reward"], delta=0.05)

    def test_e3_optimal_reference(self):
        opt = self.data["ppo_kl_optimum"]["curves"]["optimal"]
        self.assertAlmostEqual(opt["objective"], 0.758323, places=5)
        self.assertAlmostEqual(opt["kl"], 0.475684, places=5)
        self.assertAlmostEqual(opt["expected_reward"], 0.996165, places=5)


# ---------------------------------------------------------------------------
# 그림 파일
# ---------------------------------------------------------------------------
@unittest.skipUnless(os.path.exists(RESULT_PATH), "day20_results.json 없음 — experiment.py 먼저 실행")
class TestFigures(unittest.TestCase):
    def test_figure_files_exist(self):
        for name in ("day20_ppo_clip_trust_region.png", "day20_gae_kl_optimum.png"):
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
            p1 = plot.plot_clip_trust_region(data, os.path.join(tmp, "a.png"))
            p2 = plot.plot_gae_and_kl(data, os.path.join(tmp, "b.png"))
            for p in (p1, p2):
                self.assertTrue(os.path.exists(p))
                self.assertGreater(os.path.getsize(p), 50_000)


if __name__ == "__main__":
    unittest.main()
