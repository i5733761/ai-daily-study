"""Day 17 - 실험 도우미 · 축소 실험 함수 · 저장 JSON/그림 검증 테스트.

    python3 -m pytest day17 -q
    python3 -m unittest discover -s day17 -t . -v
"""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import unittest

try:  # 패키지로 import 될 때
    from . import experiment as exp
    from . import treespec as ts
except ImportError:  # 폴더 안에서 단독 실행될 때
    import experiment as exp  # type: ignore[no-redef]
    import treespec as ts  # type: ignore[no-redef]


class TestHelpers(unittest.TestCase):
    def test_mean_and_std(self):
        self.assertEqual(exp.mean([2.0, 4.0]), 3.0)
        self.assertEqual(exp.std([2.0, 2.0]), 0.0)
        self.assertEqual(exp.std([5.0]), 0.0)
        self.assertAlmostEqual(exp.std([1.0, 3.0]), 1.0, places=12)
        with self.assertRaises(ValueError):
            exp.mean([])
        with self.assertRaises(ValueError):
            exp.std([])

    def test_round_and_clean(self):
        self.assertEqual(exp._round(0.0), 0.0)
        self.assertEqual(exp._round(3), 3)
        self.assertAlmostEqual(exp._round(3.743214e-5), 3.74321e-5, places=12)
        cleaned = exp._clean(
            {
                "a": 1.23456789,
                "b": [0.000123456789, 2],
                "c": (1.0, 0.0),
                "d": float("nan"),
                "e": float("inf"),
                "f": True,
                "g": None,
                "h": "text",
            }
        )
        self.assertEqual(cleaned["a"], 1.23457)  # type: ignore[index]
        self.assertEqual(cleaned["b"], [0.000123457, 2])  # type: ignore[index]
        self.assertEqual(cleaned["c"], [1.0, 0.0])  # type: ignore[index]
        self.assertIsNone(cleaned["d"])  # type: ignore[index]
        self.assertIsNone(cleaned["e"])  # type: ignore[index]
        self.assertIs(cleaned["f"], True)  # type: ignore[index]
        self.assertIsNone(cleaned["g"])  # type: ignore[index]
        self.assertEqual(cleaned["h"], "text")  # type: ignore[index]

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "res.json")
            payload = {"x": 0.123456789, "nested": {"y": [1, 2.5]}}
            saved = exp.save_results(payload, path)
            self.assertEqual(saved, path)
            loaded = exp.load_results(path)
            self.assertEqual(loaded["x"], 0.123457)
            self.assertEqual(loaded["nested"]["y"], [1, 2.5])

    def test_randn_determinism(self):
        a = exp.randn_list(4, random.Random(1))
        b = exp.randn_list(4, random.Random(1))
        self.assertEqual(a, b)
        self.assertNotEqual(a, exp.randn_list(4, random.Random(2)))

    def test_make_pair_valid_distributions(self):
        p, q = exp.make_pair(12, 1.0, random.Random(3))
        self.assertEqual(len(p), 12)
        self.assertAlmostEqual(sum(p), 1.0, places=12)
        self.assertAlmostEqual(sum(q), 1.0, places=12)
        self.assertTrue(all(v > 0.0 for v in p))


class TestTreeVerificationExperiment(unittest.TestCase):
    def setUp(self):
        self.res = exp.tree_verification_experiment(
            cases=3, vocab=6, depth=2, seed=11, mc_draws=3000, mc_seed=3
        )

    def test_exactness_within_machine_precision(self):
        ex = self.res["exactness"]
        self.assertLess(ex["max_dist_error"], 1e-12)
        self.assertLess(ex["max_acceptance_identity_error"], 1e-12)
        self.assertGreater(ex["nodes_checked"], 0)
        self.assertGreater(ex["mean_accepted_only_tvd"], 0.0)

    def test_monte_carlo(self):
        mc = self.res["monte_carlo"]
        self.assertAlmostEqual(mc["accept_prob_theory"], mc["empirical_accept_rate"], delta=0.05)
        self.assertLess(mc["tvd_output_vs_p"], 0.08)
        self.assertGreater(mc["tvd_accepted_only_vs_p"], mc["tvd_output_vs_p"] + 0.05)
        self.assertAlmostEqual(sum(mc["empirical_output"]), 1.0, places=9)

    def test_tree_structures(self):
        st = self.res["tree_structure"]
        self.assertEqual(st["full_b2_d3"]["num_nodes"], 14)
        self.assertEqual(st["full_b2_d3"]["nodes_per_level"], [2, 4, 8])
        self.assertEqual(st["full_b2_d3"]["non_ancestor_visible"], 0)
        self.assertEqual(st["full_b4_d2"]["num_nodes"], 20)
        self.assertEqual(st["linear_g4"]["num_nodes"], 4)
        self.assertEqual(st["linear_g4"]["distinct_positions"], 4)
        self.assertEqual(st["linear_g4"]["positions"], [3, 4, 5, 6])

    def test_mask_row_ones_match_depth(self):
        for name, info in self.res["tree_structure"].items():
            self.assertEqual(info["mask_row_ones"], info["mask_expected_row_ones"], name)

    def test_attention_isolation(self):
        iso = self.res["attention_isolation"]
        self.assertEqual(iso["sibling_perturb_diff"], 0.0)
        self.assertGreater(iso["self_perturb_diff"], 0.0)


class TestTreeVsLinearExperiment(unittest.TestCase):
    def setUp(self):
        self.res = exp.tree_vs_linear_experiment(
            vocab=8, pairs=4, sigmas=(0.5, 1.0), branches=(1, 2, 4, 8), depths=(1, 2, 3), seed=7
        )

    def test_full_vocab_matches_full_q(self):
        self.assertLess(self.res["max_full_vocab_identity_error"], 1e-12)

    def test_acceptance_increases_with_branching(self):
        for sigma, rows in self.res["acceptance_by_branching"].items():
            alphas = [r["alpha_mean"] for r in rows]
            self.assertEqual(alphas, sorted(alphas), sigma)
            self.assertGreater(alphas[-1], alphas[0])

    def test_depth_curve_keys_and_consistency(self):
        curve = self.res["depth_curve_sigma1"]
        for key in ("linear", "tree_b2", "tree_b4", "tree_b8"):
            self.assertIn(key, curve)
            self.assertEqual(len(curve[key]), 3)
            for row in curve[key]:
                self.assertAlmostEqual(row["tokens_per_node"], row["expected_tokens"] / row["nodes"], places=12)
                self.assertGreaterEqual(row["expected_tokens"], 1.0)
        # b=2 d=3 → 노드 2+4+8 = 14
        self.assertEqual(curve["tree_b2"][-1]["nodes"], 14)

    def test_linear_beats_tree_per_node(self):
        curve = self.res["depth_curve_sigma1"]
        lin_d2 = next(r for r in curve["linear"] if r["depth"] == 2)
        tree_d2 = next(r for r in curve["tree_b2"] if r["depth"] == 2)
        self.assertGreater(lin_d2["tokens_per_node"], tree_d2["tokens_per_node"])
        self.assertGreater(lin_d2["expected_tokens"], tree_d2["expected_tokens"])

    def test_equal_budget_and_best(self):
        for row in self.res["equal_budget"]:
            self.assertIn("linear", row)
            self.assertIn("greedy_chain_b1", row)
            self.assertIn("best_tree", row)
        best = self.res["best"]
        self.assertIn("memory_bound_linear", best)
        self.assertIn("compute_bound_tree", best)
        self.assertLessEqual(best["memory_bound_tree"]["nodes"], best["max_tree_nodes"])
        self.assertGreater(best["compute_bound_linear"]["tokens_per_node"], best["compute_bound_tree"]["tokens_per_node"])


class TestTypicalAndEntropyExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = exp.typical_and_entropy_experiment(seed=999, mc_seed=5)

    def test_entropy_sweep_monotone(self):
        sweep = self.res["entropy_sweep"]
        self.assertEqual(len(sweep), len(exp.ENTROPY_TEMPS))
        hs = [r["entropy"] for r in sweep]
        self.assertEqual(hs, sorted(hs))
        self.assertLess(hs[-1], math.log(32) + 1e-9)
        self.assertEqual([r["alpha_full"] for r in sweep], sorted(r["alpha_full"] for r in sweep))
        self.assertEqual([r["alpha_top1"] for r in sweep], sorted((r["alpha_top1"] for r in sweep), reverse=True))
        for r in sweep:
            self.assertGreater(r["typical_tvd"], 0.0)
            self.assertLessEqual(r["typical_accept"], 1.0)

    def test_draft_temperature_mismatch(self):
        rows = self.res["draft_temperature_mismatch"]
        self.assertEqual(len(rows), len(exp.DRAFT_TEMPS))
        for r in rows:
            self.assertAlmostEqual(r["alpha_top32"], r["alpha_full"], places=12)
            self.assertGreaterEqual(r["kl_pq"], 0.0)
        row_1 = next(r for r in rows if abs(r["draft_temperature"] - 1.0) < 1e-12)
        self.assertAlmostEqual(row_1["alpha_full"], 1.0, places=12)

    def test_typical_grid(self):
        grid = self.res["typical_grid"]
        self.assertEqual(len(grid), len(exp.TYPICAL_EPS) * len(exp.TYPICAL_DELTA))
        for r in grid:
            self.assertGreater(r["tvd_mean"], 0.0)
            self.assertGreaterEqual(r["tvd_max"], r["tvd_mean"] - 1e-9)
            self.assertGreater(r["expected_tokens_gamma4"], 1.0)
        self.assertEqual(self.res["lossless_reference"]["tvd"], 0.0)
        self.assertGreater(self.res["typical_argmax_fallback"]["tvd_mean"], 0.0)

    def test_draft_quality_and_mc(self):
        rows = self.res["by_draft_quality"]
        self.assertEqual(len(rows), 4)
        self.assertEqual([r["sigma"] for r in rows], sorted(r["sigma"] for r in rows))
        mc = self.res["typical_monte_carlo"]
        self.assertAlmostEqual(mc["accept_theory"], mc["accept_empirical"], delta=0.05)
        self.assertLess(mc["tvd_empirical_vs_exact"], 0.06)
        self.assertLess(mc["tvd_exact_vs_p"], 1.0)
        self.assertAlmostEqual(sum(mc["exact_dist"]), 1.0, places=9)


class TestBandwidthArithmeticExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = exp.bandwidth_arithmetic_experiment()

    def test_model_sizes(self):
        rows = {r["name"]: r for r in self.res["models"]}
        self.assertEqual(rows["llama_7b"]["params"], 6_738_681_856)
        self.assertEqual(rows["llama_70b"]["params"], 68_977_967_104)
        self.assertEqual(rows["llama_1b"]["params"], 1_235_881_984)
        self.assertAlmostEqual(rows["llama_7b"]["kv_kib_per_token"], 512.0, places=9)
        self.assertAlmostEqual(rows["llama_70b"]["kv_kib_per_token"], 320.0, places=9)
        self.assertAlmostEqual(rows["llama_7b"]["baseline_ms_per_token"], 13.477e9 / 3.35e12 * 1000.0, places=1)
        self.assertAlmostEqual(rows["llama_70b"]["baseline_tokens_per_s"], 48.566, delta=0.2)

    def test_int4_and_hardware(self):
        self.assertAlmostEqual(self.res["int4_70b"]["weight_gb"], 34.489, delta=0.01)
        hws = {r["key"]: r for r in self.res["hardware"]}
        self.assertAlmostEqual(hws["h100"]["ridge_point_positions"], 295.343, places=2)
        self.assertAlmostEqual(hws["a100x2"]["ridge_point_positions"], 153.016, places=2)
        self.assertAlmostEqual(hws["rtx4090"]["ridge_point_positions"], 163.889, places=2)

    def test_roofline_curves(self):
        curves = self.res["roofline_curves"]
        for key in ("7b_h100_b1", "7b_h100_b64", "70b_h100x2_b1", "70b_h100x2_b64"):
            rows = curves[key]
            self.assertEqual(rows[0]["positions"], 1)
            self.assertFalse(rows[0]["compute_bound"])
            self.assertTrue(rows[-1]["compute_bound"])
            lat = [r["latency_ms"] for r in rows]
            self.assertEqual(lat, sorted(lat))
        # 배치 1은 위치 256까지 메모리 바운드(ridge 295), 배치 64는 더 일찍 연산 바운드
        b1 = curves["7b_h100_b1"]
        b64 = curves["7b_h100_b64"]
        self.assertFalse(next(r for r in b1 if r["positions"] == 256)["compute_bound"])
        self.assertTrue(next(r for r in b64 if r["positions"] == 8)["compute_bound"])

    def test_speedup_pairs(self):
        pairs = {p["pair"]: p for p in self.res["speedup_pairs"]}
        self.assertEqual(set(pairs), {"7b+1b", "70b+7b", "70b+1b"})
        self.assertAlmostEqual(pairs["7b+1b"]["r_params"], 1_235_881_984 / 6_738_681_856, places=12)
        self.assertAlmostEqual(pairs["70b+7b"]["r_params"], 6_738_681_856 / 68_977_967_104, places=12)
        self.assertAlmostEqual(pairs["70b+1b"]["r_params"], 1_235_881_984 / 68_977_967_104, places=12)
        p7 = pairs["7b+1b"]["by_alpha"]
        self.assertGreater(p7["0.7"]["best_speedup"], 1.3)
        self.assertLess(p7["0.7"]["best_speedup"], 2.0)
        self.assertGreater(p7["0.9"]["best_speedup"], p7["0.7"]["best_speedup"])
        self.assertGreater(pairs["70b+1b"]["by_alpha"]["0.7"]["best_speedup"], pairs["70b+7b"]["by_alpha"]["0.7"]["best_speedup"])

    def test_speedup_curve_alpha07(self):
        curves = self.res["speedup_curve_alpha07"]
        self.assertEqual(set(curves), {"7b+1b", "70b+7b", "70b+1b"})
        for pair, rows in curves.items():
            self.assertEqual(len(rows), 16)
            self.assertEqual([r["gamma"] for r in rows], list(range(1, 17)))
        # 70b+1b 곡선에 최적점(별)이 존재
        pairs = {p["pair"]: p for p in self.res["speedup_pairs"]}
        peak = max(curves["70b+1b"], key=lambda r: r["speedup"])
        self.assertEqual(peak["gamma"], pairs["70b+1b"]["by_alpha"]["0.7"]["best_gamma"])

    def test_batch_effect(self):
        effects = {(e["pair"], e["gamma"]): e for e in self.res["batch_effect"]}
        self.assertIn(("70b+1b", 8), effects)
        e = effects[("70b+1b", 8)]
        self.assertEqual(e["positions_per_sequence"], 9)
        self.assertGreaterEqual(e["memory_bound_batch_limit"], 28)
        self.assertLessEqual(e["memory_bound_batch_limit"], 36)
        by_batch = {r["batch"]: r for r in e["rows"]}
        self.assertFalse(by_batch[1]["target_compute_bound"])
        self.assertTrue(by_batch[128]["target_compute_bound"])
        self.assertGreater(by_batch[1]["speedup"], by_batch[128]["speedup"])
        self.assertLess(by_batch[128]["speedup"], 1.0)

    def test_kv_cache(self):
        kv = {r["name"]: r for r in self.res["kv_cache"]}
        self.assertEqual(kv["llama_7b"]["kv_bytes_per_token"], 524_288.0)
        self.assertEqual(kv["llama_70b"]["kv_bytes_per_token"], 327_680.0)
        self.assertAlmostEqual(kv["llama_7b"]["kv_memory_ctx2048_batch32_gib"], 32.0, places=9)
        self.assertAlmostEqual(kv["llama_70b"]["kv_memory_ctx2048_batch32_gib"], 20.0, places=9)
        self.assertGreater(kv["llama_7b"]["kv_read_ratio_ctx2048_batch1"], kv["llama_70b"]["kv_read_ratio_ctx2048_batch1"])


class TestSavedArtifacts(unittest.TestCase):
    def test_result_json_and_keys(self):
        if not os.path.exists(exp.RESULT_PATH):
            self.skipTest("results JSON 없음")
        data = exp.load_results()
        self.assertEqual(data["meta"]["day"], 17)
        for key in ("tree_verification", "tree_vs_linear", "typical_and_entropy", "bandwidth_arithmetic"):
            self.assertIn(key, data)
        self.assertLess(data["tree_verification"]["exactness"]["max_dist_error"], 1e-12)

    def test_figures_exist(self):
        fig_dir = os.path.join(os.path.dirname(exp.RESULT_PATH), "..", "figures")
        for name in ("day17_tree_verification.png", "day17_typical_bandwidth.png"):
            path = os.path.join(fig_dir, name)
            if not os.path.exists(path):
                self.skipTest(f"그림 없음: {name}")
            with open(path, "rb") as fh:
                self.assertEqual(fh.read(8)[:4], b"\x89PNG")
            self.assertGreater(os.path.getsize(path), 100_000)


if __name__ == "__main__":
    unittest.main()
