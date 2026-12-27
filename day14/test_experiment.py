"""Day 14 - 실험 도우미 · 여섯 실험 함수(축소 설정) · 저장 JSON/그림 검증 테스트.

    python3 -m pytest day14 -q
    python3 -m unittest discover -s day14 -t . -v
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

try:  # 패키지로 import 될 때
    from . import experiment as exp
    from . import io_model as io
except ImportError:  # 폴더 안에서 단독 실행될 때
    import experiment as exp  # type: ignore[no-redef]
    import io_model as io  # type: ignore[no-redef]


class TestHelpers(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(exp.mean([2.0, 4.0]), 3.0)
        self.assertEqual(exp.mean([1.0]), 1.0)
        with self.assertRaises(ValueError):
            exp.mean([])

    def test_randn_matrix_shape_and_determinism(self):
        a = exp.randn_matrix(3, 4, exp.random.Random(1))
        b = exp.randn_matrix(3, 4, exp.random.Random(1))
        self.assertEqual(a, b)
        self.assertEqual(len(a), 3)
        self.assertEqual(len(a[0]), 4)
        c = exp.randn_matrix(2, 2, exp.random.Random(1), scale=5.0)
        self.assertEqual(len(c), 2)
        Q, K, V = exp.make_inputs(3, 4, seed=9)
        Q2, K2, V2 = exp.make_inputs(3, 4, seed=9)
        self.assertEqual(Q, Q2)
        self.assertEqual(K, K2)
        self.assertEqual(V, V2)
        self.assertNotEqual(Q, K)

    def test_round_and_clean(self):
        self.assertEqual(exp._round(0.0), 0.0)
        self.assertEqual(exp._round(3), 3)
        self.assertAlmostEqual(exp._round(3.743214e-5), 3.74321e-5, places=12)
        cleaned = exp._clean({
            "a": 1.23456789,
            "b": [0.000123456789, 2],
            "c": (1.0, 0.0),
            "d": float("nan"),
            "e": float("inf"),
            "f": True,
            "g": None,
            "h": "text",
        })
        self.assertEqual(cleaned["a"], 1.23457)
        self.assertEqual(cleaned["b"], [0.000123457, 2])
        self.assertEqual(cleaned["c"], [1.0, 0.0])
        self.assertIsNone(cleaned["d"])
        self.assertIsNone(cleaned["e"])
        self.assertIs(cleaned["f"], True)
        self.assertIsNone(cleaned["g"])

    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "day14_test.json")
            payload = {"meta": {"day": 14}, "values": [1.5, 0.0, float("nan")]}
            saved = exp.save_results(payload, path)
            self.assertEqual(saved, path)
            self.assertTrue(os.path.exists(path))
            with open(path, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            self.assertEqual(loaded["meta"]["day"], 14)
            self.assertEqual(loaded["values"], [1.5, 0.0, None])
            self.assertEqual(exp.load_results(path), loaded)


class TestExactnessExperiment(unittest.TestCase):
    def _run(self):
        return exp.exactness_experiment(n_list=(8,), d=4, blocks=(2, 4, 8), seed=5)

    def test_structure_and_errors(self):
        result = self._run()
        self.assertEqual(result["cases"], 6)  # 1 N × 2 causal × 3 block
        self.assertEqual(len(result["rows"]), 6)
        self.assertLess(result["overall_max_abs_error"], 1e-12)
        self.assertLess(result["overall_max_relative_l2_error"], 1e-12)
        for row in result["rows"]:
            self.assertEqual(row["n"], 8)
            self.assertEqual(row["nan_count"], 0)
            self.assertLess(row["max_abs_error"], 1e-12)
            self.assertEqual(row["tiles_computed"] + row["tiles_skipped"], math.ceil(8 / row["block"]) ** 2)
        self.assertEqual(result["config"]["blocks"], [2, 4, 8])

    def test_softmax_stats_check(self):
        result = self._run()
        self.assertEqual(len(result["softmax_stats_check"]), 3)
        for row in result["softmax_stats_check"]:
            self.assertLess(row["l_rel_error"], 1e-12)
            self.assertLess(row["m_abs_error"], 1e-12)
        by_block = {row["block"]: row for row in result["softmax_stats_check"]}
        self.assertEqual(by_block[8]["rescale_events"], 0)  # 한 타일 → 재척도 없음
        self.assertGreaterEqual(by_block[2]["rescale_events"], 0)

    def test_deterministic(self):
        self.assertEqual(self._run(), self._run())


class TestRescalingExperiment(unittest.TestCase):
    def _run(self):
        return exp.rescaling_experiment(
            n=24, d=4, blocks=(1, 4, 8, 24), order_block=8, ablation_blocks=(4, 24), seed=7
        )

    def test_rows_and_harmonic_prediction(self):
        result = self._run()
        self.assertEqual(len(result["rows"]), 4)
        for row in result["rows"]:
            self.assertEqual(row["key_blocks"], io.ceil_div(24, row["block_k"]))
            self.assertAlmostEqual(row["harmonic_prediction"], io.harmonic(row["key_blocks"]) - 1.0, places=12)
            self.assertLess(row["max_abs_error"], 1e-12)
            self.assertLessEqual(row["mean_rescale_events"], row["key_blocks"] - 1)
            self.assertGreaterEqual(row["mean_rescale_events"], 0.0)
        single = next(r for r in result["rows"] if r["block_k"] == 24)
        self.assertEqual(single["mean_rescale_events"], 0.0)
        self.assertEqual(single["harmonic_prediction"], 0.0)
        for row in result["rows"]:
            if row["key_blocks"] > 1:
                self.assertGreater(row["rescale_delta_max"], 0.0)

    def test_order_scenarios(self):
        result = self._run()
        names = [row["order"] for row in result["order_scenarios"]]
        self.assertEqual(names, ["random", "norm_ascending", "norm_descending", "aligned_ascending"])
        for row in result["order_scenarios"]:
            self.assertEqual(row["block_k"], 8)
            self.assertEqual(row["key_blocks"], 3)
            self.assertEqual(row["max_possible"], 2)
            self.assertLess(row["max_abs_error"], 1e-12)
            self.assertGreaterEqual(row["mean_rescale_events"], 0.0)
        worst = next(r for r in result["order_scenarios"] if r["order"] == "aligned_ascending")
        self.assertAlmostEqual(worst["mean_rescale_events"], worst["max_possible"], places=9)

    def test_no_rescale_ablation(self):
        result = self._run()
        self.assertEqual(len(result["ablation_no_rescale"]), 2)
        buggy, single = result["ablation_no_rescale"]
        self.assertEqual(buggy["block_k"], 4)
        self.assertGreater(buggy["rescale_events_mean"], 0.0)
        self.assertGreater(buggy["relative_l2_error"], 1e-3)
        self.assertEqual(single["block_k"], 24)
        self.assertEqual(single["rescale_events_mean"], 0.0)
        self.assertLess(single["relative_l2_error"], 1e-12)


class TestStabilityExperiment(unittest.TestCase):
    def _run(self):
        return exp.stability_experiment(n=8, d=4, q_scales=(1.0, 1000.0), block=4, seed=11)

    def test_overflow_transition(self):
        result = self._run()
        self.assertEqual(len(result["rows"]), 2)
        small, huge = result["rows"]
        self.assertEqual(small["unstable_failed_rows"], 0)
        self.assertEqual(small["unstable_nan_count"], 0)
        self.assertGreater(huge["unstable_failed_rows"], 0)
        self.assertGreater(huge["max_logit"], result["config"]["overflow_threshold"])
        self.assertLess(small["max_logit"], result["config"]["overflow_threshold"])
        for row in result["rows"]:
            self.assertLess(row["tiled_max_abs_error"], 1e-12)
            self.assertLess(row["tiled_relative_l2_error"], 1e-12)
            self.assertEqual(row["tiled_nan_count"], 0)
            self.assertEqual(row["rescale_events_mean"], row["rescale_events_mean"])
        self.assertEqual(result["config"]["seed"], 11)

    def test_failed_fraction_matches(self):
        result = self._run()
        for row in result["rows"]:
            self.assertAlmostEqual(row["unstable_failed_fraction"], row["unstable_failed_rows"] / 8.0, places=12)


class TestCausalExperiment(unittest.TestCase):
    def _run(self):
        return exp.causal_experiment(
            n_list=(16, 32), blocks=(4, 8), verify_n=8, verify_d=2, verify_blocks=(2, 4), seed=3
        )

    def test_sweep_arithmetic(self):
        result = self._run()
        self.assertEqual(len(result["sweep"]), 4)
        row = next(r for r in result["sweep"] if r["n"] == 16 and r["block"] == 4)
        self.assertEqual(row["tiles_grid"], 16)
        self.assertEqual(row["tiles_computed"], 10)  # 1+2+3+4
        self.assertEqual(row["tiles_skipped"], 6)
        self.assertEqual(row["tiles_partial"], 4)
        self.assertEqual(row["computed_elements"], 10 * 16)
        self.assertEqual(row["valid_elements"], 16 * 17 // 2)
        self.assertAlmostEqual(row["computed_tile_fraction"], 10 / 16, places=12)
        self.assertAlmostEqual(row["computed_fraction_of_full"], 160 / 256, places=12)
        self.assertAlmostEqual(row["masked_waste_fraction"], 1.0 - 136 / 160, places=12)
        for r in result["sweep"]:
            self.assertAlmostEqual(r["computed_elements"] + 0, r["tiles_computed"] * r["block"] * r["block"], places=9)
            self.assertEqual(r["tiles_computed"] + r["tiles_skipped"], r["tiles_grid"])
            self.assertLessEqual(r["computed_tile_fraction"], 1.0)
            self.assertGreaterEqual(r["computed_tile_fraction"], 0.5)

    def test_verify_equivalence_and_leakage(self):
        result = self._run()
        self.assertEqual(len(result["verify"]), 2)
        self.assertEqual(result["reference_past_leak_max_abs"], 0.0)
        for row in result["verify"]:
            self.assertLess(row["max_abs_error"], 1e-12)
            self.assertEqual(row["nan_count"], 0)
            self.assertEqual(row["past_leak_max_abs"], 0.0)
            self.assertGreater(row["future_rows_change_max_abs"], 1e-3)
            self.assertEqual(row["tiles_computed"] + row["tiles_skipped"], math.ceil(8 / row["block"]) ** 2)
            self.assertEqual(row["valid_elements"], 8 * 9 // 2)


class TestIOExperiment(unittest.TestCase):
    def _run(self):
        return exp.io_experiment(
            d_list=(16, 32),
            n_list=(64, 128),
            budget=1024,
            elem_bytes=2,
            block_sweep=(4, 8, 16),
            sweep_n=64,
            sweep_d=16,
            llm_examples=({"name": "toy", "heads": 2, "d": 16, "n": 128},),
        )

    def test_tiles(self):
        result = self._run()
        self.assertEqual(len(result["tiles"]), 2)
        for row, expected_block in zip(result["tiles"], (4, 2)):  # 예산 1024 B: d=16 → B=4, d=32 → B=2
            self.assertEqual(row["block"], expected_block)
            self.assertLessEqual(row["sram_tile_bytes"], 1024)
            self.assertFalse(row["next_block_fits"])
            self.assertAlmostEqual(row["asymptotic_ratio"], row["head_dim"] / (2 * row["block"]), places=12)

    def test_table(self):
        result = self._run()
        self.assertEqual(len(result["table"]), 4)
        for row in result["table"]:
            self.assertGreater(row["ratio_flash_over_standard"], 0.0)
            self.assertLess(row["ratio_flash_causal_over_standard"], row["ratio_flash_over_standard"])
            self.assertLess(row["flash_tile_workspace_bytes"], row["standard_workspace_bytes"])
            self.assertAlmostEqual(row["workspace_ratio"], row["flash_tile_workspace_bytes"] / row["standard_workspace_bytes"], places=12)
            self.assertEqual(row["standard_total_bytes"] % 2, 0)

    def test_block_sweep_and_llm(self):
        result = self._run()
        ratios = [row["ratio_flash_over_standard"] for row in result["block_sweep"]]
        self.assertEqual(ratios, sorted(ratios, reverse=True))  # 블록이 클수록 KV 재읽기가 줄어 비율이 내려간다
        self.assertTrue(any(row["fits_sram"] for row in result["block_sweep"]))
        self.assertFalse(result["block_sweep"][-1]["fits_sram"])
        self.assertEqual(len(result["llm_workspace"]), 1)
        llm = result["llm_workspace"][0]
        self.assertEqual(llm["name"], "toy")
        self.assertGreater(llm["standard_workspace_gib"], 0.0)
        self.assertGreater(llm["flash_tile_workspace_kib"], 0.0)


class TestTimingExperiment(unittest.TestCase):
    def test_small_run(self):
        result = exp.timing_experiment(n_list=(8,), d=2, block=4, repeats=1, seed=1)
        self.assertEqual(len(result["rows"]), 1)
        row = result["rows"][0]
        self.assertEqual(row["n"], 8)
        self.assertEqual(row["repeats"], 1)
        self.assertGreater(row["dense_ms"], 0.0)
        self.assertGreater(row["tiled_ms"], 0.0)
        self.assertGreater(row["tiled_over_dense"], 0.0)
        self.assertGreater(row["dense_causal_ms"], 0.0)
        self.assertGreater(row["tiled_causal_ms"], 0.0)
        with self.assertRaises(ValueError):
            exp.timing_experiment(n_list=(8,), d=2, block=4, repeats=0)


class TestSavedResults(unittest.TestCase):
    def test_results_file(self):
        self.assertTrue(os.path.exists(exp.RESULT_PATH), f"결과 JSON이 없습니다: {exp.RESULT_PATH}")
        data = exp.load_results(exp.RESULT_PATH)
        self.assertEqual(data["meta"]["day"], 14)
        for key in ("exactness", "rescaling", "stability", "causal", "io", "timing"):
            self.assertIn(key, data)

        ex = data["exactness"]
        self.assertEqual(ex["cases"], 24)
        self.assertLess(ex["overall_max_abs_error"], 1e-12)
        self.assertTrue(all(row["nan_count"] == 0 for row in ex["rows"]))
        self.assertEqual(len(ex["softmax_stats_check"]), 4)
        for row in ex["softmax_stats_check"]:
            self.assertLess(row["l_rel_error"], 1e-12)

        rs = data["rescaling"]
        self.assertEqual(len(rs["rows"]), 10)
        by_block = {row["block_k"]: row for row in rs["rows"]}
        self.assertEqual(by_block[512]["mean_rescale_events"], 0.0)
        self.assertAlmostEqual(by_block[1]["harmonic_prediction"], io.harmonic(512) - 1.0, places=4)
        # 실제 재척도 횟수는 H_M−1 기대값 근처 (표본 하나라 약간 다를 수 있음)
        for row in rs["rows"]:
            self.assertLess(abs(row["mean_rescale_events"] - row["harmonic_prediction"]), 1.0)
        scenarios = {row["order"]: row for row in rs["order_scenarios"]}
        self.assertAlmostEqual(scenarios["aligned_ascending"]["mean_rescale_events"], scenarios["aligned_ascending"]["max_possible"], places=9)
        self.assertLess(scenarios["norm_descending"]["mean_rescale_events"], scenarios["random"]["mean_rescale_events"])
        ablation = {row["block_k"]: row for row in rs["ablation_no_rescale"]}
        self.assertLess(ablation[512]["relative_l2_error"], 1e-12)
        self.assertGreater(ablation[4]["relative_l2_error"], 0.1)

        st = data["stability"]
        self.assertEqual(len(st["rows"]), 15)
        first, last = st["rows"][0], st["rows"][-1]
        self.assertEqual(first["unstable_failed_rows"], 0)
        self.assertGreater(last["unstable_failed_rows"], 0)
        self.assertGreater(last["max_logit"], 709.78)
        self.assertTrue(all(row["tiled_nan_count"] == 0 for row in st["rows"]))
        self.assertTrue(all(row["tiled_max_abs_error"] < 1e-12 for row in st["rows"]))

        cs = data["causal"]
        self.assertEqual(len(cs["sweep"]), 20)
        row = next(r for r in cs["sweep"] if r["n"] == 1024 and r["block"] == 64)
        self.assertEqual(row["tiles_computed"], 136)
        self.assertEqual(row["tiles_grid"], 256)
        self.assertAlmostEqual(row["computed_tile_fraction"], 136 / 256, places=4)
        for v in cs["verify"]:
            self.assertEqual(v["past_leak_max_abs"], 0.0)
            self.assertLess(v["max_abs_error"], 1e-12)

        ioo = data["io"]
        self.assertEqual(len(ioo["table"]), 14)
        tiles = {row["head_dim"]: row for row in ioo["tiles"]}
        self.assertEqual(tiles[64]["block"], 128)
        self.assertEqual(tiles[128]["block"], 64)
        big64 = next(r for r in ioo["table"] if r["head_dim"] == 64 and r["n"] == 16384)
        self.assertAlmostEqual(big64["ratio_flash_over_standard"], 0.251, places=3)
        big128 = next(r for r in ioo["table"] if r["head_dim"] == 128 and r["n"] == 16384)
        self.assertAlmostEqual(big128["ratio_flash_over_standard"], 0.996, places=2)
        self.assertGreater(big128["standard_workspace_mib"], 1000.0)  # 16384 → 1024 MiB (S+P)
        self.assertEqual(big128["flash_tile_workspace_kib"], 8.0)
        self.assertEqual(len(ioo["llm_workspace"]), 4)
        seven = next(r for r in ioo["llm_workspace"] if r["n"] == 16384 and r["heads"] == 32)
        self.assertAlmostEqual(seven["standard_workspace_gib"], 32.0, places=6)

        tm = data["timing"]
        self.assertEqual(len(tm["rows"]), 3)
        for row in tm["rows"]:
            self.assertGreater(row["dense_ms"], 0.0)
            self.assertGreater(row["tiled_ms"], 0.0)

    def test_figures_exist_and_nonempty(self):
        figure_dir = os.path.join(os.path.dirname(os.path.abspath(exp.__file__)), "figures")
        for name in ("day14_flashatt_online_softmax.png", "day14_flashatt_tiling_io.png"):
            path = os.path.join(figure_dir, name)
            self.assertTrue(os.path.exists(path), f"그림이 없습니다: {path}")
            self.assertGreater(os.path.getsize(path), 50_000)
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(8), b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
