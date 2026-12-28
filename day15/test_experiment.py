"""Day 15 - 실험 도우미 · 축소 실험 함수 · 저장 JSON/그림 검증 테스트.

    python3 -m pytest day15 -q
    python3 -m unittest discover -s day15 -t . -v
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

try:  # 패키지로 import 될 때
    from . import experiment as exp
    from . import lora as lr
except ImportError:  # 폴더 안에서 단독 실행될 때
    import experiment as exp  # type: ignore[no-redef]
    import lora as lr  # type: ignore[no-redef]


class TestHelpers(unittest.TestCase):
    def test_mean_and_std(self):
        self.assertEqual(exp.mean([2.0, 4.0]), 3.0)
        self.assertEqual(exp.std([2.0, 2.0]), 0.0)
        self.assertAlmostEqual(exp.std([1.0, 3.0]), 1.0, places=12)
        with self.assertRaises(ValueError):
            exp.mean([])
        with self.assertRaises(ValueError):
            exp.std([])

    def test_randn_matrix_shape_and_determinism(self):
        a = exp.randn_matrix(3, 4, exp.random.Random(1))
        b = exp.randn_matrix(3, 4, exp.random.Random(1))
        self.assertEqual(a, b)
        self.assertEqual(len(a), 3)
        self.assertEqual(len(a[0]), 4)
        self.assertNotEqual(a, exp.randn_matrix(3, 4, exp.random.Random(2)))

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
        self.assertEqual(cleaned["a"], 1.23457)  # type: ignore[index]
        self.assertEqual(cleaned["b"], [0.000123457, 2])  # type: ignore[index]
        self.assertEqual(cleaned["c"], [1.0, 0.0])  # type: ignore[index]
        self.assertIsNone(cleaned["d"])  # type: ignore[index]
        self.assertIsNone(cleaned["e"])  # type: ignore[index]
        self.assertIs(cleaned["f"], True)  # type: ignore[index]
        self.assertIsNone(cleaned["g"])  # type: ignore[index]

    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "day15_test.json")
            payload = {"meta": {"day": 15}, "values": [1.5, 0.0, float("nan")]}
            saved = exp.save_results(payload, path)
            self.assertEqual(saved, path)
            self.assertTrue(os.path.exists(path))
            loaded = exp.load_results(path)
            self.assertEqual(loaded["meta"]["day"], 15)
            self.assertEqual(loaded["values"], [1.5, 0.0, None])

    def test_matmul_nt_and_mse(self):
        x = [[1.0, 2.0]]
        w = [[1.0, 0.0], [0.0, 1.0]]
        self.assertEqual(exp._matmul_nt(x, w), [[1.0, 2.0]])
        self.assertEqual(exp._mse([[1.0, 2.0]], [[1.0, 1.0]]), 0.5)
        xs = [[1.0], [2.0], [3.0]]
        ys = [[10.0], [20.0], [30.0]]
        xb, yb = exp._sample_batch(xs, ys, 4, exp.random.Random(1))
        self.assertEqual(len(xb), 4)
        for row_x, row_y in zip(xb, yb):
            self.assertEqual(row_y[0], row_x[0] * 10.0)


class TestMergeEquivalenceExperiment(unittest.TestCase):
    def test_small_run(self):
        out = exp.merge_equivalence_experiment(
            in_features=6, out_features=4, rank=2, alpha=4.0, batch=3, seed=7
        )
        init = out["init"]
        self.assertTrue(init["b_all_zero"])  # type: ignore[index]
        self.assertEqual(init["delta_norm"], 0.0)  # type: ignore[index]
        self.assertEqual(init["forward_diff_vs_merged"], 0.0)  # type: ignore[index]
        self.assertEqual(init["forward_diff_vs_base"], 0.0)  # type: ignore[index]

        merge = out["merge"]
        self.assertLess(merge["max_abs_diff"], 1e-12)  # type: ignore[index]
        self.assertLess(merge["relative_l2_diff"], 1e-12)  # type: ignore[index]
        self.assertLess(merge["merged_state_max_abs_diff"], 1e-12)  # type: ignore[index]
        self.assertEqual(merge["unmerged_after_roundtrip_max_abs_diff"], 0.0)  # type: ignore[index]
        self.assertTrue(merge["base_weight_unchanged"])  # type: ignore[index]
        self.assertTrue(merge["backward_while_merged_raises"])  # type: ignore[index]
        self.assertFalse(merge["is_merged_after_unmerge"])  # type: ignore[index]

        gc = out["grad_check"]
        for key in ("max_abs_error_A", "max_abs_error_B", "max_abs_error_X"):
            self.assertLess(gc[key], 1e-5, msg=key)  # type: ignore[index]
        for key in ("max_rel_error_A", "max_rel_error_B", "max_rel_error_X"):
            self.assertLess(gc[key], 1e-4, msg=key)  # type: ignore[index]
        self.assertEqual(out["frozen_base"]["max_abs_grad_W"], 0.0)  # type: ignore[index]
        self.assertEqual(out["frozen_base"]["max_abs_grad_b"], 0.0)  # type: ignore[index]

        fs = out["first_step"]
        self.assertEqual(fs["step1_grad_A_norm"], 0.0)  # type: ignore[index]
        self.assertGreater(fs["step1_grad_B_norm"], 0.0)  # type: ignore[index]
        self.assertEqual(fs["step1_A_max_change"], 0.0)  # type: ignore[index]
        self.assertGreater(fs["step1_B_max_change"], 0.0)  # type: ignore[index]
        self.assertGreater(fs["step2_grad_A_norm"], 0.0)  # type: ignore[index]

        sc = out["scaling"]
        self.assertEqual(len(sc["rows"]), 6)  # type: ignore[index]
        self.assertEqual(sc["alpha_zero_delta_norm"], 0.0)  # type: ignore[index]
        self.assertLess(sc["delta_minus_scaling_times_BA_max_deviation"], 1e-9)  # type: ignore[index]
        self.assertLess(sc["rescaling_invariance_max_abs_diff"], 1e-12)  # type: ignore[index]

        params = out["parameters"]
        self.assertEqual(params["base_parameters"], 6 * 4 + 4)  # type: ignore[index]
        self.assertEqual(params["adapter_parameters"], 2 * (6 + 4))  # type: ignore[index]
        self.assertAlmostEqual(params["adapter_fraction"], 20 / 28, places=12)  # type: ignore[index]


class TestTargetRankFitExperiment(unittest.TestCase):
    def test_small_run(self):
        out = exp.target_rank_fit_experiment(
            dim=6, target_rank=2, ranks_lowrank=(1, 2, 4), ranks_full=(1, 2),
            batch=6, steps=40, lr_value=0.03, seeds=(0,), eval_samples=32,
            target_norm=1.0, base_seed=7,
        )
        self.assertEqual(out["config"]["dim"], 6)  # type: ignore[index]
        lr_rows = out["results"]["rankk"]  # type: ignore[index]
        gf_rows = out["results"]["gaussian"]  # type: ignore[index]
        self.assertEqual(len(lr_rows), 3)
        self.assertEqual(len(gf_rows), 2)
        # 이론값: rank-2 목표(특이값 1/√2 두 개)에서 r=1은 √(1/2), r≥2는 0
        r1 = lr_rows[0]
        self.assertAlmostEqual(r1["theory_relative_error"], math.sqrt(0.5), places=9)
        self.assertAlmostEqual(r1["theory_best_mse"], 0.5 / 6, places=9)
        self.assertLess(lr_rows[1]["theory_relative_error"], 1e-6)
        self.assertLess(lr_rows[2]["theory_relative_error"], 1e-6)
        # 측정: r=1 오차는 이론 하한 근처, r=2는 훨씬 낮다
        self.assertGreaterEqual(r1["test_mse_mean"], r1["theory_best_mse"] * 0.9)
        self.assertLess(r1["test_mse_mean"], r1["theory_best_mse"] * 2.0)
        self.assertLess(lr_rows[1]["test_mse_mean"], r1["test_mse_mean"] * 0.25)
        self.assertLess(lr_rows[2]["test_mse_mean"], r1["test_mse_mean"] * 0.25)
        self.assertLess(lr_rows[1]["weight_relative_error_mean"], 0.25)
        # 파라미터 수 공식
        self.assertEqual(r1["trainable_params"], 1 * (6 + 6))
        self.assertEqual(lr_rows[2]["trainable_params"], 4 * (6 + 6))
        self.assertAlmostEqual(lr_rows[1]["param_percent_of_full"], 100 * 2 * 12 / 36, places=9)
        # 전체 파인튜닝 기준선
        fb = out["full_finetune"]["rankk"]  # type: ignore[index]
        self.assertEqual(fb["trainable_params"], 36)
        self.assertLess(fb["test_mse_mean"], r1["test_mse_mean"])
        # 목표 특이값: rank-2 목표는 2개만 0이 아니다
        sigmas = out["targets"]["rankk"]["singular_values"]  # type: ignore[index]
        self.assertGreater(sigmas[1], 0.5)
        self.assertLess(sigmas[2], 1e-6)
        # 가우시안 목표는 이론 오차가 rank와 함께 줄어든다
        self.assertGreater(gf_rows[0]["theory_relative_error"], gf_rows[1]["theory_relative_error"])
        self.assertGreater(gf_rows[0]["theory_relative_error"], 0.5)


class TestFinetuneExperiment(unittest.TestCase):
    def test_small_run(self):
        configs = (
            ("frozen", {"layer1": "frozen", "layer2": "frozen"}),
            ("full", {"layer1": "full", "layer2": "full"}),
            ("lora_both_r1", {"layer1": "lora", "layer2": "lora", "rank1": 1, "rank2": 1}),
            ("lora_layer1_r1", {"layer1": "lora", "layer2": "frozen", "rank1": 1, "rank2": 1}),
        )
        out = exp.finetune_experiment(
            in_features=4, hidden=6, out_features=2,
            pretrain_steps=8, adapt_steps=12, batch=4, lr_value=0.02,
            seeds=(0,), train_samples=24, test_samples=12,
            curve_samples=6, curve_every=6, noise=0.05,
            shift_rank=1, shift_scale=0.4, configs=configs,
        )
        ft = out["finetune"]
        self.assertEqual(ft["base_parameters"], 4 * 6 + 6 + 6 * 2 + 2)  # type: ignore[index]
        summary = {row["name"]: row for row in ft["summary"]}  # type: ignore[index]
        self.assertEqual(set(summary), {"frozen", "full", "lora_both_r1", "lora_layer1_r1"})
        self.assertEqual(summary["frozen"]["trainable_params"], 0)
        self.assertEqual(summary["frozen"]["forgetting_mean"], 0.0)
        self.assertEqual(summary["frozen"]["trainable_fraction"], 0.0)
        self.assertEqual(summary["full"]["trainable_params"], 44)
        self.assertAlmostEqual(summary["full"]["trainable_fraction"], 1.0, places=12)
        self.assertEqual(summary["lora_both_r1"]["trainable_params"], 1 * (4 + 6) + 1 * (6 + 2))
        self.assertEqual(summary["lora_layer1_r1"]["trainable_params"], 1 * (4 + 6))
        self.assertAlmostEqual(summary["lora_layer1_r1"]["trainable_fraction"], 10 / 44, places=9)
        # 곡선 스텝: frozen은 0만, 학습 설정은 0·6·12
        self.assertEqual([c["step"] for c in summary["frozen"]["curve"]], [0])
        self.assertEqual([c["step"] for c in summary["full"]["curve"]], [0, 6, 12])
        self.assertEqual([c["step"] for c in summary["lora_both_r1"]["curve"]], [0, 6, 12])
        for row in summary.values():
            self.assertGreater(row["task_b_mse_mean"], 0.0)
            self.assertGreaterEqual(row["task_b_mse_std"], 0.0)
        self.assertEqual(len(ft["seeds"]), 4)  # type: ignore[index]
        self.assertTrue(0.0 < ft["base_task_a_r2_mean"] <= 1.0)  # type: ignore[index]

        spec = out["spectrum"]["layers"]  # type: ignore[index]
        self.assertEqual(spec["layer1"]["shape"], [6, 4])
        self.assertEqual(spec["layer1"]["max_rank"], 4)
        self.assertEqual(spec["layer2"]["shape"], [2, 6])
        self.assertEqual(spec["layer2"]["max_rank"], 2)
        self.assertEqual(len(spec["layer1"]["full_ft_spectrum_normalized_mean"]), 4)
        self.assertEqual(len(spec["layer2"]["random_spectrum_normalized_mean"]), 2)
        self.assertEqual(set(spec["layer1"]["full_ft_top_energy_mean"].keys()), {"1", "2", "4"})
        self.assertEqual(set(spec["layer2"]["full_ft_top_energy_mean"].keys()), {"1", "2"})
        energies = spec["layer1"]["full_ft_top_energy_mean"]
        self.assertLessEqual(energies["1"], energies["2"])
        self.assertLessEqual(energies["2"], energies["4"])
        self.assertGreaterEqual(energies["4"], 0.0)
        self.assertLessEqual(energies["4"], 1.0 + 1e-9)


class TestEfficiencyExperiment(unittest.TestCase):
    def test_structure_and_values(self):
        out = exp.efficiency_experiment()
        layer = out["layer_4096"]
        self.assertEqual(layer["full_params"], 4096 * 4096)  # type: ignore[index]
        self.assertEqual(len(layer["rows"]), 8)  # type: ignore[index]
        r8 = next(r for r in layer["rows"] if r["rank"] == 8)  # type: ignore[index]
        self.assertEqual(r8["lora_params"], 8 * (4096 + 4096))
        self.assertAlmostEqual(r8["percent_of_full"], 100 * 65536 / 16777216, places=12)
        self.assertAlmostEqual(r8["reduction_factor"], 256.0, places=9)

        archs = {a["key"]: a for a in out["architectures"]}  # type: ignore[index]
        gpt2 = archs["gpt2_small"]
        llama = archs["llama_7b"]
        self.assertEqual(gpt2["full_params"], 124_439_808)
        self.assertEqual(llama["full_params"], 6_738_681_856)
        self.assertAlmostEqual(gpt2["full_optimizer_state_mb"], 124_439_808 * 8 / 1024**2, places=4)
        self.assertAlmostEqual(llama["full_optimizer_state_mb"], 6_738_681_856 * 8 / 1024**2, places=4)

        gpt_all8 = next(c for c in gpt2["configs"] if c["kind"] == "lora" and c["which"] == "all" and c["rank"] == 8)
        self.assertEqual(gpt_all8["trainable_params"], 1_327_104)
        self.assertAlmostEqual(gpt_all8["percent_trainable"], 100 * 1_327_104 / 124_439_808, places=4)
        self.assertAlmostEqual(gpt_all8["optimizer_state_mb"], 1_327_104 * 8 / 1024**2, places=3)
        self.assertAlmostEqual(gpt_all8["optimizer_reduction_factor"], 93.8, places=1)

        llama_qv16 = next(c for c in llama["configs"] if c["kind"] == "lora" and c["which"] == "q_v" and c["rank"] == 16)
        self.assertEqual(llama_qv16["trainable_params"], 8_388_608)
        llama_all16 = next(c for c in llama["configs"] if c["kind"] == "lora" and c["which"] == "all" and c["rank"] == 16)
        self.assertEqual(llama_all16["trainable_params"], 39_976_960)
        self.assertAlmostEqual(llama_all16["percent_trainable"], 0.593, places=3)
        self.assertAlmostEqual(llama_all16["optimizer_reduction_factor"], 168.6, places=1)

        inf = out["inference_overhead"]
        self.assertEqual(len(inf), 4)  # type: ignore[index]
        llama_inf = next(r for r in inf if r["architecture"] == "llama_7b" and r["rank"] == 16)  # type: ignore[index]
        self.assertEqual(llama_inf["unmerged_extra_mults_per_token"], 39_976_960)
        self.assertAlmostEqual(llama_inf["unmerged_overhead_percent"], 0.617, places=2)
        self.assertEqual(llama_inf["merged_extra_mults_per_token"], 0)
        gpt_inf = next(r for r in inf if r["architecture"] == "gpt2_small" and r["rank"] == 8)  # type: ignore[index]
        self.assertEqual(gpt_inf["base_mults_per_token"], 12 * (4 * 768 * 768 + 2 * 768 * 3072))
        self.assertEqual(gpt_inf["unmerged_extra_mults_per_token"], 1_327_104)


class TestSavedResultsAndFigures(unittest.TestCase):
    def test_saved_results_file(self):
        self.assertTrue(os.path.exists(exp.RESULT_PATH), f"결과 JSON이 없습니다: {exp.RESULT_PATH}")
        data = exp.load_results(exp.RESULT_PATH)
        self.assertEqual(data["meta"]["day"], 15)
        self.assertEqual(data["meta"]["date"], "2026-12-28")
        for key in ("merge_equivalence", "target_rank_fit", "finetune", "spectrum", "efficiency"):
            self.assertIn(key, data)

        me = data["merge_equivalence"]
        self.assertEqual(me["init"]["delta_norm"], 0.0)
        self.assertLess(me["merge"]["max_abs_diff"], 1e-12)
        self.assertEqual(me["frozen_base"]["max_abs_grad_W"], 0.0)
        self.assertEqual(me["first_step"]["step1_grad_A_norm"], 0.0)
        self.assertGreater(me["first_step"]["step1_grad_B_norm"], 0.0)
        self.assertGreater(me["first_step"]["step2_grad_A_norm"], 0.0)
        self.assertEqual(me["scaling"]["alpha_zero_delta_norm"], 0.0)
        self.assertLess(me["scaling"]["delta_minus_scaling_times_BA_max_deviation"], 1e-9)
        self.assertLess(me["scaling"]["rescaling_invariance_max_abs_diff"], 1e-12)
        self.assertEqual(me["parameters"]["base_parameters"], 400)
        self.assertEqual(me["parameters"]["adapter_parameters"], 160)

        fit = data["target_rank_fit"]
        rk = {r["rank"]: r for r in fit["results"]["rankk"]}
        self.assertEqual(sorted(rk), [1, 2, 3, 4, 6, 8])
        self.assertAlmostEqual(rk[1]["theory_relative_error"], math.sqrt(2 / 3), places=5)
        self.assertAlmostEqual(rk[1]["weight_relative_error_mean"], 0.817, places=2)
        self.assertLess(rk[3]["test_mse_mean"], 1e-5)
        self.assertLess(rk[4]["test_mse_mean"], 1e-5)
        gf = {r["rank"]: r for r in fit["results"]["gaussian"]}
        self.assertEqual(sorted(gf), [1, 2, 4, 8])
        self.assertGreater(gf[1]["test_mse_mean"], gf[8]["test_mse_mean"])
        self.assertLess(gf[8]["test_mse_mean"], gf[8]["theory_best_mse"] * 2.0)
        self.assertEqual(fit["full_finetune"]["rankk"]["trainable_params"], 256)
        self.assertLess(fit["full_finetune"]["rankk"]["test_mse_mean"], 1e-3)

        ft = data["finetune"]
        self.assertEqual(ft["base_parameters"], 742)
        summary = {r["name"]: r for r in ft["summary"]}
        self.assertEqual(
            set(summary),
            {"frozen", "full", "lora_both_r1", "lora_both_r2", "lora_both_r4",
             "lora_layer1_r2", "lora_layer2_r2"},
        )
        self.assertEqual(summary["frozen"]["trainable_params"], 0)
        self.assertEqual(summary["frozen"]["forgetting_mean"], 0.0)
        self.assertEqual(summary["full"]["trainable_params"], 742)
        self.assertEqual(summary["lora_both_r2"]["trainable_params"], 172)
        self.assertEqual(summary["lora_both_r4"]["trainable_params"], 344)
        self.assertEqual(summary["lora_layer1_r2"]["trainable_params"], 96)
        self.assertEqual(summary["lora_layer2_r2"]["trainable_params"], 76)
        self.assertLess(summary["lora_both_r4"]["task_b_mse_mean"], summary["full"]["task_b_mse_mean"])
        self.assertLess(summary["lora_both_r2"]["task_b_mse_mean"], summary["lora_both_r1"]["task_b_mse_mean"])
        self.assertGreater(summary["lora_both_r1"]["task_b_mse_mean"], summary["lora_both_r2"]["task_b_mse_mean"])
        self.assertGreater(ft["base_task_a_r2_mean"], 0.85)
        self.assertEqual(len(summary["full"]["curve"]), 5)  # 0,60,120,180,240

        spec = data["spectrum"]["layers"]
        self.assertEqual(spec["layer1"]["shape"], [32, 16])
        self.assertEqual(spec["layer2"]["shape"], [6, 32])
        for name in ("layer1", "layer2"):
            ft_e = spec[name]["full_ft_top_energy_mean"]
            rand_e = spec[name]["random_top_energy_mean"]
            self.assertGreater(ft_e["2"], rand_e["2"])
        self.assertGreater(spec["layer1"]["full_ft_top_energy_mean"]["2"], 0.65)
        self.assertGreater(spec["layer2"]["full_ft_top_energy_mean"]["2"], 0.65)

        eff = data["efficiency"]
        self.assertEqual(eff["architectures"][0]["full_params"], 124_439_808)
        self.assertEqual(eff["architectures"][1]["full_params"], 6_738_681_856)
        self.assertAlmostEqual(
            eff["inference_overhead"][3]["unmerged_overhead_percent"], 0.617, places=2
        )

        # JSON에 NaN/Inf가 없어야 한다
        text = json.dumps(data)
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)

    def test_figures_exist_and_nonempty(self):
        figure_dir = os.path.join(os.path.dirname(os.path.abspath(exp.__file__)), "figures")
        for name in ("day15_lora_rank_fit.png", "day15_lora_finetune_spectrum.png"):
            path = os.path.join(figure_dir, name)
            self.assertTrue(os.path.exists(path), f"그림이 없습니다: {path}")
            self.assertGreater(os.path.getsize(path), 50_000)
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(8), b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
