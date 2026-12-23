"""Day 10 - 실험 도우미·네 실험 함수·저장 단위 테스트.

    python3 -m pytest day10 -q
    python3 -m unittest discover -s day10 -t . -v
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

try:  # 패키지로 import 될 때
    from . import experiment as exp
    from .gqa import GroupedQueryAttention
except ImportError:  # 폴더 안에서 단독 실행될 때
    import experiment as exp  # type: ignore[no-redef]
    from gqa import GroupedQueryAttention  # type: ignore[no-redef]


class TestHelpers(unittest.TestCase):
    def test_mean_and_std(self):
        self.assertEqual(exp.mean([1.0, 2.0, 3.0]), 2.0)
        self.assertAlmostEqual(exp.std([1.0, 2.0, 3.0]), math.sqrt(2.0 / 3.0), places=15)
        self.assertEqual(exp.std([5.0, 5.0]), 0.0)
        with self.assertRaises(ValueError):
            exp.mean([])
        with self.assertRaises(ValueError):
            exp.std([])

    def test_round_and_clean(self):
        self.assertAlmostEqual(exp._round(3.743e-5), 3.743e-5, places=12)
        self.assertEqual(exp._round(0.0), 0.0)
        self.assertIsNone(exp._round(float("nan")))
        self.assertIsNone(exp._round(float("inf")))
        cleaned = exp._clean(
            {
                "small": 1.23456789e-12,
                "float": 2.3456789,
                "int": 3,
                "bool": True,
                "text": "GQA",
                "nan": float("nan"),
                "list": [1.23456789, None],
            }
        )
        self.assertAlmostEqual(cleaned["small"], 1.23456789e-12, places=14)
        self.assertEqual(cleaned["int"], 3)
        self.assertIs(cleaned["bool"], True)
        self.assertIsNone(cleaned["nan"])
        self.assertAlmostEqual(cleaned["list"][0], 1.23457, places=10)

    def test_save_results_roundtrip(self):
        payload = {"a": 1.23456789, "tiny": 5.6789e-14, "nested": {"ok": float("nan")}}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "results.json")
            saved = exp.save_results(payload, path)
            self.assertEqual(saved, path)
            with open(path, encoding="utf-8") as fh:
                loaded = json.load(fh)
        self.assertAlmostEqual(loaded["a"], 1.23457, places=10)
        self.assertAlmostEqual(loaded["tiny"], 5.6789e-14, places=14)
        self.assertIsNone(loaded["nested"]["ok"])


class TestEigenAndRank(unittest.TestCase):
    def test_symmetric_eigenvalues_2x2(self):
        vals = sorted(exp.symmetric_eigenvalues([[2.0, 1.0], [1.0, 2.0]]))
        self.assertAlmostEqual(vals[0], 1.0, places=12)
        self.assertAlmostEqual(vals[1], 3.0, places=12)

    def test_symmetric_eigenvalues_diagonal_and_trace(self):
        diag = [[4.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, 1.0]]
        vals = sorted(exp.symmetric_eigenvalues(diag))
        for got, want in zip(vals, [-2.0, 1.0, 4.0]):
            self.assertAlmostEqual(got, want, places=12)
        # 임의의 대칭 4x4: 고윳값 합 = 대각합
        matrix = [
            [3.0, 0.5, -0.2, 0.1],
            [0.5, 2.0, 0.4, -0.3],
            [-0.2, 0.4, 1.5, 0.6],
            [0.1, -0.3, 0.6, 0.5],
        ]
        self.assertAlmostEqual(sum(exp.symmetric_eigenvalues(matrix)), sum(matrix[i][i] for i in range(4)), places=12)

    def test_eigen_errors(self):
        with self.assertRaises(ValueError):
            exp.symmetric_eigenvalues([])
        with self.assertRaises(ValueError):
            exp.symmetric_eigenvalues([[1.0, 2.0]])

    def test_best_rank_r_mse_identity(self):
        Y = [[1.0, 0.0], [0.0, 1.0]]
        self.assertAlmostEqual(exp.best_rank_r_mse(Y, 0), 0.5, places=12)
        self.assertAlmostEqual(exp.best_rank_r_mse(Y, 1), 0.25, places=12)
        self.assertAlmostEqual(exp.best_rank_r_mse(Y, 2), 0.0, places=12)

    def test_best_rank_r_mse_rank1_matrix(self):
        Y = [[1.0, 2.0], [2.0, 4.0]]
        self.assertAlmostEqual(exp.best_rank_r_mse(Y, 1), 0.0, places=12)
        self.assertGreater(exp.best_rank_r_mse(Y, 0), 0.0)
        with self.assertRaises(ValueError):
            exp.best_rank_r_mse([], 1)
        with self.assertRaises(ValueError):
            exp.best_rank_r_mse(Y, -1)

    def test_value_dimension_floor_on_lookup_eval(self):
        sequences = exp.build_lookup_eval_set(4, 2026)
        floor = exp.value_dimension_floor(sequences)
        self.assertEqual(floor["target_rank_min"], 4)
        self.assertEqual(floor["target_rank_max"], 4)
        self.assertLess(floor["rank_floors_mse"]["4"], 1e-15)
        self.assertGreater(floor["rank_floors_mse"]["2"], 0.0)
        self.assertGreater(floor["rank_floors_mse"]["1"], floor["rank_floors_mse"]["2"])
        # 랭크가 커질수록 하한이 내려간다
        floors = [floor["rank_floors_mse"][str(r)] for r in (1, 2, 3, 4)]
        self.assertTrue(floors[0] >= floors[1] >= floors[2] >= floors[3])


class TestStructureExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = exp.run_structure_experiment(
            d_model=8, num_heads=4, kv_values=(4, 2, 1), n_tokens=3, seed=11
        )

    def test_rows(self):
        rows = self.result["rows"]
        self.assertEqual([row["kind"] for row in rows], ["MHA", "GQA", "MQA"])
        self.assertEqual([row["num_parameters"] for row in rows], [288, 216, 180])
        self.assertAlmostEqual(rows[0]["param_ratio_vs_mha"], 1.0)
        self.assertAlmostEqual(rows[1]["param_ratio_vs_mha"], 0.75)
        self.assertAlmostEqual(rows[2]["param_ratio_vs_mha"], 0.625)
        self.assertAlmostEqual(rows[1]["theoretical_param_ratio"], 0.75)
        self.assertAlmostEqual(rows[0]["kv_cache_ratio_vs_mha"], 1.0)
        self.assertAlmostEqual(rows[1]["kv_cache_ratio_vs_mha"], 0.5)
        self.assertAlmostEqual(rows[2]["kv_cache_ratio_vs_mha"], 0.25)
        for row in rows:
            self.assertEqual(
                row["num_parameters"],
                row["q_projection_parameters"]
                + row["k_projection_parameters"]
                + row["v_projection_parameters"]
                + row["o_projection_parameters"],
            )

    def test_equivalence(self):
        eq = self.result["equivalence"]
        self.assertEqual(len(eq), 2)
        for row in eq:
            self.assertEqual(row["output_max_diff"], 0.0)
            self.assertEqual(row["weights_max_diff"], 0.0)
            self.assertLess(row["dX_max_diff"], 1e-12)
            self.assertLess(row["grad_W_k_vs_group_sum_max_diff"], 1e-12)
            self.assertLess(row["grad_W_v_vs_group_sum_max_diff"], 1e-12)


class TestCacheExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = exp.run_cache_experiment(
            llm_configs=(
                {"name": "toy MHA", "num_heads": 4, "num_kv_heads": 4, "num_layers": 2, "seq_len": 8},
                {"name": "toy MQA", "num_heads": 4, "num_kv_heads": 1, "num_layers": 2, "seq_len": 8},
            ),
            head_dim=4,
            dtype_bytes=2,
            seq_lens=(4, 8),
            grid_kv_heads=(4, 2, 1),
            grid_layers=2,
        )

    def test_llm_rows(self):
        rows = self.result["llm_configs"]
        self.assertEqual(len(rows), 2)
        mha = rows[0]
        mqa = rows[1]
        # 토큰당: 2(K,V) * layers(2) * kv(4) * head_dim(4) * 2바이트 = 128
        self.assertEqual(mha["kv_cache_bytes_per_token"], 128)
        self.assertEqual(mha["kv_cache_bytes_total"], 128 * 8)
        self.assertEqual(mqa["kv_cache_bytes_per_token"], 32)
        self.assertAlmostEqual(mqa["kv_read_ratio_vs_same_kind_mha"], 0.25)
        self.assertEqual(
            mha["formula_check_scalars"], 2 * 1 * 2 * 4 * 8 * 4
        )
        self.assertEqual(mha["formula_check_bytes"], mha["kv_cache_bytes_total"])

    def test_context_grid(self):
        grid = self.result["context_grid"]
        self.assertEqual(grid["seq_lens"], [4, 8])
        self.assertEqual(grid["kv_heads"], [4, 2, 1])
        for kv in ("4", "2", "1"):
            self.assertEqual(len(grid["gib"][kv]), 2)
        # 컨텍스트가 2배면 캐시도 2배, KV 헤드가 4배 줄면 캐시도 1/4
        self.assertAlmostEqual(grid["gib"]["4"][1], grid["gib"]["4"][0] * 2.0, places=12)
        self.assertAlmostEqual(grid["gib"]["1"][1], grid["gib"]["4"][1] / 4.0, places=12)

    def test_toy_verification(self):
        verification = self.result["toy_cache_verification"]
        self.assertEqual([row["num_kv_heads"] for row in verification], [8, 4, 2, 1])
        for row in verification:
            self.assertTrue(row["matches_formula"])
            self.assertEqual(row["cache_scalars"], row["expected_scalars"])
            self.assertEqual(row["cache_bytes_fp16"], row["expected_bytes_fp16"])
        self.assertAlmostEqual(verification[0]["ratio_vs_mha"], 1.0)
        self.assertAlmostEqual(verification[1]["ratio_vs_mha"], 0.5)
        self.assertAlmostEqual(verification[3]["ratio_vs_mha"], 0.125)


class TestDecodeCostExperiment(unittest.TestCase):
    def test_arithmetic_rows(self):
        result = exp.run_decode_cost_experiment(
            d_model=64,
            num_heads=4,
            head_dim=16,
            ctx=128,
            kv_values=(4, 2, 1),
            run_timing=False,
        )
        self.assertTrue(result["timing_rows"] == [])
        rows = result["arithmetic_rows"]
        self.assertEqual([row["num_kv_heads"] for row in rows], [4, 2, 1])
        self.assertEqual([row["kind"] for row in rows], ["MHA", "GQA", "MQA"])
        for row in rows:
            self.assertEqual(row["score_ratio_vs_mha"], 1.0)
            self.assertEqual(
                row["score_scalars_per_token_per_layer"], 2 * 4 * 128 * 16
            )
        self.assertAlmostEqual(rows[0]["kv_read_ratio_vs_mha"], 1.0)
        self.assertAlmostEqual(rows[1]["kv_read_ratio_vs_mha"], 0.5)
        self.assertAlmostEqual(rows[2]["kv_read_ratio_vs_mha"], 0.25)
        # 총 곱셈 수는 MHA > GQA > MQA
        totals = [row["total_ratio_vs_mha"] for row in rows]
        self.assertGreater(totals[0], totals[1])
        self.assertGreater(totals[1], totals[2])
        self.assertEqual(rows[0]["savings_vs_mha_pct"], 0.0)

    def test_timing_rows_small(self):
        result = exp.run_decode_cost_experiment(
            run_timing=True,
            d_model=32,
            num_heads=2,
            head_dim=8,
            ctx=32,
            kv_values=(2, 1),
            timing_d_model=8,
            timing_heads=2,
            timing_kv_values=(2, 1),
            timing_ctx=4,
            timing_steps=2,
            timing_repeats=1,
            timing_seed=0,
        )
        timing = result["timing_rows"]
        self.assertEqual(len(timing), 2)
        for row in timing:
            self.assertGreater(row["median_ms"], 0.0)
            self.assertLessEqual(row["min_ms"], row["median_ms"])
            self.assertGreaterEqual(row["max_ms"], row["median_ms"])
            self.assertEqual(row["total_tokens"], 6)
            self.assertIn("speedup_vs_mha", row)
        self.assertEqual(timing[1]["cache_scalars_end"], timing[0]["cache_scalars_end"] // 2)


class TestQualityExperimentSmall(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = exp.run_quality_experiment(
            steps=2,
            seeds=(0,),
            eval_n=4,
            batch_size=2,
            eval_every=1,
            variants=(
                {"name": "mha_h4", "label": "MHA H4", "num_heads": 4, "num_kv_heads": 4},
                {"name": "mqa_h4_g1", "label": "MQA H4", "num_heads": 4, "num_kv_heads": 1},
            ),
            uptrain_targets=(
                {
                    "name": "gqa_h4_g2",
                    "label": "MHA→GQA2",
                    "num_kv_heads": 2,
                    "steps": 2,
                    "checkpoints": (0, 2),
                },
            ),
            run_uptraining=True,
        )

    def test_top_level_structure(self):
        self.assertIn("config", self.result)
        self.assertIn("value_dimension_floor", self.result)
        self.assertIn("from_scratch", self.result)
        self.assertIn("uptraining", self.result)
        self.assertIn("attention_summaries", self.result)
        self.assertEqual(self.result["config"]["steps"], 2)
        self.assertEqual(self.result["config"]["seeds"], [0])
        self.assertGreater(self.result["config"]["baseline_mse"], 0.0)

    def test_from_scratch(self):
        rows = self.result["from_scratch"]
        self.assertEqual([row["name"] for row in rows], ["mha_h4", "mqa_h4_g1"])
        mha = rows[0]
        self.assertEqual(mha["value_dim"], 8)
        self.assertEqual(mha["num_parameters"], 288)
        self.assertEqual(mha["record_steps"], [0, 1, 2])
        self.assertEqual(len(mha["mean_curve"]), 3)
        self.assertEqual(len(mha["runs"]), 1)
        self.assertEqual(mha["final_mse_mean"], mha["seed_final_mse"][0])
        self.assertEqual(mha["final_mse_std"], 0.0)
        mqa = rows[1]
        self.assertEqual(mqa["value_dim"], 2)
        self.assertEqual(mqa["num_parameters"], 180)

    def test_uptraining(self):
        rows = self.result["uptraining"]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["name"], "gqa_h4_g2")
        self.assertEqual(row["target_num_kv_heads"], 2)
        self.assertEqual(row["record_steps"], [0, 2])
        self.assertEqual(len(row["mean_curve"]), 2)
        self.assertAlmostEqual(row["pooled_mse_mean"], row["mean_curve"][0], places=12)
        self.assertEqual(row["final_mse_mean"], row["mean_curve"][-1])
        self.assertEqual(len(row["runs"]), 1)

    def test_attention_summary(self):
        summaries = self.result["attention_summaries"]
        self.assertIn("mha_h4", summaries)
        self.assertIn("mqa_h4_g1", summaries)
        s = summaries["mha_h4"]
        self.assertEqual(s["num_heads"], 4)
        self.assertEqual(s["kv_group_of_head"], [0, 1, 2, 3])
        self.assertEqual(summaries["mqa_h4_g1"]["kv_group_of_head"], [0, 0, 0, 0])
        self.assertEqual(s["rows"], 4 * 4)
        for head_w in s["mean_weights"]:
            for row in head_w:
                self.assertAlmostEqual(sum(row), 1.0, places=10)
        for rate in s["prev_match_rate"] + s["next_match_rate"]:
            self.assertGreaterEqual(rate, 0.0)
            self.assertLessEqual(rate, 1.0)


class TestLookupHelpers(unittest.TestCase):
    def test_lookup_mse_matches_forward_definition(self):
        sequences = exp.build_lookup_eval_set(3, 2026)
        model = GroupedQueryAttention(8, 4, 2, seed=0)
        mse = exp.lookup_mse(model, sequences)
        total = 0.0
        count = 0
        for X, Y in sequences:
            out, _ = model.forward(X)
            for i in range(4):
                for j in range(8):
                    total += (out[i][j] - Y[i][j]) ** 2
                    count += 1
        self.assertAlmostEqual(mse, total / count, places=14)
        with self.assertRaises(ValueError):
            exp.lookup_mse(model, [])

    def test_train_lookup_model_checkpoints(self):
        sequences = exp.build_lookup_eval_set(2, 2026)
        model = GroupedQueryAttention(8, 4, 2, seed=1)
        _, history = exp.train_lookup_model(
            model,
            seed=0,
            steps=3,
            eval_sequences=sequences,
            batch_size=2,
            eval_every=1,
            checkpoints=(0, 3),
        )
        self.assertEqual(history["record_steps"], [0, 3])
        self.assertEqual(len(history["eval_mse"]), 2)
        self.assertTrue(all(value >= 0.0 for value in history["eval_mse"]))

    def test_train_lookup_model_errors(self):
        sequences = exp.build_lookup_eval_set(2, 2026)
        model = GroupedQueryAttention(8, 4, 2, seed=1)
        with self.assertRaises(ValueError):
            exp.train_lookup_model(model, 0, 0, sequences)
        with self.assertRaises(ValueError):
            exp.train_lookup_model(model, 0, 2, sequences, batch_size=0)


if __name__ == "__main__":
    unittest.main()
