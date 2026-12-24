"""Day 11 - 실험 도우미·데이터 생성·네 실험 함수·저장 단위 테스트.

    python3 -m pytest day11 -q
    python3 -m unittest discover -s day11 -t . -v
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

try:  # 패키지로 import 될 때
    from . import experiment as exp
except ImportError:  # 폴더 안에서 단독 실행될 때
    import experiment as exp  # type: ignore[no-redef]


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
                "text": "INT4",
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


class TestDataGenerators(unittest.TestCase):
    def test_key_matrix_outliers(self):
        keys, channels = exp.make_key_matrix(48, 16, seed=3, outlier_channels=4, outlier_offset=6.0)
        self.assertEqual(len(keys), 48)
        self.assertEqual(len(keys[0]), 16)
        self.assertEqual(len(channels), 4)
        self.assertEqual(channels, sorted(channels))
        outlier_set = set(channels)
        normal_max = [max(abs(keys[i][j]) for i in range(48)) for j in range(16) if j not in outlier_set]
        outlier_max = [max(abs(keys[i][j]) for i in range(48)) for j in channels]
        self.assertGreater(exp.mean(outlier_max), exp.mean(normal_max) * 1.8)

    def test_key_matrix_deterministic_and_validation(self):
        a, ca = exp.make_key_matrix(16, 8, seed=9, outlier_channels=2)
        b, cb = exp.make_key_matrix(16, 8, seed=9, outlier_channels=2)
        self.assertEqual(a, b)
        self.assertEqual(ca, cb)
        with self.assertRaises(ValueError):
            exp.make_key_matrix(0, 8, seed=1)
        with self.assertRaises(ValueError):
            exp.make_key_matrix(4, 8, seed=1, outlier_channels=9)
        no_outlier, none_channels = exp.make_key_matrix(8, 6, seed=1, outlier_channels=0)
        self.assertEqual(none_channels, [])
        self.assertEqual(len(no_outlier), 8)

    def test_value_matrix_outliers(self):
        values, tokens = exp.make_value_matrix(64, 16, seed=5, outlier_fraction=0.1, outlier_scale=5.0)
        self.assertEqual(len(values), 64)
        self.assertEqual(len(tokens), 6)  # round(64*0.1) = 6
        token_max = [max(abs(v) for v in row) for row in values]
        outlier_set = set(tokens)
        normal_mean = exp.mean([token_max[i] for i in range(64) if i not in outlier_set])
        outlier_mean = exp.mean([token_max[i] for i in tokens])
        self.assertGreater(outlier_mean, normal_mean * 2.5)

    def test_value_matrix_deterministic_and_validation(self):
        a, ta = exp.make_value_matrix(20, 8, seed=4, outlier_fraction=0.2)
        b, tb = exp.make_value_matrix(20, 8, seed=4, outlier_fraction=0.2)
        self.assertEqual(a, b)
        self.assertEqual(ta, tb)
        self.assertEqual(len(ta), 4)
        zero_frac, zero_tokens = exp.make_value_matrix(20, 8, seed=4, outlier_fraction=0.0)
        self.assertEqual(zero_tokens, [])
        self.assertTrue(all(math.isfinite(v) for row in zero_frac for v in row))
        with self.assertRaises(ValueError):
            exp.make_value_matrix(20, 8, seed=4, outlier_fraction=1.5)
        with self.assertRaises(ValueError):
            exp.make_value_matrix(0, 8, seed=4)

    def test_profile_helpers(self):
        matrix = [[1.0, -4.0], [-2.0, 3.0]]
        self.assertEqual(exp._channel_max_abs(matrix), [2.0, 4.0])
        self.assertEqual(exp._token_max_abs(matrix), [4.0, 3.0])
        approx = [[1.0, -4.0], [-1.0, 3.0]]
        self.assertEqual(exp._channel_max_abs_error(matrix, approx), [1.0, 0.0])
        rms = exp._token_rms_error(matrix, approx)
        self.assertAlmostEqual(rms[0], 0.0, places=15)
        self.assertAlmostEqual(rms[1], math.sqrt(0.5), places=15)


class TestQuantizationErrorExperiment(unittest.TestCase):
    def setUp(self):
        names = ("int8_token", "int4_token", "int4_channel")
        schemes = [s for s in exp.QUANT_SCHEMES if s["name"] in names]
        self.result = exp.run_quantization_error_experiment(rows=32, cols=16, seed=1, schemes=schemes)

    def test_rows_and_metrics(self):
        rows = self.result["rows"]
        self.assertEqual(len(rows), 3)
        by_name = {row["name"]: row for row in rows}
        for row in rows:
            self.assertGreater(row["k_sqnr_db"], 5.0)
            self.assertGreater(row["v_sqnr_db"], 5.0)
            self.assertGreater(row["k_total_bytes"], 0)
            self.assertGreater(row["v_total_bytes"], 0)
            self.assertGreater(row["k_max_abs_error"], 0.0)
        # K(채널 이상치)는 per-channel, V(토큰 이상치)는 per-token이 유리하다
        self.assertGreater(by_name["int4_channel"]["k_sqnr_db"], by_name["int4_token"]["k_sqnr_db"])
        self.assertGreater(by_name["int4_token"]["v_sqnr_db"], by_name["int4_channel"]["v_sqnr_db"])
        self.assertGreater(by_name["int8_token"]["k_sqnr_db"], by_name["int4_token"]["k_sqnr_db"])

    def test_key_channel_profile(self):
        profile = self.result["key_channel_profile"]
        self.assertEqual(len(profile["outlier_channels"]), exp.KEY_OUTLIER_CHANNELS)
        self.assertEqual(len(profile["channel_max_abs"]), 16)
        self.assertEqual(len(profile["int4_token_max_abs_error"]), 16)
        self.assertEqual(len(profile["int4_channel_max_abs_error"]), 16)
        self.assertGreater(profile["outlier_channel_mean_max_abs"], profile["normal_channel_mean_max_abs"])
        # per-token은 이상치 채널에 스케일을 뺏겨 일반 채널 오차가 per-channel보다 크다
        self.assertGreater(
            profile["normal_channel_mean_error_int4_token"],
            profile["normal_channel_mean_error_int4_channel"],
        )

    def test_value_token_profile(self):
        profile = self.result["value_token_profile"]
        self.assertEqual(len(profile["token_max_abs"]), 32)
        self.assertEqual(len(profile["outlier_tokens"]), 3)  # round(32*0.1)
        self.assertGreater(profile["outlier_token_mean_max_abs"], profile["normal_token_mean_max_abs"])
        self.assertLess(
            profile["normal_token_mean_rms_error_int4_token"],
            profile["normal_token_mean_rms_error_int4_channel"],
        )


class TestAttentionErrorExperiment(unittest.TestCase):
    def setUp(self):
        names = ("fp16", "k_int4_token", "v_int4_token", "both_int4_token")
        configs = [c for c in exp.ATTENTION_CONFIGS if c["name"] in names]
        self.result = exp.run_attention_error_experiment(
            seq_len=32, head_dim=8, num_queries=4, seed=3, configs=configs, group_sizes=(8,)
        )

    def test_rows(self):
        rows = self.result["rows"]
        self.assertEqual(len(rows), 4)
        by_name = {row["name"]: row for row in rows}
        fp = by_name["fp16"]
        self.assertEqual(fp["output_relative_error"], 0.0)
        self.assertEqual(fp["weight_tv_distance"], 0.0)
        self.assertEqual(fp["argmax_match_rate"], 1.0)
        self.assertIsNone(fp["k_sqnr_db"])
        self.assertIsNone(fp["v_sqnr_db"])
        for name in ("k_int4_token", "v_int4_token", "both_int4_token"):
            row = by_name[name]
            self.assertGreater(row["output_relative_error"], 0.0)
            self.assertLessEqual(row["argmax_match_rate"], 1.0)
            self.assertGreaterEqual(row["weight_tv_distance"], 0.0)
        self.assertIsNotNone(by_name["k_int4_token"]["k_sqnr_db"])
        self.assertIsNone(by_name["k_int4_token"]["v_sqnr_db"])
        self.assertIsNone(by_name["v_int4_token"]["k_sqnr_db"])
        self.assertIsNotNone(by_name["v_int4_token"]["v_sqnr_db"])
        self.assertIsNotNone(by_name["both_int4_token"]["k_sqnr_db"])
        self.assertIsNotNone(by_name["both_int4_token"]["v_sqnr_db"])

    def test_v_only_keeps_argmax(self):
        by_name = {row["name"]: row for row in self.result["rows"]}
        v_row = by_name["v_int4_token"]
        self.assertEqual(v_row["weight_tv_distance"], 0.0)
        self.assertEqual(v_row["argmax_match_rate"], 1.0)
        self.assertGreater(v_row["v_sqnr_db"], 5.0)

    def test_group_sweep(self):
        sweep = self.result["group_sweep"]["rows"]
        self.assertEqual(len(sweep), 3)  # group 8 + per-token + per-channel
        by_name = {row["name"]: row for row in sweep}
        self.assertEqual(by_name["int4_group_t8"]["group_size"], 8)
        self.assertIsNone(by_name["int4_token"]["group_size"])
        self.assertIsNone(by_name["int4_channel"]["group_size"])
        self.assertGreater(by_name["int4_group_t8"]["k_sqnr_db"], by_name["int4_token"]["k_sqnr_db"])
        self.assertEqual(self.result["config"]["seq_len"], 32)


class TestQualityExperiment(unittest.TestCase):
    def setUp(self):
        names = ("fp16", "both_int8_token", "both_int4_token")
        configs = [c for c in exp.QUALITY_CONFIGS if c["name"] in names]
        self.result = exp.run_quality_experiment(
            steps=5, seeds=(0,), eval_n=4, eval_every=5, batch_size=4, configs=configs
        )

    def test_config_and_trained(self):
        config = self.result["config"]
        self.assertEqual(config["num_heads"], exp.LOOKUP_HEADS)
        self.assertEqual(config["num_kv_heads"], exp.LOOKUP_KV_HEADS)
        self.assertEqual(config["d_k"], 4)
        self.assertEqual(config["num_parameters"], 288)
        self.assertEqual(len(self.result["trained"]), 1)
        self.assertEqual(self.result["trained"][0]["seed"], 0)
        self.assertGreater(config["baseline_mse"], 0.5)

    def test_rows(self):
        rows = self.result["rows"]
        self.assertEqual([row["name"] for row in rows], ["fp16", "both_int8_token", "both_int4_token"])
        by_name = {row["name"]: row for row in rows}
        fp = by_name["fp16"]
        self.assertAlmostEqual(fp["mse_mean"], self.result["trained"][0]["fp16_mse"], places=15)
        self.assertEqual(fp["mse_std"], 0.0)
        self.assertEqual(len(fp["seed_mse"]), 1)
        self.assertIsNone(fp["k_sqnr_db_mean"])
        for name in ("both_int8_token", "both_int4_token"):
            row = by_name[name]
            self.assertTrue(math.isfinite(row["mse_mean"]))
            self.assertGreater(row["mse_mean"], 0.0)
            self.assertIsNotNone(row["k_sqnr_db_mean"])
            self.assertIsNotNone(row["v_sqnr_db_mean"])
        self.assertGreater(by_name["both_int8_token"]["k_sqnr_db_mean"], by_name["both_int4_token"]["k_sqnr_db_mean"])


class TestMemoryExperiment(unittest.TestCase):
    def setUp(self):
        configs = ({"name": "toy", "num_heads": 2, "num_kv_heads": 2, "num_layers": 1, "seq_len": 8},)
        precisions = (exp.PRECISIONS[0], exp.PRECISIONS[1], exp.PRECISIONS[4])
        self.result = exp.run_memory_experiment(
            configs=configs, precisions=precisions, context_seq_lens=(512, 1024)
        )

    def test_llm_rows(self):
        row = self.result["llm_configs"][0]
        self.assertEqual(row["name"], "toy")
        self.assertEqual(row["fp16_bytes"], 2 * 1 * 2 * 8 * 128 * 2)
        fp16 = row["precisions"]["fp16"]
        int8 = row["precisions"]["int8_token"]
        mixed = row["precisions"]["mixed_k4c_v8t"]
        self.assertEqual(fp16["ratio_vs_fp16"], 1.0)
        self.assertEqual(fp16["scale_bytes"], 0)
        self.assertLess(int8["ratio_vs_fp16"], 1.0)
        self.assertLess(mixed["ratio_vs_fp16"], int8["ratio_vs_fp16"])
        self.assertGreater(int8["scale_bytes"], 0)
        for name in ("fp16", "int8_token", "mixed_k4c_v8t"):
            self.assertGreater(row["precisions"][name]["bytes_per_token"], 0)

    def test_context_grid(self):
        grid = self.result["context_grid"]
        self.assertEqual(grid["seq_lens"], [512, 1024])
        self.assertEqual(grid["num_layers"], 32)
        self.assertEqual(grid["num_kv_heads"], 32)
        self.assertEqual(set(grid["gib"]), {"fp16", "int8_token", "mixed_k4c_v8t"})
        self.assertAlmostEqual(grid["gib"]["fp16"][0], 0.25, places=12)  # 32층·KV32·ctx512·fp16
        for name in grid["gib"]:
            self.assertEqual(len(grid["gib"][name]), 2)
            self.assertLess(grid["gib"][name][0], grid["gib"][name][1])
        self.assertLess(grid["gib"]["int8_token"][0], grid["gib"]["fp16"][0])

    def test_verification(self):
        verification = self.result["verification"]
        self.assertTrue(verification["match"])
        self.assertEqual(verification["actual_bytes"], verification["formula_bytes"])
        self.assertEqual(verification["actual_bytes"], 288)
        self.assertEqual(verification["fp16_bytes"], 512)
        self.assertGreater(verification["max_dequant_abs_error_k"], 0.0)
        self.assertEqual(verification["cache_describe"]["total_bytes"], 288)


if __name__ == "__main__":
    unittest.main()
