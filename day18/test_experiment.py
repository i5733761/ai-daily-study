"""Day 18 - 실험 도우미 · 저장된 결과 JSON · 그림 검증 테스트.

    python3 -m pytest day18 -q
    python3 -m unittest discover -s day18 -t . -v
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

try:  # 패키지로 import 될 때
    from . import experiment as exp
    from . import quantptq as qp
except ImportError:  # 폴더 안에서 단독 실행될 때
    import experiment as exp  # type: ignore[no-redef]
    import quantptq as qp  # type: ignore[no-redef]

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_PATH = os.path.join(HERE, "results", "day18_results.json")
FIGURE_DIR = os.path.join(HERE, "figures")


class TestHelpers(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(exp.mean([1.0, 2.0, 3.0]), 2.0)
        with self.assertRaises(ZeroDivisionError):
            exp.mean([])

    def test_round_and_clean(self):
        self.assertEqual(exp._round(0.0), 0.0)
        self.assertEqual(exp._round(3), 3)
        self.assertIsNone(exp._round(float("nan")))
        self.assertIsNone(exp._round(float("inf")))
        self.assertAlmostEqual(exp._round(3.743214e-5), 3.74321e-5, places=12)
        cleaned = exp._clean(
            {
                "a": 1.23456789,
                "b": [0.000123456789, 2],
                "c": (1.0, 0.0),
                "d": float("nan"),
                "f": True,
                "g": None,
                "h": "text",
                "i": 7,
            }
        )
        self.assertEqual(cleaned["a"], 1.23457)  # type: ignore[index]
        self.assertEqual(cleaned["b"], [0.000123457, 2])  # type: ignore[index]
        self.assertEqual(cleaned["c"], [1.0, 0.0])  # type: ignore[index]
        self.assertIsNone(cleaned["d"])  # type: ignore[index]
        self.assertIs(cleaned["f"], True)  # type: ignore[index]
        self.assertIsNone(cleaned["g"])  # type: ignore[index]
        self.assertEqual(cleaned["h"], "text")  # type: ignore[index]
        self.assertEqual(cleaned["i"], 7)  # type: ignore[index]

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "res.json")
            saved = exp.save_results({"x": 0.123456789, "nested": {"y": [1, 2.5]}}, path)
            self.assertEqual(saved, path)
            loaded = exp.load_results(path)
            self.assertEqual(loaded["x"], 0.123457)
            self.assertEqual(loaded["nested"]["y"], [1, 2.5])  # type: ignore[index]

    def test_make_weight_matrix_deterministic_and_outliers(self):
        w1, outliers = exp.make_weight_matrix()
        w2, outliers2 = exp.make_weight_matrix()
        self.assertEqual(w1, w2)
        self.assertEqual(outliers, outliers2)
        self.assertEqual(len(w1), exp.W_ROWS)
        self.assertEqual(len(w1[0]), exp.W_COLS)
        self.assertEqual(len(outliers), exp.W_OUTLIER_CHANNELS)
        self.assertEqual(outliers, sorted(outliers))
        self.assertEqual(len(set(outliers)), len(outliers))
        # 이상치 열은 비이상치 열의 중앙값보다 훨씬 크다
        col_max = [max(abs(row[j]) for row in w1) for j in range(exp.W_COLS)]
        normal = sorted(col_max[j] for j in range(exp.W_COLS) if j not in set(outliers))
        median_normal = normal[len(normal) // 2]
        for j in outliers:
            self.assertGreater(col_max[j], 3.0 * median_normal)

    def test_make_weight_with_strength(self):
        w, outliers = exp.make_weight_matrix()
        same = exp.make_weight_with_strength(exp.W_OUTLIER_STRENGTH, w, outliers)
        self.assertEqual(same, w)
        doubled = exp.make_weight_with_strength(2.0 * exp.W_OUTLIER_STRENGTH, w, outliers)
        j = outliers[0]
        self.assertAlmostEqual(doubled[0][j], 2.0 * w[0][j])
        other = next(k for k in range(exp.W_COLS) if k not in set(outliers))
        self.assertEqual(doubled[0][other], w[0][other])

    def test_make_activation_and_weight(self):
        x, w, outliers = exp.make_activation_and_weight()
        self.assertEqual(len(x), exp.X_TOKENS)
        self.assertEqual(len(x[0]), exp.X_IN)
        self.assertEqual(len(w), exp.Y_OUT)
        self.assertEqual(len(w[0]), exp.X_IN)
        self.assertEqual(len(outliers), exp.X_OUTLIER_CHANNELS)
        out_set = set(outliers)
        for j in outliers:
            self.assertGreater(exp.mean([abs(x[t][j]) for t in range(exp.X_TOKENS)]), 0.5 * exp.X_OUTLIER_MAG)
        normal_means = [
            exp.mean([abs(x[t][j]) for t in range(exp.X_TOKENS)])
            for j in range(exp.X_IN)
            if j not in out_set
        ]
        self.assertLess(max(normal_means), 1.6)
        x2, w2, outliers2 = exp.make_activation_and_weight()
        self.assertEqual(x, x2)
        self.assertEqual(w, w2)
        self.assertEqual(outliers, outliers2)

    def test_make_correlated_activation(self):
        x = exp.make_correlated_activation(32, 16, rho=0.9, outlier_cols=(3, 11), outlier_mult=6.0, seed=5)
        self.assertEqual(len(x), 32)
        self.assertEqual(len(x[0]), 16)
        same = exp.make_correlated_activation(32, 16, rho=0.9, outlier_cols=(3, 11), outlier_mult=6.0, seed=5)
        self.assertEqual(x, same)
        # 이웃 열 상관이 높다
        a = [row[0] for row in x]
        b = [row[1] for row in x]
        ma, mb = exp.mean(a), exp.mean(b)
        cov = sum((u - ma) * (v - mb) for u, v in zip(a, b))
        va = sum((u - ma) ** 2 for u in a)
        vb = sum((v - mb) ** 2 for v in b)
        corr = cov / math.sqrt(va * vb)
        self.assertGreater(corr, 0.5)
        # 이상치 열은 6배 커져 있다
        sd_out = math.sqrt(sum(v * v for v in [row[3] for row in x]) / 32)
        sd_norm = math.sqrt(sum(v * v for v in [row[4] for row in x]) / 32)
        self.assertGreater(sd_out, 2.5 * sd_norm)

    def test_make_gptq_weight(self):
        w = exp.make_gptq_weight()
        self.assertEqual((len(w), len(w[0])), (exp.G_OUT, exp.G_IN))
        self.assertEqual(w, exp.make_gptq_weight())

    def test_quant_metrics_keys(self):
        w = [[1.0, -1.0], [0.5, -0.5]]
        qw = qp.quantize_symmetric(w, 4, "per_channel")
        metrics = exp._quant_metrics(w, qw)
        self.assertEqual(set(metrics), {"sqnr_db", "rel_error", "max_abs_error", "bits_per_param"})
        self.assertGreater(metrics["sqnr_db"], 0.0)
        self.assertAlmostEqual(metrics["bits_per_param"], 4.0 + 16.0 / 2)  # 행마다 스케일 16비트가 2개 원소를 덮음

    def test_output_metrics_keys(self):
        ref = [[1.0, 2.0], [3.0, 4.0]]
        approx = [[1.0, 2.0], [3.0, 3.5]]
        m = exp._output_metrics(ref, approx)
        self.assertEqual(set(m), {"output_rel_error", "output_sqnr_db", "output_max_abs_error"})
        m2 = exp._output_metrics(ref, approx, weight_rel=0.25)
        self.assertEqual(m2["weight_rel_error"], 0.25)


class TestMemoryBandwidthExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mb = exp.run_memory_bandwidth()
        cls.models = cls.mb["models"]

    def _row(self, model: str, name: str) -> dict:
        return next(r for r in self.models[model]["formats"] if r["name"] == name)  # type: ignore[index]

    def test_schema(self):
        self.assertEqual(set(self.models), {"7B", "70B"})
        self.assertEqual(self.mb["hardware"]["bandwidth_tb_s"], 3.35)  # type: ignore[index]
        for model in ("7B", "70B"):
            self.assertEqual(len(self.models[model]["formats"]), len(exp.FORMATS))  # type: ignore[index]
            for row in self.models[model]["formats"]:  # type: ignore[index]
                for key in (
                    "name", "bits_per_param", "total_gb", "gpus", "decode_ms",
                    "tokens_per_s", "speedup_vs_fp16", "kv_equal_context_tokens",
                ):
                    self.assertIn(key, row)

    def test_fp16_known_values(self):
        r7 = self._row("7B", "fp16")
        self.assertAlmostEqual(r7["total_gb"], 13.4774, places=3)
        self.assertEqual(r7["gpus"], 1)
        self.assertAlmostEqual(r7["decode_ms"], 4.0231, places=3)
        self.assertAlmostEqual(r7["tokens_per_s"], 248.565, places=2)
        self.assertEqual(r7["speedup_vs_fp16"], 1.0)
        r70 = self._row("70B", "fp16")
        self.assertAlmostEqual(r70["total_gb"], 137.956, places=2)
        self.assertEqual(r70["gpus"], 2)
        self.assertAlmostEqual(r70["tokens_per_s"], 48.5662, places=3)

    def test_int4_bits_per_param(self):
        self.assertEqual(self._row("7B", "int4_g128_sym")["bits_per_param"], 4.125)
        self.assertEqual(self._row("7B", "int4_g128_asym")["bits_per_param"], 4.25)
        self.assertEqual(self._row("7B", "int4_g64_asym")["bits_per_param"], 4.5)
        self.assertEqual(self._row("7B", "int3_g128_asym")["bits_per_param"], 3.25)

    def test_70b_int8_no_speedup_but_int4_does(self):
        int8 = self._row("70B", "int8_per_channel_sym")
        int8_g = self._row("70B", "int8_g128_sym")
        self.assertEqual(int8["gpus"], 1)
        self.assertAlmostEqual(int8["speedup_vs_fp16"], 1.0, delta=0.01)
        self.assertLess(int8_g["speedup_vs_fp16"], 1.0)
        int4 = self._row("70B", "int4_g128_sym")
        self.assertEqual(int4["gpus"], 1)
        self.assertAlmostEqual(int4["speedup_vs_fp16"], 1.94, delta=0.01)
        self.assertLess(int4["decode_ms"], int8["decode_ms"])

    def test_7b_speedups(self):
        self.assertAlmostEqual(self._row("7B", "int8_per_channel_sym")["speedup_vs_fp16"], 1.999, delta=0.005)
        self.assertAlmostEqual(self._row("7B", "int4_g128_sym")["speedup_vs_fp16"], 3.879, delta=0.005)
        self.assertAlmostEqual(self._row("7B", "int3_g128_asym")["speedup_vs_fp16"], 4.923, delta=0.005)

    def test_consistency_tokens_times_latency(self):
        for model in ("7B", "70B"):
            for row in self.models[model]["formats"]:  # type: ignore[index]
                self.assertAlmostEqual(row["tokens_per_s"] * row["decode_ms"], 1000.0, delta=0.5)
                fp16_ms = self._row(model, "fp16")["decode_ms"]
                self.assertAlmostEqual(row["decode_ms"] / fp16_ms, 1.0 / row["speedup_vs_fp16"], delta=0.01)

    def test_kv_equal_context_shrinks_with_quantization(self):
        fp16 = self._row("7B", "fp16")["kv_equal_context_tokens"]
        int4 = self._row("7B", "int4_g128_sym")["kv_equal_context_tokens"]
        self.assertAlmostEqual(fp16, 13477363712 / (512 * 1024), delta=1.0)
        self.assertAlmostEqual(int4 / fp16, 4.125 / 16.0, delta=0.01)
        self.assertGreater(fp16, int4)


class TestSavedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(RESULT_PATH):
            raise unittest.SkipTest("day18_results.json이 아직 없다 (python3 day18/experiment.py)")
        cls.data = exp.load_results(RESULT_PATH)

    def test_top_level_schema(self):
        self.assertEqual(
            set(self.data),
            {"meta", "weight_quant_error", "outlier_ptq", "gptq_compensation", "memory_bandwidth"},
        )
        self.assertEqual(self.data["meta"]["day"], 18)  # type: ignore[index]
        self.assertEqual(self.data["meta"]["date"], "2026-12-31")  # type: ignore[index]

    def test_weight_quant_error_schemes(self):
        wq = self.data["weight_quant_error"]  # type: ignore[index]
        self.assertEqual(len(wq["schemes"]), 20)
        for s in wq["schemes"]:
            self.assertIn(s["gran"], qp.GRANULARITIES)
            self.assertGreater(s["sqnr_db"], -10.0)
            self.assertLess(s["rel_error"], 2.0)
            expected_levels = (2 ** (s["bits"] - 1) - 1) * 2 + 1 if s["symmetric"] else 2 ** s["bits"]
            self.assertEqual(s["level_count"], expected_levels)
        cfg = wq["config"]
        self.assertEqual(cfg["rows"], 256)
        self.assertEqual(cfg["cols"], 512)
        self.assertEqual(len(cfg["outlier_positions"]), 8)

    def test_bits_sweep_monotonic(self):
        bits_sweep = self.data["weight_quant_error"]["bits_sweep"]  # type: ignore[index]
        self.assertEqual([r["bits"] for r in bits_sweep], [8, 6, 5, 4, 3, 2])
        for key in ("per_tensor", "per_channel", "g128", "g32"):
            values = [r[key] for r in bits_sweep]
            for a, b in zip(values, values[1:]):
                self.assertGreater(a, b)

    def test_group_sweep_and_ordering(self):
        wq = self.data["weight_quant_error"]  # type: ignore[index]
        group_sweep = wq["group_sweep"]
        self.assertEqual([r["group_size"] for r in group_sweep], list(exp.GROUP_SIZE_SWEEP))
        for key in ("sym", "asym"):
            values = [r[key] for r in group_sweep]
            for a, b in zip(values, values[1:]):
                self.assertGreater(a, b)
        schemes = wq["schemes"]
        sink = lambda bits, sym, gran, g=None: next(  # noqa: E731
            s for s in schemes
            if s["bits"] == bits and s["symmetric"] is sym and s["gran"] == gran and s["group_size"] == g
        )
        s4 = sink(4, True, "per_group", 128)
        s4c = sink(4, True, "per_channel", None)
        s4t = sink(4, True, "per_tensor", None)
        self.assertGreater(s4["sqnr_db"], s4c["sqnr_db"])
        self.assertGreater(s4c["sqnr_db"], s4t["sqnr_db"])
        # 비대칭이 그룹/채널에서는 대칭보다 좋고, 이상치가 있는 per_tensor에서는 크게 나쁘다
        a4 = sink(4, False, "per_group", 128)
        self.assertGreater(a4["sqnr_db"], s4["sqnr_db"])
        self.assertLess(sink(4, False, "per_tensor", None)["sqnr_db"], s4t["sqnr_db"])
        # INT8은 모두 INT4보다 좋다
        self.assertGreater(sink(8, True, "per_group", 128)["sqnr_db"], s4["sqnr_db"])
        # 이상치 배율이 커질수록 per_tensor의 SQNR이 떨어진 뒤(8배) 다시 오른다(에너지 가중치)
        outlier_sweep = wq["outlier_sweep"]
        d = {r["strength"]: r for r in outlier_sweep}
        self.assertGreater(d[1]["per_tensor"], d[8]["per_tensor"])
        self.assertLess(d[8]["per_tensor"], d[64]["per_tensor"])
        # g32는 모든 배율에서 per_tensor보다 좋다
        for r in outlier_sweep:
            self.assertGreater(r["g32"], r["per_tensor"])

    def test_outlier_ptq_schema(self):
        op = self.data["outlier_ptq"]  # type: ignore[index]
        names = {m["name"] for m in op["methods"]}
        for expected in (
            "w_only_int8_per_channel_sym",
            "w_only_int4_g128_sym",
            "w8a8_per_tensor_per_tensor",
            "w8a8_per_channel_per_token",
            "w8a8_smoothquant_pertensor",
            "w4a16_awq_g128_sym",
            "w4a16_awq_g128_asym",
        ):
            self.assertIn(expected, names)
        stats = op["activation_stats"]
        self.assertEqual(stats["channels_over_5x_median"], 6)
        self.assertGreater(stats["max_to_median_ratio"], 10.0)
        top = stats["top_channels"]
        self.assertEqual(len(top), 10)
        self.assertTrue(all(ch["is_outlier"] for ch in top[:6]))
        self.assertFalse(any(ch["is_outlier"] for ch in top[6:]))

    def test_outlier_method_ordering(self):
        op = self.data["outlier_ptq"]  # type: ignore[index]
        m = {x["name"]: x for x in op["methods"]}
        err = lambda name: m[name]["output_rel_error"]  # noqa: E731
        self.assertLess(err("w_only_int8_per_channel_sym"), err("w8a8_per_tensor_per_tensor"))
        self.assertLess(err("w8a8_per_channel_per_token"), err("w8a8_per_channel_per_tensor"))
        self.assertLess(err("w8a8_per_tensor_per_token"), err("w8a8_per_tensor_per_tensor"))
        self.assertLess(err("w8a8_smoothquant_pertensor"), err("w8a8_per_tensor_per_tensor"))
        self.assertLess(err("w8a8_smoothquant_perchannel_pertoken"), err("w8a8_per_channel_per_token"))
        self.assertLess(err("w4a16_awq_g128_sym"), err("w_only_int4_g128_sym"))
        self.assertLess(err("w4a16_awq_g128_asym"), err("w_only_int4_g128_asym"))
        self.assertLess(err("w4a16_awq_g128_asym"), err("w4a16_awq_g128_sym"))

    def test_smoothquant_and_awq_curves(self):
        op = self.data["outlier_ptq"]  # type: ignore[index]
        sq = op["smoothquant"]
        self.assertEqual(len(sq["alphas"]), 11)
        for key, curve in sq["curves"].items():
            self.assertEqual([r["alpha"] for r in curve], list(exp.ALPHAS))
            errs = [r["output_rel_error"] for r in curve]
            best = min(curve, key=lambda r: r["output_rel_error"])
            self.assertEqual(best["alpha"], sq["best"][key]["alpha"])
            self.assertEqual(sq["best"][key]["alpha"], 0.5)
            self.assertLess(best["output_rel_error"], errs[0])
            self.assertLess(best["output_rel_error"], errs[-1])
        awq = op["awq"]
        for key, curve in awq["curves"].items():
            errs = [r["output_rel_error"] for r in curve]
            self.assertEqual(awq["best"][key]["alpha"], 0.3)
            self.assertEqual(len(curve), 11)
            self.assertLess(errs[3], errs[0])
            self.assertLess(errs[3], errs[-1])
        self.assertAlmostEqual(awq["alpha0_sym_output_rel_error"], awq["curves"]["sym"][0]["output_rel_error"])

    def test_gptq_entries(self):
        gp = self.data["gptq_compensation"]  # type: ignore[index]
        entries = gp["entries"]
        self.assertEqual(len(entries), 15)
        for e in entries:
            self.assertIn(e["method"], ("rtn", "gptq"))
            self.assertGreater(e["output_rel_error"], 0.0)
            self.assertGreater(e["weight_rel_error"], 0.0)
            self.assertIn("output_sqnr_db", e)
        h = gp["hessian"]
        self.assertGreater(h["diag_max_to_min"], 10.0)
        self.assertEqual(h["damp"], 0.01)

    def test_gptq_beats_rtn_on_output_not_on_weight(self):
        entries = self.data["gptq_compensation"]["entries"]  # type: ignore[index]

        def find(method, bits, g, sym=False, damp=None, act=False):
            for e in entries:
                if (
                    e["method"] == method
                    and e["bits"] == bits
                    and e["group_size"] == g
                    and e["symmetric"] is sym
                    and e["act_order"] is act
                    and (damp is None or e["damp"] == damp)
                ):
                    return e
            raise AssertionError(f"항목 없음: {method} {bits} {g} {sym} {damp} {act}")

        for bits, g in ((4, None), (4, 32), (3, None), (3, 32)):
            rtn = find("rtn", bits, g)
            gptq = find("gptq", bits, g, damp=0.01)
            self.assertLess(gptq["output_rel_error"], rtn["output_rel_error"])
            self.assertGreater(gptq["output_sqnr_db"], rtn["output_sqnr_db"])
            self.assertGreater(gptq["weight_rel_error"], rtn["weight_rel_error"])
        # act_order는 per_channel에서 출력 오차를 조금 더 줄인다
        no_act = find("gptq", 4, None, damp=0.01, act=False)
        act = find("gptq", 4, None, damp=0.01, act=True)
        self.assertLess(act["output_rel_error"], no_act["output_rel_error"])
        # 대칭도 RTN보다 좋다
        self.assertLess(find("gptq", 4, 32, sym=True, damp=0.01)["output_rel_error"], find("rtn", 4, 32, sym=True)["output_rel_error"])
        # damp 스윕 항목 존재
        damps = [e["damp"] for e in entries if e["method"] == "gptq" and e["group_size"] == 32 and e["bits"] == 4 and e["symmetric"] is False and e["damp"] is not None]
        for d in (0.001, 0.01, 0.1):
            self.assertIn(d, damps)

    def test_memory_bandwidth_saved(self):
        mb = self.data["memory_bandwidth"]  # type: ignore[index]
        rows7 = mb["models"]["7B"]["formats"]
        rows70 = mb["models"]["70B"]["formats"]
        self.assertEqual(len(rows7), 7)
        self.assertEqual(len(rows70), 7)
        fp16 = rows7[0]
        self.assertAlmostEqual(fp16["decode_ms"], 4.02309, places=4)
        self.assertAlmostEqual(fp16["tokens_per_s"], 248.565, places=2)
        int8_70 = next(r for r in rows70 if r["name"] == "int8_per_channel_sym")
        self.assertEqual(int8_70["gpus"], 1)
        self.assertAlmostEqual(int8_70["speedup_vs_fp16"], 1.0, delta=0.01)
        int4_70 = next(r for r in rows70 if r["name"] == "int4_g128_sym")
        self.assertAlmostEqual(int4_70["speedup_vs_fp16"], 1.94, delta=0.01)

    def test_figures_exist(self):
        names = sorted(f for f in os.listdir(FIGURE_DIR) if f.endswith(".png"))
        self.assertEqual(names, ["day18_outlier_smooth_bandwidth.png", "day18_weight_quant_error.png"])
        for name in names:
            path = os.path.join(FIGURE_DIR, name)
            self.assertGreater(os.path.getsize(path), 50_000)
            with open(path, "rb") as fh:
                self.assertEqual(fh.read(8), b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
