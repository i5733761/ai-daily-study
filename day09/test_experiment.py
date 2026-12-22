"""Day 09 - 실험 도우미·세 실험 함수·저장 단위 테스트.

    python3 -m pytest day09 -q
    python3 -m unittest discover -s day09 -t . -v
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

    def test_round_keeps_significant_digits(self):
        self.assertAlmostEqual(exp._round(3.743e-5), 3.743e-5, places=12)
        self.assertAlmostEqual(exp._round(6.7e-7), 6.7e-7, places=14)
        self.assertAlmostEqual(exp._round(137.2841234), 137.284, places=10)
        self.assertEqual(exp._round(0.0), 0.0)
        self.assertIsNone(exp._round(float("nan")))
        self.assertIsNone(exp._round(float("inf")))

    def test_clean(self):
        cleaned = exp._clean(
            {
                "small": 1.23456789e-12,
                "float": 2.3456789,
                "int": 3,
                "bool": True,
                "text": "위치",
                "nan": float("nan"),
                "inf": [float("inf"), 1.23456789],
                "none": None,
            }
        )
        self.assertAlmostEqual(cleaned["small"], 1.23456789e-12, places=14)
        self.assertAlmostEqual(cleaned["float"], 2.34568, places=10)
        self.assertEqual(cleaned["int"], 3)
        self.assertIs(cleaned["bool"], True)
        self.assertEqual(cleaned["text"], "위치")
        self.assertIsNone(cleaned["nan"])
        self.assertIsNone(cleaned["inf"][0])
        self.assertAlmostEqual(cleaned["inf"][1], 1.23457, places=10)
        self.assertIsNone(cleaned["none"])

    def test_uniform_ce(self):
        # offset 2, length 4: i=2 → log 3, i=3 → log 4
        self.assertAlmostEqual(exp.uniform_ce(4, 2), (math.log(3) + math.log(4)) / 2.0, places=14)
        with self.assertRaises(ValueError):
            exp.uniform_ce(4, 0)
        with self.assertRaises(ValueError):
            exp.uniform_ce(4, 4)

    def test_save_results_roundtrip(self):
        payload = {
            "a": 1.23456789,
            "tiny": 5.6789e-14,
            "list": [1, 2.0, True, "x"],
            "nested": {"ok": float("nan"), "when": None},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "results.json")
            saved = exp.save_results(payload, path)
            self.assertEqual(saved, path)
            with open(path, encoding="utf-8") as fh:
                loaded = json.load(fh)
        self.assertAlmostEqual(loaded["a"], 1.23457, places=10)
        self.assertAlmostEqual(loaded["tiny"], 5.6789e-14, places=14)
        self.assertEqual(loaded["list"], [1, 2.0, True, "x"])
        self.assertIsNone(loaded["nested"]["ok"])
        self.assertIsNone(loaded["nested"]["when"])


class TestSinusoidalExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = exp.run_sinusoidal_experiment(
            d_model=8,
            base=10000.0,
            max_positions=24,
            dot_deltas=(1, 2, 5),
            uniqueness_positions=12,
            thresholds=(4, 16, 32),
        )

    def test_structure(self):
        self.assertIn("spectrum", self.result)
        self.assertIn("relative_dot_identity", self.result)
        self.assertIn("pairwise", self.result)
        self.assertEqual(self.result["config"]["d_model"], 8)

    def test_spectrum(self):
        spectrum = self.result["spectrum"]
        self.assertEqual(spectrum["pair_index"], [0, 1, 2, 3])
        self.assertAlmostEqual(spectrum["min_wavelength"], 2.0 * math.pi, places=12)
        self.assertAlmostEqual(spectrum["max_wavelength"], 2.0 * math.pi * 1000.0, places=6)
        self.assertEqual(len(spectrum["theta"]), 4)
        counts = spectrum["wavelength_counts_le"]
        # d=8: 파장 6.28, 62.83, 628.3, 6283 → ≤4:0, ≤16:1, ≤32:1
        self.assertEqual(counts["4"], 0)
        self.assertEqual(counts["16"], 1)
        self.assertEqual(counts["32"], 1)
        self.assertEqual(spectrum["pair_indices_le"]["16"], [0])

    def test_relative_dot_identity_rows(self):
        rows = self.result["relative_dot_identity"]
        self.assertEqual([row["delta"] for row in rows], [1, 2, 5])
        for row in rows:
            self.assertLess(row["max_abs_error"], 1e-10)
            self.assertAlmostEqual(row["theory_dot"], exp.sinusoidal_dot(8, row["delta"]), places=12)
            self.assertAlmostEqual(row["measured_first"], row["theory_dot"], places=10)
            self.assertEqual(row["positions_checked"], 24 - row["delta"])

    def test_pairwise(self):
        pairwise = self.result["pairwise"]
        self.assertEqual(pairwise["positions_checked"], 12)
        self.assertAlmostEqual(pairwise["position_norm"], 2.0, places=12)
        self.assertLess(pairwise["max_cosine_between_distinct"], 1.0)
        self.assertGreater(pairwise["max_cosine_between_distinct"], 0.0)
        self.assertEqual(pairwise["max_cosine_delta"], pairwise["max_cosine_pair"][1] - pairwise["max_cosine_pair"][0])
        self.assertGreater(pairwise["max_cosine_delta"], 0)
        self.assertGreater(pairwise["min_euclidean_distance"], 0.0)
        # 같은 수치를 직접 다시 계산해 대조한다
        pe = exp.sinusoidal_encoding(12, 8)
        norms = [math.sqrt(exp._dot(row, row)) for row in pe]
        max_cos = max(
            exp._dot(pe[i], pe[j]) / (norms[i] * norms[j])
            for i in range(12) for j in range(i + 1, 12)
        )
        min_dist = min(
            math.sqrt(sum((a - b) ** 2 for a, b in zip(pe[i], pe[j])))
            for i in range(12) for j in range(i + 1, 12)
        )
        self.assertAlmostEqual(pairwise["max_cosine_between_distinct"], max_cos, places=10)
        self.assertAlmostEqual(pairwise["min_euclidean_distance"], min_dist, places=10)


class TestRopeExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = exp.run_rope_experiment(
            d_model=8,
            base=10000.0,
            seed=11,
            samples=4,
            formula_trials=4,
            shift_delta=2,
            shift_positions=(0, 5, 20),
            decay_bases=(500.0, 10000.0),
            decay_deltas=(0, 1, 4, 8),
            decay_q_count=4,
        )

    def test_norm_and_inverse(self):
        item = self.result["norm_and_inverse"]
        self.assertEqual(item["samples"], 4)
        self.assertLess(item["max_squared_norm_error"], 1e-10)
        self.assertLess(item["max_inverse_component_error"], 1e-12)

    def test_formula_equivalence(self):
        item = self.result["formula_equivalence"]
        self.assertEqual(item["trials"], 4)
        self.assertLess(item["max_abs_error"], 1e-9)
        example = item["example"]
        self.assertAlmostEqual(example["direct_dot"], example["closed_form"], places=10)
        self.assertEqual(example["delta"], example["pos_q"] - example["pos_k"])

    def test_shift_invariance(self):
        item = self.result["shift_invariance"]
        self.assertEqual(item["delta"], 2)
        self.assertEqual(len(item["rows"]), 3)
        self.assertLess(item["rope_range"], 1e-9)
        self.assertLess(item["sinusoidal_pe_dot_range"], 1e-9)
        self.assertGreater(item["additive_range"], 1e-6)
        for row in item["rows"]:
            self.assertEqual(row["pos_q"] - row["pos_k"], 2)
            self.assertAlmostEqual(row["rope_score"], item["closed_form_score"], places=10)

    def test_long_term_decay(self):
        decay = self.result["long_term_decay"]
        self.assertEqual(sorted(decay.keys()), ["base_10000", "base_500"])
        for series in decay.values():
            self.assertEqual(series["deltas"], [0, 1, 4, 8])
            self.assertEqual(series["theory_similarity"][0], 1.0)
            self.assertLess(series["identity_max_abs_error"], 1e-9)
            self.assertLess(series["max_abs_theory_vs_measured"], 0.5)
        self.assertIn("1", decay["base_10000"]["similarity_at"])
        # 델타가 커지면 base=500 쪽이 더 빨리 식는다
        self.assertLess(
            decay["base_500"]["theory_similarity"][-1],
            decay["base_10000"]["theory_similarity"][-1],
        )

    def test_sinusoidal_vs_rope_kernel(self):
        item = self.result["sinusoidal_vs_rope_kernel"]
        self.assertLess(item["max_abs_error_analytic"], 1e-14)
        self.assertLess(item["max_abs_error_measured_vs_theory"], 1e-9)
        self.assertEqual(len(item["theory_similarity"]), 4)


class TestOffsetAttentionExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = exp.run_offset_attention_experiment(
            d_model=4,
            train_length=5,
            offset=2,
            eval_lengths=(5, 10),
            seeds=(0,),
            steps=20,
            learning_rate=0.05,
            eval_every=10,
            kernel_seed=0,
            kernel_schemes=("sinusoidal", "rope"),
        )

    def test_config_and_uniform_reference(self):
        config = self.result["config"]
        self.assertEqual(config["d_model"], 4)
        self.assertEqual(config["train_length"], 5)
        self.assertEqual(config["offset"], 2)
        self.assertEqual(config["eval_lengths"], [5, 10])
        ref = config["uniform_ce_reference"]
        self.assertAlmostEqual(ref["5"], exp.uniform_ce(5, 2), places=12)
        self.assertAlmostEqual(ref["10"], exp.uniform_ce(10, 2), places=12)

    def test_all_schemes_present(self):
        schemes = self.result["schemes"]
        self.assertEqual(list(schemes.keys()), list(exp.SCHEMES))
        for scheme, info in schemes.items():
            self.assertIn("label", info)
            self.assertIn("parameter_count", info)
            self.assertIn("history", info)
            self.assertIn("eval", info)
            self.assertEqual(info["extrapolation_supported"], scheme != "learned_absolute")

    def test_history_curve_lengths(self):
        for scheme, info in self.result["schemes"].items():
            history = info["history"]
            self.assertEqual(history["steps"], [0, 10, 20])
            for key in ("ce_mean", "ce_std", "accuracy_mean", "accuracy_std", "mean_target_weight_mean"):
                self.assertEqual(len(history[key]), 3, f"{scheme}:{key}")

    def test_learned_absolute_has_only_training_length(self):
        info = self.result["schemes"]["learned_absolute"]
        self.assertEqual(list(info["eval"].keys()), ["5"])
        entry = info["eval"]["5"]
        self.assertEqual(len(entry["seeds"]), 1)
        self.assertIn("ce_mean", entry)

    def test_other_schemes_have_both_lengths(self):
        for scheme in ("none", "sinusoidal", "sinusoidal_block", "rope"):
            info = self.result["schemes"][scheme]
            self.assertEqual(list(info["eval"].keys()), ["5", "10"], scheme)
            for entry in info["eval"].values():
                self.assertGreaterEqual(entry["accuracy_mean"], 0.0)
                self.assertLessEqual(entry["accuracy_mean"], 1.0)
                self.assertGreaterEqual(entry["ce_mean"], 0.0)

    def test_none_accuracy_matches_uniform(self):
        # 길이 5, offset 2 → 정답 위치는 i=2,3,4. 균일 attention에서 argmax는 첫 키(0) 하나뿐
        entry = self.result["schemes"]["none"]["eval"]["5"]
        self.assertAlmostEqual(entry["accuracy_mean"], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(entry["ce_mean"], exp.uniform_ce(5, 2), places=12)

    def test_kernel_diagnostic(self):
        diagnostic = self.result["kernel_diagnostic"]
        self.assertEqual(diagnostic["seed"], 0)
        self.assertEqual(diagnostic["length"], 10)
        self.assertEqual(diagnostic["offset"], 2)
        self.assertEqual(sorted(diagnostic["schemes"].keys()), ["rope", "sinusoidal"])
        for scheme, item in diagnostic["schemes"].items():
            self.assertEqual(len(item["kernel"]), 10)
            self.assertEqual(len(item["accuracy_by_position"]), 8)
            self.assertIn("accuracy", item)
            self.assertIn("ce", item)
        # RoPE는 이동 불변, 랜덤 초기 sinusoidal은 흔들림
        rope_spread = max(row["spread"] for row in diagnostic["schemes"]["rope"]["kernel"])
        self.assertLess(rope_spread, 1e-9)

    def test_result_is_json_serializable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "r.json")
            exp.save_results({"offset_attention_experiment": self.result}, path)
            with open(path, encoding="utf-8") as fh:
                loaded = json.load(fh)
        self.assertIn("offset_attention_experiment", loaded)
        self.assertEqual(sorted(loaded["offset_attention_experiment"]["schemes"].keys()), sorted(exp.SCHEMES))


if __name__ == "__main__":
    unittest.main()
