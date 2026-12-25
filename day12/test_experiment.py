"""Day 12 - 실험 도우미 · 거절 샘플링/수락률 실험 · 학습·측정 도우미 · 저장 JSON 테스트.

    python3 -m pytest day12 -q
    python3 -m unittest discover -s day12 -t . -v
"""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import unittest

from day07.decoder import MiniGPT

try:  # 패키지로 import 될 때
    from . import engine as eng
    from . import experiment as exp
    from . import specdec as sd
except ImportError:  # 폴더 안에서 단독 실행될 때
    import engine as eng  # type: ignore[no-redef]
    import experiment as exp  # type: ignore[no-redef]
    import specdec as sd  # type: ignore[no-redef]


class TestHelpers(unittest.TestCase):
    def test_mean_std_median(self):
        self.assertEqual(exp.mean([1.0, 2.0, 3.0]), 2.0)
        self.assertAlmostEqual(exp.std([1.0, 2.0, 3.0]), math.sqrt(2.0 / 3.0), places=15)
        self.assertEqual(exp.std([5.0, 5.0]), 0.0)
        self.assertEqual(exp.median([3.0, 1.0, 2.0]), 2.0)
        self.assertEqual(exp.median([4.0, 1.0, 3.0, 2.0]), 2.5)
        for func in (exp.mean, exp.std, exp.median):
            with self.assertRaises(ValueError):
                func([])

    def test_round_and_clean(self):
        self.assertAlmostEqual(exp._round(3.743e-5), 3.743e-5, places=12)
        self.assertEqual(exp._round(0.0), 0.0)
        self.assertEqual(exp._round(7), 7)
        self.assertIs(exp._round(True), True)
        self.assertIsNone(exp._round(float("nan")))
        self.assertIsNone(exp._round(float("inf")))
        cleaned = exp._clean({
            "small": 1.23456789e-12,
            "float": 2.3456789,
            "int": 3,
            "bool": False,
            "text": "draft",
            "nan": float("nan"),
            "list": [1.23456789, None],
            "tuple": (0.5, 1.5),
        })
        self.assertAlmostEqual(cleaned["small"], 1.23456789e-12, places=14)
        self.assertEqual(cleaned["int"], 3)
        self.assertIs(cleaned["bool"], False)
        self.assertIsNone(cleaned["nan"])
        self.assertEqual(cleaned["text"], "draft")
        self.assertIsInstance(cleaned["tuple"], list)

    def test_save_results_roundtrip(self):
        payload = {"a": 1, "b": [0.1, 0.2], "bad": float("nan"), "nested": {"x": (1, 2)}}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "results.json")
            saved = exp.save_results(payload, path)
            self.assertEqual(saved, path)
            with open(path, encoding="utf-8") as fh:
                loaded = json.load(fh)
            self.assertEqual(loaded["a"], 1)
            self.assertEqual(loaded["b"], [0.1, 0.2])
            self.assertIsNone(loaded["bad"])
            self.assertEqual(loaded["nested"]["x"], [1, 2])

    def test_softmax_helper(self):
        probs = exp._softmax([0.0, 0.0])
        self.assertEqual(probs, [0.5, 0.5])
        self.assertAlmostEqual(sum(exp._softmax([1.0, 2.0, 3.0])), 1.0, places=15)


class TestRejectionExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = exp.run_rejection_experiment()

    def test_exact_identity(self):
        identity = self.result["exact_identity"]
        self.assertEqual(identity["trials"], len(exp.EXACT_VOCABS) * len(exp.EXACT_SIGMAS) * exp.EXACT_TRIALS)
        self.assertLess(identity["max_abs_output_distribution_error"], 1e-12)
        self.assertLess(identity["max_abs_acceptance_vs_one_minus_tv"], 1e-12)
        self.assertEqual(len(identity["rows"]), len(exp.EXACT_VOCABS) * len(exp.EXACT_SIGMAS))
        for row in identity["rows"]:
            self.assertGreater(row["mean_acceptance"], 0.0)
            self.assertLessEqual(row["mean_acceptance"], 1.0)

    def test_example_pair_structure(self):
        example = self.result["example"]
        self.assertAlmostEqual(sum(example["p"]), 1.0, places=12)
        self.assertAlmostEqual(sum(example["exact_output_distribution"]), 1.0, places=12)
        self.assertLess(example["exact_output_max_abs_error_vs_p"], 1e-12)
        self.assertAlmostEqual(example["acceptance_probability"], example["one_minus_tv"], places=12)
        self.assertAlmostEqual(
            example["acceptance_probability"] + example["total_variation"], 1.0, places=12
        )
        self.assertAlmostEqual(example["acceptance_probability"], 0.722433, places=5)

    def test_monte_carlo_losslessness(self):
        mc = self.result["monte_carlo"]
        self.assertEqual(mc["samples"], exp.MC_SAMPLES)
        self.assertAlmostEqual(mc["empirical_acceptance"], mc["theory_acceptance"], delta=0.01)
        # 출력 분포는 p와 표본 잡음 수준으로 같고, 수락된 토큰만 모으면 p와 달라진다
        self.assertLess(mc["tv_output_vs_p"], 0.01)
        self.assertGreater(mc["tv_accepted_only_vs_p"], 0.1)
        self.assertAlmostEqual(sum(mc["empirical_output"]), 1.0, places=10)
        self.assertAlmostEqual(sum(mc["empirical_accepted_only"]), 1.0, places=10)


class TestAcceptanceExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = exp.run_acceptance_experiment()

    def test_sigma_rows(self):
        rows = self.result["sigma_rows"]
        self.assertEqual([row["sigma"] for row in rows], list(exp.QUALITY_SIGMAS))
        self.assertAlmostEqual(rows[0]["acceptance_mean"], 1.0, places=12)
        self.assertEqual(rows[0]["tv_mean"], 0.0)
        # 잡음이 커질수록 수락률이 내려간다
        acceptances = [row["acceptance_mean"] for row in rows]
        self.assertEqual(acceptances, sorted(acceptances, reverse=True))
        for row in rows:
            self.assertAlmostEqual(row["acceptance_mean"] + row["tv_mean"], 1.0, places=12)
            self.assertLessEqual(row["acceptance_mean"], 1.0)
            self.assertGreaterEqual(row["acceptance_min"], row["acceptance_min"])
        # Pinsker 하한은 수락률 아래(또는 같다)에 있다: a = 1 - TV >= 1 - sqrt(KL/2)
        for row in rows:
            self.assertLessEqual(row["pinsker_lower_bound_mean"], row["acceptance_mean"] + 1e-12)

    def test_identity_error(self):
        self.assertLess(self.result["max_abs_identity_error"], 1e-12)

    def test_temperature_rows(self):
        rows = self.result["temperature_rows"]
        self.assertEqual([row["draft_temperature"] for row in rows], list(exp.QUALITY_DRAFT_TEMPERATURES))
        by_temp = {row["draft_temperature"]: row for row in rows}
        # draft 온도가 target과 같을 때(1.0) 수락률 1
        self.assertAlmostEqual(by_temp[1.0]["acceptance_mean"], 1.0, places=12)
        self.assertEqual(by_temp[1.0]["kl_mean"], 0.0)
        # 1.0에서 멀어질수록 수락률이 대체로 낮다
        self.assertLess(by_temp[0.5]["acceptance_mean"], 1.0)
        self.assertLess(by_temp[2.0]["acceptance_mean"], 1.0)

    def test_speed_rows_and_curves(self):
        rows = self.result["speed_rows"]
        self.assertEqual([row["accept_prob"] for row in rows], list(exp.SPEED_ACCEPT_GRID))
        for row in rows:
            self.assertAlmostEqual(
                row["breakeven_r_gamma4"], (sd.expected_tokens(row["accept_prob"], 4) - 1.0) / 4.0, places=12
            )
            for r in exp.SPEED_RATIO_GRID:
                cell = row[f"r={r}"]
                self.assertGreaterEqual(cell["optimal_gamma"], 1)
                self.assertLessEqual(cell["optimal_gamma"], exp.SPEED_GAMMA_MAX)
                self.assertGreater(cell["speedup"], 0.0)
        curves = self.result["curves"]
        self.assertEqual(len(curves), 9)
        for curve in curves:
            self.assertEqual(curve["gammas"], list(exp.SPEED_CURVE_GAMMAS))
            self.assertEqual(len(curve["speedup"]), len(exp.SPEED_CURVE_GAMMAS))
            # 수락률이 높을수록 같은 γ에서 속도비가 높다
        by_key = {(c["accept_prob"], c["draft_cost_ratio"]): c for c in curves}
        for r in (0.1, 0.3, 1.0):
            self.assertGreater(
                by_key[(0.9, r)]["speedup"][4], by_key[(0.6, r)]["speedup"][4]
            )


class TestTrainingHelpers(unittest.TestCase):
    def _grammar(self):
        return [seq[:6] for seq in exp.build_grammar(exp.VOCAB_SIZE, exp.GRAMMAR_LEN)[:2]]

    def test_train_language_model_hard_labels(self):
        grammar = self._grammar()
        cfg = {"d_model": 4, "num_heads": 2, "d_ff": 8, "depth": 1}
        model = exp.train_language_model(cfg, seed=0, steps=2, learning_rate=0.05, grammar=grammar, batch=2)
        self.assertIsInstance(model, MiniGPT)
        self.assertEqual(model.vocab_size, exp.VOCAB_SIZE)
        self.assertGreater(model.num_parameters(), 0)
        logits = model.forward(grammar[0][:-1])
        self.assertEqual(len(logits), len(grammar[0]) - 1)
        self.assertEqual(len(logits[0]), exp.VOCAB_SIZE)

    def test_train_language_model_distillation(self):
        grammar = self._grammar()
        cfg = {"d_model": 4, "num_heads": 2, "d_ff": 8, "depth": 1}
        target = exp.train_language_model(cfg, seed=0, steps=1, learning_rate=0.05, grammar=grammar, batch=2)
        student = exp.train_language_model(
            cfg, seed=1, steps=2, learning_rate=0.05, grammar=grammar, batch=2, target=target
        )
        self.assertIsInstance(student, MiniGPT)
        # 증류는 target 확률에 가까워지는 방향으로 움직인다(2스텝이라도 loss 감소 확인)
        def kl_to_target(model):
            total = 0.0
            for seq in grammar:
                target_probs = [exp._softmax(row) for row in target.forward(seq[:-1])]
                student_probs = [exp._softmax(row) for row in model.forward(seq[:-1])]
                total += sum(sd.kl_divergence(p, q) for p, q in zip(target_probs, student_probs))
            return total
        before = MiniGPT(exp.VOCAB_SIZE, 4, 2, 8, 1, activation="gelu", seed=1)
        self.assertLess(kl_to_target(student), kl_to_target(before))

    def test_benchmark_step_ms(self):
        model = MiniGPT(exp.VOCAB_SIZE, 4, 2, 8, 1, activation="gelu", seed=0)
        ms = exp.benchmark_step_ms(model, repeats=1, steps=3, context_len=2)
        self.assertGreater(ms, 0.0)
        self.assertTrue(math.isfinite(ms))
        # 기본값으로도 동작(작은 모델이라 금방 끝난다)
        ms2 = exp.benchmark_step_ms(model, repeats=2, steps=4, context_len=4)
        self.assertGreater(ms2, 0.0)

    def test_merge_stats_and_summary(self):
        stats = eng.GenerationStats()
        outcome = eng.StepOutcome(emitted=[1, 2, 3], num_accepted=2, gamma=3,
                                  draft_tokens=[1, 2, 4], accepted_flags=[True, True, False])
        stats.add(outcome)
        total = eng.GenerationStats()
        exp._merge_stats(total, stats)
        exp._merge_stats(total, stats)
        self.assertEqual(total.iterations, 2)
        self.assertEqual(total.emitted, 6)
        self.assertEqual(total.drafted, 6)
        self.assertEqual(total.accepted, 4)
        self.assertEqual(total.per_position_accepted, [2, 2, 0])
        self.assertEqual(total.per_position_drafted, [2, 2, 2])
        row = exp._stats_summary(total, 0.4)
        self.assertAlmostEqual(row["acceptance_rate"], 4 / 6, places=15)
        self.assertAlmostEqual(row["tokens_per_iteration"], 3.0, places=15)
        self.assertEqual(row["expected_tokens_uniform_formula"], sd.expected_tokens(4 / 6, 3))
        # 자리별 수락률 곱: 1 + 1 + 1*1 + 1*1*0 = 3.0
        self.assertAlmostEqual(row["expected_tokens_positional_product"], 3.0, places=12)
        self.assertAlmostEqual(row["position_acceptance"][0], 1.0, places=15)
        self.assertAlmostEqual(row["position_acceptance"][2], 0.0, places=15)
        # 순차 target 스텝: (γ + 유지보수 1) * iterations / emitted = (3+1)*2/6
        self.assertAlmostEqual(row["target_steps_per_token_sequential"], 8 / 6, places=15)
        self.assertAlmostEqual(row["target_verification_calls_per_token"], 2 / 6, places=15)
        self.assertAlmostEqual(row["speedup_latency_model"], 3.0 / (1.0 + 3 * 0.4), places=15)


class TestSweepHelpers(unittest.TestCase):
    def setUp(self):
        self.grammar = [seq[:6] for seq in exp.build_grammar(exp.VOCAB_SIZE, exp.GRAMMAR_LEN)[:2]]
        self.target = MiniGPT(exp.VOCAB_SIZE, 4, 2, 8, 1, activation="gelu", seed=0)
        self.draft = MiniGPT(exp.VOCAB_SIZE, 4, 2, 8, 1, activation="gelu", seed=1)

    def test_gamma_sweep_small(self):
        stats, elapsed = exp._run_gamma_sweep(
            self.target, self.draft, self.grammar, gamma=2, seeds=(0,), horizon=3
        )
        self.assertGreaterEqual(stats.emitted, 2 * 3)
        self.assertEqual(stats.drafted, stats.iterations * 2)
        self.assertEqual(stats.emitted, stats.accepted + stats.iterations)
        self.assertEqual(len(stats.per_position_drafted), 2)
        self.assertGreaterEqual(elapsed, 0.0)

    def test_baseline_sweep_small(self):
        tokens, elapsed = exp._run_baseline_sweep(self.target, self.grammar, seeds=(0,), horizon=3)
        self.assertEqual(tokens, 2 * 3)
        self.assertGreaterEqual(elapsed, 0.0)

    def test_gamma_sweep_greedy_check_small(self):
        # 작은 모델에서도 탐욕 검증은 target 탐욕 디코딩과 같아야 한다
        prompt = list(self.grammar[0][:2])
        reference = eng.greedy_generate(self.target, prompt, 4)
        speculative, _ = eng.speculative_generate(
            self.target, self.draft, prompt, 4, 2, random.Random(0), mode="greedy"
        )
        self.assertEqual(speculative, reference)


class TestSavedResults(unittest.TestCase):
    """커밋된 day12/results/day12_results.json의 구조와 수치 정합성."""

    @classmethod
    def setUpClass(cls):
        if not os.path.exists(exp.RESULT_PATH):
            raise unittest.SkipTest("day12_results.json이 아직 생성되지 않았습니다")
        with open(exp.RESULT_PATH, encoding="utf-8") as fh:
            cls.data = json.load(fh)

    def test_top_level_keys(self):
        for key in ("title", "rejection_experiment", "acceptance_experiment", "specdec_experiment", "elapsed_seconds"):
            self.assertIn(key, self.data)
        self.assertGreater(self.data["elapsed_seconds"], 0.0)

    def test_rejection_section(self):
        rej = self.data["rejection_experiment"]
        self.assertLess(rej["exact_identity"]["max_abs_output_distribution_error"], 1e-12)
        self.assertLess(rej["monte_carlo"]["tv_output_vs_p"], 0.01)
        self.assertGreater(rej["monte_carlo"]["tv_accepted_only_vs_p"], 0.1)

    def test_acceptance_section(self):
        acc = self.data["acceptance_experiment"]
        self.assertEqual(len(acc["sigma_rows"]), len(exp.QUALITY_SIGMAS))
        self.assertLess(acc["max_abs_identity_error"], 1e-12)
        self.assertEqual(len(acc["curves"]), 9)

    def test_specdec_section(self):
        spec = self.data["specdec_experiment"]
        info = spec["model_info"]
        self.assertEqual(info["target"]["num_parameters"], 1352)
        self.assertEqual(info["draft"]["num_parameters"], 324)
        self.assertGreater(info["target"]["eval"]["accuracy_deterministic"], 0.99)
        # 탐욕 검증 전부 일치
        for check in spec["greedy_verification"]:
            self.assertTrue(check["all_match"], check)
            self.assertEqual(check["exact_matches"], check["prompts"])
        # 무손실성
        loss = spec["losslessness"]
        self.assertEqual(loss["samples"], exp.LOSSLESS_N)
        self.assertLess(loss["tv_speculative_vs_p0"], 0.03)
        self.assertAlmostEqual(sum(loss["target_p0"]), 1.0, places=6)
        # γ 격자
        gammas = [row["gamma"] for row in spec["gamma_sweep"]]
        self.assertEqual(gammas, list(exp.GAMMA_GRID))
        for row in spec["gamma_sweep"]:
            self.assertGreater(row["acceptance_rate"], 0.0)
            self.assertLess(row["acceptance_rate"], 1.0)
            self.assertGreaterEqual(row["tokens_per_iteration"], 1.0)
            self.assertLessEqual(row["tokens_per_iteration"], row["gamma"] + 1.000001)
            # 계산량(위치 수)은 기준선 아래로 내려가지 않는다
            self.assertGreaterEqual(row["target_steps_per_token_sequential"], 1.0)
            self.assertLess(row["wall_speedup_sequential"], 1.0)  # 순수 Python 순차 구현
        # 온도 격자
        self.assertEqual([row["temperature"] for row in spec["temperature_sweep"]], list(exp.TEMPERATURE_GRID))
        # draft 비교
        names = [row["name"] for row in spec["draft_comparison"]]
        self.assertEqual(names, ["distilled_small", "untrained_small", "target_as_draft"])
        by_name = {row["name"]: row for row in spec["draft_comparison"]}
        self.assertEqual(by_name["target_as_draft"]["acceptance_rate"], 1.0)
        self.assertAlmostEqual(by_name["target_as_draft"]["speedup_latency_model"], 1.0, places=6)
        self.assertLess(by_name["untrained_small"]["acceptance_rate"], 0.2)
        self.assertGreater(by_name["distilled_small"]["acceptance_rate"], 0.5)
        # 측정 최적 γ
        best = spec["best_gamma_from_measured"]
        self.assertIn(best["gamma"], exp.GAMMA_GRID)
        self.assertGreater(best["speedup_latency_model"], 1.0)


if __name__ == "__main__":
    unittest.main()
