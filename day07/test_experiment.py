"""Day 07 - 실험 도우미·문법 데이터·학습·KV Cache·샘플링·저장 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day07 -q
    python3 -m unittest discover -s day07 -t . -v

검증하는 것
    1) mean/std/median, _clean(작은 값 보존, NaN -> null)
    2) 교대 증분 문법: rule_sequence, build_grammar(16개 고유), continue_sequence, 이론 상한
    3) attention_score_count 공식 (causal n(n+1)/2, 캐시 스텝 n)
    4) evaluate_grammar / train_model(작은 steps)의 기록 구조와 값 범위
    5) run_kv_cache_experiment(작은 설정): 토치 일치, logits 차이 1e-10 이하, 누적 점수·캐시 크기
    6) analyze_logits의 temperature·top-k·top-p 곡선 성질
    7) sample_sequences: 지표 범위, 탐욕은 고유 시퀀스 1개, 시드 재현성
    8) save_results JSON 라운드트립과 _clean
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

try:  # 패키지로 import 될 때
    from . import decoder as dec
    from . import experiment as exp
    from . import sampling as smp
except ImportError:  # 폴더 안에서 단독 실행될 때
    import decoder as dec  # type: ignore[no-redef]
    import experiment as exp  # type: ignore[no-redef]
    import sampling as smp  # type: ignore[no-redef]


class TestHelpers(unittest.TestCase):
    def test_mean_std_median(self):
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(exp.mean(values), 2.5)
        self.assertAlmostEqual(exp.std(values), math.sqrt(1.25))
        self.assertAlmostEqual(exp.median(values), 2.5)
        self.assertAlmostEqual(exp.median([3.0, 1.0, 2.0]), 2.0)
        with self.assertRaises(ValueError):
            exp.mean([])
        with self.assertRaises(ValueError):
            exp.std([])
        with self.assertRaises(ValueError):
            exp.median([])

    def test_clean_and_round(self):
        cleaned = exp._clean(
            {
                "small": 3.743e-5,
                "tiny": 6.7e-7,
                "big": 137.2841234,
                "nan": float("nan"),
                "inf": [float("inf"), 1.23456789],
                "int": 3,
                "bool": True,
                "zero": 0.0,
                "text": "ok",
            }
        )
        self.assertAlmostEqual(cleaned["small"], 3.743e-5, places=10)
        self.assertAlmostEqual(cleaned["tiny"], 6.7e-7, places=13)
        self.assertAlmostEqual(cleaned["big"], 137.284, places=6)
        self.assertIsNone(cleaned["nan"])
        self.assertIsNone(cleaned["inf"][0])
        self.assertAlmostEqual(cleaned["inf"][1], 1.23457, places=6)
        self.assertEqual(cleaned["int"], 3)
        self.assertIs(cleaned["bool"], True)
        self.assertEqual(cleaned["zero"], 0.0)
        self.assertEqual(cleaned["text"], "ok")


class TestGrammar(unittest.TestCase):
    def test_rule_sequence(self):
        self.assertEqual(exp.rule_sequence(0, 1), [0, 1, 3, 4, 6, 7, 1, 2])
        self.assertEqual(exp.rule_sequence(0, 2), [0, 2, 3, 5, 6, 0, 1, 3])
        self.assertEqual(len(exp.rule_sequence(7, 1)), exp.SEQ_LEN)
        # 증분은 1, 2, 1, 2 ... 교대
        seq = exp.rule_sequence(4, 1)
        diffs = [(seq[i + 1] - seq[i]) % exp.VOCAB_SIZE for i in range(len(seq) - 1)]
        self.assertEqual(diffs, [1, 2, 1, 2, 1, 2, 1])
        seq2 = exp.rule_sequence(4, 2)
        diffs2 = [(seq2[i + 1] - seq2[i]) % exp.VOCAB_SIZE for i in range(len(seq2) - 1)]
        self.assertEqual(diffs2, [2, 1, 2, 1, 2, 1, 2])
        for bad in (dict(start=8, first_increment=1), dict(start=-1, first_increment=1),
                    dict(start=0, first_increment=3), dict(start=0, first_increment=0),
                    dict(start=True, first_increment=1), dict(start=0, first_increment=1, length=1)):
            with self.assertRaises(ValueError):
                exp.rule_sequence(**bad)  # type: ignore[arg-type]

    def test_build_grammar(self):
        grammar = exp.build_grammar()
        self.assertEqual(len(grammar), 16)
        self.assertEqual(len({tuple(seq) for seq in grammar}), 16)
        for seq in grammar:
            self.assertEqual(len(seq), exp.SEQ_LEN)
            self.assertTrue(all(0 <= token < exp.VOCAB_SIZE for token in seq))
        # 같은 시작 토큰의 두 시퀀스는 첫 전이가 다르고, 두 번째 전이 뒤(인덱스 2)에서 다시 만난다
        pair = [seq for seq in grammar if seq[0] == 0]
        self.assertEqual(len(pair), 2)
        self.assertNotEqual(pair[0][1], pair[1][1])
        self.assertEqual(pair[0][2], pair[1][2])

    def test_continue_sequence(self):
        for start in range(exp.VOCAB_SIZE):
            for inc in (1, 2):
                seq = exp.rule_sequence(start, inc)
                self.assertEqual(exp.continue_sequence(seq[:2], exp.SEQ_LEN - 2), seq[2:])
                self.assertEqual(exp.continue_sequence(seq[:5], 3), seq[5:])
        self.assertEqual(exp.continue_sequence([0, 1], 6), [3, 4, 6, 7, 1, 2])
        with self.assertRaises(ValueError):
            exp.continue_sequence([0], 3)
        with self.assertRaises(ValueError):
            exp.continue_sequence([0, 0], 3)  # 증분 0은 문법 밖
        with self.assertRaises(ValueError):
            exp.continue_sequence([0, 1], 0)

    def test_grammar_ceiling(self):
        ceiling = exp.grammar_ceiling(exp.build_grammar())
        self.assertAlmostEqual(ceiling["accuracy_ceiling"], 104.0 / 112.0, places=12)
        self.assertAlmostEqual(ceiling["loss_floor"], math.log(2.0) / 7.0, places=12)

    def test_attention_score_count(self):
        self.assertEqual(exp.attention_score_count(2, 2, 4, causal=True), 2 * 2 * 10)
        self.assertEqual(exp.attention_score_count(2, 2, 1, 4, causal=False), 2 * 2 * 4)
        self.assertEqual(exp.attention_score_count(1, 3, 5, 5, causal=True), 3 * 15)


class TestEvaluationAndTraining(unittest.TestCase):
    def test_evaluate_grammar_untrained(self):
        model = dec.MiniGPT(5, 4, 2, 8, 1, seed=0)
        grammar = [
            [0, 1, 0, 1, 0, 1, 0, 1],
            [1, 0, 1, 0, 1, 0, 1, 0],
        ]
        result = exp.evaluate_grammar(model, grammar)
        self.assertEqual(len(result["per_position_accuracy"]), 7)
        self.assertTrue(0.0 <= result["accuracy_all"] <= 1.0)
        self.assertTrue(0.0 <= result["accuracy_deterministic"] <= 1.0)
        self.assertTrue(0.0 <= result["exact_match_prompt"] <= 1.0)
        self.assertTrue(math.isfinite(result["loss"]))
        self.assertGreater(result["loss"], 0.0)
        self.assertGreater(result["position0_nll"], 0.0)

    def test_train_model_small(self):
        model, history = exp.train_model(0, steps=3, batch_size=2, eval_every=2)
        self.assertEqual(model.num_parameters(), 1352)
        self.assertEqual(history["record_steps"], [0, 2, 3])
        self.assertEqual(len(history["train_loss"]), 3)
        self.assertEqual(len(history["eval_loss"]), 3)
        self.assertEqual(len(history["eval_accuracy_all"]), 3)
        self.assertEqual(len(history["eval_accuracy_deterministic"]), 3)
        self.assertEqual(len(history["eval_exact_match"]), 3)
        self.assertTrue(all(math.isfinite(v) and v > 0 for v in history["eval_loss"]))
        self.assertTrue(all(0.0 <= v <= 1.0 for v in history["eval_accuracy_all"]))
        self.assertGreater(history["initial_grad_norm"], 0.0)
        self.assertGreaterEqual(history["max_grad_norm"], history["initial_grad_norm"])
        self.assertEqual(history["seed"], 0)
        # evaluate_grammar를 평가하느라 model.forward가 캐시를 덮어썼지만, 다시 학습 forward 가능
        with self.assertRaises(ValueError):
            exp.train_model(0, steps=0)
        with self.assertRaises(ValueError):
            exp.train_model(0, steps=2, batch_size=0)


class TestKVExperiment(unittest.TestCase):
    def test_small_run(self):
        model = dec.MiniGPT(5, 4, 2, 8, 1, seed=0)
        result = exp.run_kv_cache_experiment(model, prompt=[0, 1, 2], new_tokens=3, repeats=1)
        summary = result["summary"]
        self.assertTrue(summary["tokens_identical"])
        self.assertLess(summary["max_logits_abs_diff"], 1e-10)
        self.assertEqual(len(result["steps"]), 3)
        self.assertEqual(result["problem"]["prompt_len"], 3)
        self.assertEqual(len(summary["generated_tokens"]), 3)

        rows = result["steps"]
        self.assertEqual([row["step"] for row in rows], [1, 2, 3])
        self.assertEqual([row["seq_len"] for row in rows], [4, 5, 6])
        # 누적 점수는 스텝별 점수의 합
        self.assertEqual(rows[-1]["cached_attention_scores_cum"], summary["total_attention_scores_cached"])
        self.assertEqual(rows[-1]["uncached_attention_scores_cum"], summary["total_attention_scores_uncached"])
        # depth 1 × heads 2 = 2배. 캐시 스텝 1은 프리필(1+2+3=6)×2, 이후 (4, 5)×2
        self.assertEqual([row["cached_attention_scores_step"] for row in rows], [12, 8, 10])
        # 재계산 스텝: n=3 -> 6, n=4 -> 10, n=5 -> 15 (각각 ×2)
        self.assertEqual([row["uncached_attention_scores_step"] for row in rows], [12, 20, 30])
        # 캐시 스칼라 수 = depth*2*heads*d_k*n
        d_k = model.d_model // model.num_heads
        self.assertEqual(rows[0]["kv_cache_scalars"], model.depth * 2 * model.num_heads * d_k * 3)
        self.assertEqual(rows[-1]["kv_cache_scalars"], model.depth * 2 * model.num_heads * d_k * 5)
        self.assertGreater(summary["total_attention_scores_uncached"], summary["total_attention_scores_cached"])
        self.assertTrue(all(row["cached_step_ms"] >= 0 for row in rows))
        self.assertTrue(all(row["uncached_step_ms"] >= 0 for row in rows))
        self.assertTrue(all(row["cached_cumulative_ms"] >= 0 for row in rows))
        text = exp.format_kv_cache_table(result)
        self.assertIn("토큰 일치", text)
        with self.assertRaises(ValueError):
            exp.run_kv_cache_experiment(model, prompt=[0, 1], new_tokens=0, repeats=1)
        with self.assertRaises(ValueError):
            exp.run_kv_cache_experiment(model, prompt=[0, 1], new_tokens=2, repeats=0)
        with self.assertRaises(dec.DecoderError):
            exp.run_kv_cache_experiment(model, prompt=[0, 99], new_tokens=2, repeats=1)


class TestSamplingExperiment(unittest.TestCase):
    def test_analyze_logits(self):
        analysis = exp.analyze_logits(exp.SYNTHETIC_LOGITS)
        self.assertAlmostEqual(sum(analysis["base_probs"]), 1.0, places=6)
        self.assertAlmostEqual(analysis["base_argmax"], 0.0)
        self.assertGreater(analysis["base_entropy"], 0.0)
        self.assertAlmostEqual(analysis["base_perplexity"], math.exp(analysis["base_entropy"]), places=6)

        temps = [row["temperature"] for row in analysis["temperature_curve"]]
        entropies = [row["entropy"] for row in analysis["temperature_curve"]]
        self.assertEqual(temps, list(exp.TEMPERATURE_GRID))
        for a, b in zip(entropies, entropies[1:]):
            self.assertLess(a, b)  # T가 커지면 엔트로피 증가
        for row in analysis["temperature_curve"]:
            self.assertAlmostEqual(sum(row["probs"]), 1.0, places=10)
            self.assertEqual(row["argmax"], 0)

        top_k_rows = analysis["top_k_curve"]
        self.assertEqual([row["k"] for row in top_k_rows], list(exp.TOP_K_GRID))
        self.assertEqual([row["kept_tokens"] for row in top_k_rows], list(exp.TOP_K_GRID))
        for a, b in zip(top_k_rows, top_k_rows[1:]):
            self.assertLessEqual(a["kept_mass_of_base"], b["kept_mass_of_base"] + 1e-12)

        top_p_rows = analysis["top_p_curve"]
        self.assertEqual([row["p"] for row in top_p_rows], list(exp.TOP_P_GRID))
        for a, b in zip(top_p_rows, top_p_rows[1:]):
            self.assertLessEqual(a["kept_tokens"], b["kept_tokens"])
        row_09 = next(row for row in top_p_rows if abs(row["p"] - 0.9) < 1e-9)
        self.assertEqual(row_09["kept_tokens"], 5)
        self.assertAlmostEqual(row_09["kept_mass_of_base"], 0.9352, delta=0.002)
        self.assertEqual(top_p_rows[-1]["kept_tokens"], 8)

    def test_sample_sequences(self):
        model = dec.MiniGPT(5, 4, 2, 8, 1, seed=0)
        prompt = [0, 1]
        true_cont = [2, 3, 4]
        greedy_strategy = {"name": "greedy", "label": "Greedy", "temperature": 0.0, "top_k": None, "top_p": None}
        result = exp.sample_sequences(model, prompt, true_cont, greedy_strategy, num_samples=5, seed=1)
        self.assertEqual(result["num_samples"], 5)
        self.assertEqual(result["steps"], 3)
        self.assertEqual(len(result["example_completion"]), 3)
        self.assertEqual(result["unique_sequences"], 1)  # 탐욕은 항상 같은 시퀀스
        self.assertEqual(result["mean_kept_tokens"], 1.0)
        self.assertTrue(0.0 <= result["rule_accuracy"] <= 1.0)
        self.assertTrue(0.0 <= result["exact_match_rate"] <= 1.0)
        self.assertTrue(math.isfinite(result["mean_base_nll"]))
        # 다시 계산한 기본 NLL과 perplexity 관계
        self.assertAlmostEqual(result["base_perplexity"], math.exp(result["mean_base_nll"]), places=5)

        # 시드 재현성
        temp_strategy = {"name": "t1.0", "label": "T = 1.0", "temperature": 1.0, "top_k": None, "top_p": None}
        a = exp.sample_sequences(model, prompt, true_cont, temp_strategy, num_samples=4, seed=9)
        b = exp.sample_sequences(model, prompt, true_cont, temp_strategy, num_samples=4, seed=9)
        self.assertEqual(a["example_completion"], b["example_completion"])
        self.assertEqual(a["unique_sequences"], b["unique_sequences"])
        self.assertEqual(a["mean_base_nll"], b["mean_base_nll"])

        # top-k는 남은 토큰 수가 k 이하, top-p는 필터 후에도 최소 1개
        topk_strategy = {"name": "topk2", "label": "Top-k = 2", "temperature": 1.0, "top_k": 2, "top_p": None}
        r_k = exp.sample_sequences(model, prompt, true_cont, topk_strategy, num_samples=3, seed=2)
        self.assertLessEqual(r_k["mean_kept_tokens"], 2.0)
        self.assertGreaterEqual(r_k["mean_kept_tokens"], 1.0)
        topp_strategy = {"name": "topp0.9", "label": "Top-p = 0.9", "temperature": 1.0, "top_k": None, "top_p": 0.9}
        r_p = exp.sample_sequences(model, prompt, true_cont, topp_strategy, num_samples=3, seed=2)
        self.assertGreaterEqual(r_p["mean_kept_tokens"], 1.0)

    def test_format_sampling_table(self):
        model = dec.MiniGPT(5, 4, 2, 8, 1, seed=0)
        sampling = exp.run_sampling_experiment(model)
        text = exp.format_sampling_table(sampling)
        self.assertIn("temperature", text)
        self.assertIn("몬테카를로", text)
        self.assertEqual(len(sampling["strategies"]), len(exp.MC_STRATEGIES))
        self.assertEqual(len(sampling["distribution_analysis"]), 3)
        self.assertEqual(sampling["problem"]["prompt_ids"], list(exp.MC_PROMPT))
        # 정답 연속 토큰은 [0, 1] 뒤의 규칙대로
        self.assertEqual(sampling["problem"]["true_continuation"], [3, 4, 6, 7, 1, 2])


class TestSaveResults(unittest.TestCase):
    def test_roundtrip(self):
        model, history = exp.train_model(0, steps=2, batch_size=2, eval_every=1)
        training = {
            "problem": {"baseline_uniform_loss": math.log(8)},
            "rows": [history],
            "summary": {"final_eval_loss_mean": history["final_eval"]["loss"]},
        }
        kv = exp.run_kv_cache_experiment(model, prompt=[0, 1, 2], new_tokens=2, repeats=1)
        sampling = exp.run_sampling_experiment(model)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "day07_results.json")
            saved = exp.save_results(training, kv, sampling, path=path)
            self.assertEqual(saved, path)
            with open(path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
        self.assertEqual(loaded["day"], 7)
        self.assertEqual(loaded["date"], "2026-12-20")
        self.assertEqual(loaded["model_config"]["vocab_size"], exp.VOCAB_SIZE)
        self.assertEqual(loaded["model_config"]["causal"], True)
        self.assertIn("training_experiment", loaded)
        self.assertIn("kvcache_experiment", loaded)
        self.assertIn("sampling_experiment", loaded)
        self.assertIsNotNone(loaded["training_experiment"]["rows"][0]["seed"])
        self.assertAlmostEqual(
            loaded["training_experiment"]["summary"]["final_eval_loss_mean"],
            exp._round(history["final_eval"]["loss"]),
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
