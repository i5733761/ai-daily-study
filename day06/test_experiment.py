"""Day 06 - 실험 도우미·실험 함수·저장 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day06 -q
    python3 -m unittest discover -s day06 -t . -v

검증하는 것
    1) mean/std/variance/median, _clean(작은 값 보존, NaN -> null)
    2) 이중 조회 과제 데이터 구조와 평가 세트 재현성
    3) 잔차 실험: 잔차가 있을 때 입력 기울기가 더 크게 남고 출력 RMS가 깊이와 함께 커짐
    4) Pre-LN vs Post-LN 초기화 기울기 실험의 행 구조와 값 범위
    5) 학습 루프(작은 steps)가 기록을 남기고 파라미터 수·기준선이 맞음
    6) 활성화 통계(ReLU는 절반이 0, GELU는 0 없음), GELU 근사 오차, FFN 층 0 비율
    7) FFN 회귀 실험과 결과 JSON 저장 라운드트립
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
    from . import transformer as tr
except ImportError:  # 폴더 안에서 단독 실행될 때
    import experiment as exp  # type: ignore[no-redef]
    import transformer as tr  # type: ignore[no-redef]


class TestHelpers(unittest.TestCase):
    def test_mean_std_variance_median(self):
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(exp.mean(values), 2.5)
        self.assertAlmostEqual(exp.variance(values), 1.25)
        self.assertAlmostEqual(exp.std(values), math.sqrt(1.25))
        self.assertAlmostEqual(exp.median(values), 2.5)
        self.assertAlmostEqual(exp.median([3.0, 1.0, 2.0]), 2.0)
        self.assertAlmostEqual(exp.median([5.0, 1.0, 4.0, 2.0]), 3.0)

    def test_helpers_reject_empty(self):
        for fn in (exp.mean, exp.std, exp.variance, exp.median):
            with self.assertRaises(ValueError):
                fn([])

    def test_clean_keeps_small_values_and_turns_nan_into_null(self):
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

    def test_probe_matrices_reproducible(self):
        a_X, a_dOut = exp._probe_matrices(5)
        b_X, b_dOut = exp._probe_matrices(5)
        c_X, _ = exp._probe_matrices(6)
        self.assertEqual(a_X, b_X)
        self.assertEqual(a_dOut, b_dOut)
        self.assertNotEqual(a_X, c_X)
        self.assertEqual(len(a_X), exp.N_TOKENS)
        self.assertEqual(len(a_X[0]), exp.D_MODEL)


class TestLookupData(unittest.TestCase):
    def test_sequence_structure(self):
        rng = random.Random(0)
        X, Y = exp._make_lookup_sequence(rng)
        self.assertEqual(len(X), exp.N_TOKENS)
        self.assertEqual(len(Y), exp.N_TOKENS)
        # 마지막 4차원은 위치 one-hot
        for i in range(exp.N_TOKENS):
            self.assertEqual(X[i][exp.CONTENT_DIM:], [1.0 if j == i else 0.0 for j in range(exp.N_TOKENS)])
        # 목표는 이전·다음 토큰의 내용
        for i in range(exp.N_TOKENS):
            self.assertEqual(Y[i], X[(i - 1) % exp.N_TOKENS][:exp.CONTENT_DIM] + X[(i + 1) % exp.N_TOKENS][:exp.CONTENT_DIM])
        # 재현성
        X2, Y2 = exp._make_lookup_sequence(random.Random(0))
        self.assertEqual(X, X2)
        self.assertEqual(Y, Y2)

    def test_eval_set_has_distinct_sequences(self):
        sequences = exp.build_lookup_eval_set(8, seed=11)
        self.assertEqual(len(sequences), 8)
        firsts = {tuple(tuple(row) for row in X) for X, _ in sequences}
        self.assertEqual(len(firsts), 8)
        baseline = exp.mean([v * v for _, Y in sequences for row in Y for v in row])
        self.assertGreater(baseline, 0.8)
        self.assertLess(baseline, 1.2)


class TestResidualExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = exp.run_residual_experiment(depths=(1, 2), seeds=(0, 1))

    def test_rows_structure(self):
        rows = self.result["rows"]
        self.assertEqual(len(rows), 4)
        self.assertEqual({(r["depth"], r["residual"]) for r in rows}, {(1, True), (1, False), (2, True), (2, False)})
        for row in rows:
            self.assertEqual(len(row["grad_ratio_values"]), 2)
            self.assertGreater(row["grad_ratio_median"], 0.0)
            self.assertGreater(row["output_rms_mean"], 0.0)

    def test_residual_preserves_gradient_more(self):
        for depth in (1, 2):
            with_res = next(r for r in self.result["rows"] if r["depth"] == depth and r["residual"] is True)
            without = next(r for r in self.result["rows"] if r["depth"] == depth and r["residual"] is False)
            self.assertGreater(with_res["grad_ratio_median"], without["grad_ratio_median"])

    def test_residual_stream_rms_grows_with_depth(self):
        depth1 = next(r for r in self.result["rows"] if r["depth"] == 1 and r["residual"] is True)
        depth2 = next(r for r in self.result["rows"] if r["depth"] == 2 and r["residual"] is True)
        self.assertGreater(depth2["output_rms_mean"], depth1["output_rms_mean"])

    def test_format_table(self):
        text = exp.format_residual_table(self.result)
        self.assertIn("residual", text)
        self.assertIn("no residual", text)


class TestNormInitExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = exp.run_norm_init_experiment(depths=(2, 4), seeds=(0, 1))

    def test_rows_and_profiles(self):
        rows = self.result["rows"]
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row["norm"], "pre" if row["norm"] == "pre" else "post")
            depth = row["depth"]
            self.assertEqual(len(row["block_param_grad_profile_mean"]), depth)
            self.assertEqual(len(row["block_param_grad_profile_std"]), depth)
            self.assertTrue(all(value > 0.0 for value in row["block_param_grad_profile_mean"]))
            self.assertGreater(row["top_bottom_ratio_mean"], 0.0)
            self.assertGreater(row["total_param_grad_mean"], 0.0)
            self.assertGreater(row["output_rms_mean"], 0.0)

    def test_format_table(self):
        text = exp.format_norm_init_table(self.result)
        self.assertIn("pre", text)
        self.assertIn("post", text)


class TestTrainingExperiment(unittest.TestCase):
    def test_tiny_training_run(self):
        eval_sequences = exp.build_lookup_eval_set(4)
        variants = [
            {
                "name": "pre_gelu",
                "label": "Pre-LN · GELU",
                "norm": "pre",
                "activation": "gelu",
                "residual": True,
                "warmup_steps": 0,
            },
            {
                "name": "post_gelu_warmup",
                "label": "Post-LN · GELU · warmup 2",
                "norm": "post",
                "activation": "gelu",
                "residual": True,
                "warmup_steps": 2,
            },
        ]
        result = exp.run_norm_training_experiment(
            variants=variants, seeds=(0,), steps=4, batch_size=2, eval_sequences=eval_sequences
        )
        problem = result["problem"]
        self.assertEqual(problem["depth"], exp.TRAIN_DEPTH)
        self.assertEqual(problem["steps"], 4)
        self.assertEqual(problem["eval_size"], 4)
        self.assertEqual(len(result["rows"]), 2)
        pre_row, post_row = result["rows"]
        self.assertEqual(pre_row["num_parameters"], 1816)
        self.assertEqual(post_row["num_parameters"], 1800)
        self.assertEqual(pre_row["record_steps"], [0, 4])
        self.assertEqual(len(pre_row["curve_eval_mse_mean"]), 2)
        self.assertEqual(len(pre_row["per_seed_final"]), 1)
        self.assertGreater(pre_row["initial_grad_norm_mean"], 0.0)
        self.assertGreaterEqual(pre_row["max_grad_norm_mean"], pre_row["initial_grad_norm_mean"])
        for row in result["rows"]:
            self.assertTrue(all(math.isfinite(v) for v in row["curve_eval_mse_mean"]))
            self.assertTrue(all(v >= 0.0 for v in row["curve_eval_mse_mean"]))
        text = exp.format_norm_training_table(result)
        self.assertIn("기준선", text)
        self.assertIn("Pre-LN", text)

    def test_train_variant_records_every_eval_every_steps(self):
        eval_sequences = exp.build_lookup_eval_set(2)
        variant = exp.TRAIN_VARIANTS[0]
        _, history = exp.train_variant(
            variant, seed=0, eval_sequences=eval_sequences, steps=5, batch_size=1, eval_every=2
        )
        self.assertEqual(history["record_steps"], [0, 2, 4, 5])
        self.assertEqual(len(history["eval_mse"]), 4)
        self.assertEqual(history["num_parameters"], 1816)
        self.assertGreater(history["initial_grad_norm"], 0.0)

    def test_train_variant_validates_steps_and_batch(self):
        eval_sequences = exp.build_lookup_eval_set(2)
        variant = exp.TRAIN_VARIANTS[0]
        for kwargs in ({"steps": 0}, {"batch_size": 0}, {"steps": True}):
            with self.assertRaises(ValueError):
                exp.train_variant(variant, seed=0, eval_sequences=eval_sequences, **kwargs)  # type: ignore[arg-type]


class TestActivationStats(unittest.TestCase):
    def test_relu_normal_stats(self):
        stats = exp.activation_normal_stats("relu")
        self.assertAlmostEqual(stats["mean"], 0.3989, places=3)  # 1/sqrt(2*pi)
        self.assertAlmostEqual(stats["second_moment"], 0.5, places=3)
        self.assertAlmostEqual(stats["zero_output_fraction"], 0.5, places=2)
        self.assertAlmostEqual(stats["zero_grad_fraction"], 0.5, places=2)
        self.assertEqual(stats["negative_grad_fraction"], 0.0)
        self.assertEqual(stats["min_grad"], 0.0)

    def test_gelu_normal_stats(self):
        stats = exp.activation_normal_stats("gelu")
        self.assertAlmostEqual(stats["mean"], 0.2821, places=3)
        self.assertAlmostEqual(stats["second_moment"], 0.4252, places=3)
        self.assertEqual(stats["zero_output_fraction"], 0.0)
        self.assertEqual(stats["zero_grad_fraction"], 0.0)
        self.assertLess(stats["min_grad"], -0.12)
        self.assertGreater(stats["min_grad"], -0.14)
        self.assertGreater(stats["negative_grad_fraction"], 0.2)
        self.assertLess(stats["negative_grad_fraction"], 0.25)

    def test_tanh_normal_stats(self):
        stats = exp.activation_normal_stats("tanh")
        self.assertAlmostEqual(stats["mean"], 0.0, places=3)
        self.assertAlmostEqual(stats["second_moment"], 0.3943, places=3)
        self.assertEqual(stats["zero_grad_fraction"], 0.0)

    def test_bad_grid(self):
        with self.assertRaises(ValueError):
            exp.activation_normal_stats("relu", x_max=0.0)
        with self.assertRaises(ValueError):
            exp.gelu_approx_error(step=-0.1)

    def test_gelu_approx_error(self):
        error = exp.gelu_approx_error()
        self.assertGreater(error["max_abs_diff"], 4e-4)
        self.assertLess(error["max_abs_diff"], 5e-4)
        self.assertLess(error["rms_diff"], error["max_abs_diff"])
        self.assertGreater(abs(error["x_at_max"]), 1.5)
        self.assertLess(abs(error["x_at_max"]), 4.0)

    def test_run_activation_stats_and_format(self):
        stats = exp.run_activation_stats()
        self.assertEqual(len(stats["normal_stats"]), len(exp.FFN_ACTIVATIONS))
        self.assertEqual([row["activation"] for row in stats["normal_stats"]], list(exp.FFN_ACTIVATIONS))
        text = exp.format_activation_table(stats)
        self.assertIn("GELU(exact)", text)
        self.assertIn("relu", text)


class TestFFNLayerAndRegression(unittest.TestCase):
    def test_ffn_layer_zero_fractions(self):
        stats = exp.run_ffn_layer_stats(activations=("relu", "gelu"), seeds=(0,), n_tokens=96)
        relu, gelu = stats["rows"]
        self.assertAlmostEqual(relu["hidden_zero_fraction_mean"], 0.5, delta=0.08)
        self.assertAlmostEqual(relu["grad_zero_fraction_mean"], 0.5, delta=0.08)
        self.assertEqual(gelu["hidden_zero_fraction_mean"], 0.0)
        self.assertEqual(gelu["grad_zero_fraction_mean"], 0.0)
        self.assertGreater(relu["output_rms_mean"], 0.0)
        text = exp.format_ffn_layer_table(stats)
        self.assertIn("relu", text)

    def test_ffn_regression_tiny_run(self):
        eval_inputs = [exp._random_tokens(random.Random(900 + i)) for i in range(4)]
        result = exp.run_ffn_regression_experiment(
            activations=("relu", "gelu"),
            seeds=(0,),
            steps=4,
            batch_size=2,
            eval_inputs=eval_inputs,
        )
        problem = result["problem"]
        self.assertEqual(problem["steps"], 4)
        self.assertEqual(problem["eval_size"], 4)
        self.assertGreater(problem["baseline_mse"], 0.1)
        relu, gelu = result["rows"]
        self.assertEqual(relu["record_steps"], [0, 4])
        self.assertEqual(len(relu["curve_eval_mse_mean"]), 2)
        self.assertGreater(relu["hidden_zero_fraction_mean"], 0.0)  # ReLU는 은닉 활성 절반이 0
        self.assertEqual(gelu["hidden_zero_fraction_mean"], 0.0)
        self.assertEqual(relu["num_parameters"], 8 * 32 + 32 + 32 * 8 + 8)  # 552
        text = exp.format_ffn_regression_table(result)
        self.assertIn("기준선", text)

    def test_regression_target_shape_and_projection(self):
        projection = exp._regression_projection()
        self.assertEqual(len(projection), exp.FFN_D_MODEL)
        self.assertEqual(len(projection[0]), exp.FFN_D_MODEL)
        X = [[0.0] * exp.FFN_D_MODEL for _ in range(exp.N_TOKENS)]
        Y = exp._regression_target(X, projection)
        self.assertEqual(len(Y), exp.N_TOKENS)
        self.assertTrue(all(value == 0.0 for row in Y for value in row))  # tanh(0) = 0
        X2 = [[1.0] * exp.FFN_D_MODEL for _ in range(exp.N_TOKENS)]
        Y2 = exp._regression_target(X2, projection)
        self.assertTrue(all(abs(value) < 1.0 for row in Y2 for value in row))


class TestAdamReuse(unittest.TestCase):
    def test_adam_updates_feedforward(self):
        ffn = tr.FeedForward(4, 6, activation="gelu", seed=0)
        optimizer = exp.Adam(ffn, learning_rate=0.01)
        rng = random.Random(0)
        X = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(2)]
        dOut = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(2)]
        before = [row[:] for row in ffn.W1]

        def loss():
            out = ffn.forward(X)
            return sum(a * b for r1, r2 in zip(out, dOut) for a, b in zip(r1, r2))

        before_loss = loss()
        ffn.forward(X)
        ffn.backward(dOut)
        optimizer.step()
        after_loss = loss()
        self.assertNotEqual(before, ffn.W1)
        self.assertLess(after_loss, before_loss)

        with self.assertRaises(ValueError):
            exp.Adam(ffn, learning_rate=0.0)


class TestSaveResults(unittest.TestCase):
    def test_save_results_roundtrip(self):
        residual = exp.run_residual_experiment(depths=(1,), seeds=(0,))
        norm_init = exp.run_norm_init_experiment(depths=(2,), seeds=(0,))
        training = {
            "description": "test",
            "problem": {"baseline_mse": 1.0},
            "rows": [{"name": "pre_gelu", "tiny": 6.7e-7, "bad": float("nan")}],
        }
        activation_stats = exp.run_activation_stats(activations=("relu", "gelu"))
        ffn_layer = exp.run_ffn_layer_stats(activations=("gelu",), seeds=(0,), n_tokens=8)
        ffn_regression = {
            "description": "test",
            "problem": {"baseline_mse": 0.5},
            "rows": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "day06_results.json")
            saved = exp.save_results(
                residual, norm_init, training, activation_stats, ffn_layer, ffn_regression, path=path
            )
            self.assertEqual(saved, path)
            self.assertTrue(os.path.exists(path))
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertEqual(
                set(payload.keys()),
                {
                    "residual_experiment",
                    "norm_init_experiment",
                    "norm_training_experiment",
                    "activation_stats",
                    "ffn_layer_stats",
                    "ffn_regression_experiment",
                },
            )
            self.assertAlmostEqual(payload["norm_training_experiment"]["rows"][0]["tiny"], 6.7e-7, places=12)
            self.assertIsNone(payload["norm_training_experiment"]["rows"][0]["bad"])
            self.assertEqual(len(payload["residual_experiment"]["rows"]), 2)


if __name__ == "__main__":
    unittest.main()
