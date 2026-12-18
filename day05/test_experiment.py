"""Day 05 - 실험 도우미(요약·Adam·데이터·마스크 실험·저장) 단위 테스트.

unittest와 pytest 어느 쪽으로도 실행된다.

    python3 -m pytest day05 -q
    python3 -m unittest discover -s day05 -t . -v

검증하는 것
    1) mean/std/variance, _clean(NaN -> null), 재귀 파라미터 도우미
    2) 이중 조회 과제 데이터의 구조(위치 one-hot, 이전/다음 내용 목표)와 재현성
    3) Adam 검증과 학습 감소, train_lookup_model 기록
    4) 스케일 실험의 핵심 관계(scaled는 logit 분산 ~1, unscaled는 d_k)
    5) 마스크 실험: causal 누수 0, 순서 등변성, 위치 인코딩, head 비용 불변
"""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import unittest

try:  # 패키지로 import 될 때
    from . import attention as at
    from . import experiment as exp
except ImportError:  # 폴더 안에서 단위 실행될 때
    import attention as at  # type: ignore[no-redef]
    import experiment as exp  # type: ignore[no-redef]


class TestHelpers(unittest.TestCase):
    def test_mean_std_variance(self):
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(exp.mean(values), 2.5)
        self.assertAlmostEqual(exp.variance(values), 1.25)
        self.assertAlmostEqual(exp.std(values), math.sqrt(1.25))

    def test_helpers_reject_empty(self):
        for fn in (exp.mean, exp.std, exp.variance):
            with self.assertRaises(ValueError):
                fn([])

    def test_row_variance_unbiased(self):
        self.assertAlmostEqual(exp._row_variance([1.0, 2.0, 3.0, 4.0]), 5.0 / 3.0)
        with self.assertRaises(ValueError):
            exp._row_variance([1.0])

    def test_softmax_jacobian_norm(self):
        self.assertEqual(exp._softmax_jacobian_norm([1.0, 0.0, 0.0]), 0.0)
        self.assertAlmostEqual(exp._softmax_jacobian_norm([1 / 3, 1 / 3, 1 / 3]), math.sqrt(2.0 / 9.0), places=12)
        # 쏠릴수록 작아진다
        self.assertLess(
            exp._softmax_jacobian_norm([0.9, 0.05, 0.05]),
            exp._softmax_jacobian_norm([0.5, 0.3, 0.2]),
        )

    def test_random_matrix_reproducible(self):
        a = exp._random_matrix(random.Random(3), 2, 3)
        b = exp._random_matrix(random.Random(3), 2, 3)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 2)
        self.assertEqual(len(a[0]), 3)

    def test_zeros_like_and_add_and_assign(self):
        matrix = [[1.0, 2.0], [3.0, 4.0]]
        zeros = exp._zeros_like(matrix)
        self.assertEqual(zeros, [[0.0, 0.0], [0.0, 0.0]])
        exp._add_inplace(zeros, matrix)
        self.assertEqual(zeros, matrix)
        target = [[0.0, 0.0], [0.0, 0.0]]
        exp._assign_like(target, zeros)
        self.assertEqual(target, matrix)

        vector = [1.0, -2.0]
        zero_vec = exp._zeros_like(vector)
        self.assertEqual(zero_vec, [0.0, 0.0])
        exp._add_inplace(zero_vec, vector)
        self.assertEqual(zero_vec, vector)
        target_vec = [0.0, 0.0]
        exp._assign_like(target_vec, zero_vec)
        self.assertEqual(target_vec, vector)

    def test_clean_turns_nan_into_null_and_rounds(self):
        payload = {"a": float("nan"), "b": [float("inf"), 1.23456789], "c": 3, "d": True}
        cleaned = exp._clean(payload)
        self.assertIsNone(cleaned["a"])
        self.assertIsNone(cleaned["b"][0])
        self.assertAlmostEqual(cleaned["b"][1], 1.234568)
        self.assertEqual(cleaned["c"], 3)
        self.assertIs(cleaned["d"], True)


class TestAdam(unittest.TestCase):
    def test_bad_arguments(self):
        model = at.MultiHeadAttention(4, 2, seed=0)
        for kwargs in (
            {"learning_rate": 0.0},
            {"learning_rate": -0.1},
            {"learning_rate": float("nan")},
            {"beta1": 1.0},
            {"beta2": -0.1},
            {"eps": 0.0},
        ):
            with self.assertRaises(ValueError):
                exp.Adam(model, **kwargs)

    def test_step_count_and_updates(self):
        model = at.MultiHeadAttention(4, 2, seed=0)
        optimizer = exp.Adam(model, learning_rate=0.01)
        X = [[0.5, -0.3, 0.2, 0.1], [0.1, 0.4, -0.2, 0.3]]
        Y = [[1.0, 0.0, -0.5, 0.2], [0.0, 0.3, 0.1, -0.4]]
        before_w = [row[:] for row in model.W_o]

        def loss():
            out, _ = model.forward(X)
            return sum((a - b) ** 2 for r1, r2 in zip(out, Y) for a, b in zip(r1, r2)) / 8

        before = loss()
        for _ in range(15):
            out, _ = model.forward(X)
            dY = [[2.0 * (out[i][j] - Y[i][j]) / 8 for j in range(4)] for i in range(2)]
            model.backward(dY)
            optimizer.step()
        self.assertEqual(optimizer.step_count, 15)
        self.assertNotEqual(model.W_o, before_w)
        self.assertLess(loss(), before)


class TestLookupData(unittest.TestCase):
    def test_sequence_structure(self):
        rng = random.Random(4)
        X, Y = exp.make_lookup_sequence(rng)
        self.assertEqual(len(X), exp.LOOKUP_N)
        self.assertEqual(len(X[0]), exp.LOOKUP_D_MODEL)
        self.assertEqual(len(Y), exp.LOOKUP_N)
        # X[i] = [내용 4차원, 위치 one-hot 4차원]
        for i in range(exp.LOOKUP_N):
            self.assertEqual(X[i][exp.LOOKUP_CONTENT:], [1.0 if j == i else 0.0 for j in range(exp.LOOKUP_N)])
        # Y[i] = [내용(i-1), 내용(i+1)]
        for i in range(exp.LOOKUP_N):
            prev_content = X[(i - 1) % exp.LOOKUP_N][: exp.LOOKUP_CONTENT]
            next_content = X[(i + 1) % exp.LOOKUP_N][: exp.LOOKUP_CONTENT]
            self.assertEqual(Y[i][: exp.LOOKUP_CONTENT], prev_content)
            self.assertEqual(Y[i][exp.LOOKUP_CONTENT :], next_content)

    def test_sequence_reproducible_and_varies(self):
        first = exp.make_lookup_sequence(random.Random(7))
        again = exp.make_lookup_sequence(random.Random(7))
        self.assertEqual(first, again)
        rng = random.Random(7)
        a = exp.make_lookup_sequence(rng)
        b = exp.make_lookup_sequence(rng)
        self.assertNotEqual(a[0], b[0])

    def test_eval_set_reproducible(self):
        first = exp.build_lookup_eval_set(n=3, seed=11)
        again = exp.build_lookup_eval_set(n=3, seed=11)
        self.assertEqual(first, again)
        self.assertEqual(len(first), 3)

    def test_mean_squared_error(self):
        X, Y = exp.make_lookup_sequence(random.Random(1))
        seqs = [(X, Y)]

        class Perfect:
            def forward(self, inputs):
                return [list(row) for row in Y], None

        class Zero:
            def forward(self, inputs):
                return [[0.0] * len(Y[0]) for _ in Y], None

        self.assertAlmostEqual(exp.mean_squared_error(Perfect(), seqs), 0.0)
        expected = sum(value * value for row in Y for value in row) / (len(Y) * len(Y[0]))
        self.assertAlmostEqual(exp.mean_squared_error(Zero(), seqs), expected)
        with self.assertRaises(ValueError):
            exp.mean_squared_error(Zero(), [])


class TestLookupTrainingAndSummary(unittest.TestCase):
    def test_train_lookup_model_validation(self):
        seqs = exp.build_lookup_eval_set(n=2, seed=3)
        with self.assertRaises(ValueError):
            exp.train_lookup_model(2, 0, steps=0, eval_sequences=seqs)
        with self.assertRaises(ValueError):
            exp.train_lookup_model(2, 0, steps=1, batch_size=0, eval_sequences=seqs)

    def test_train_lookup_model_reduces_loss_and_records(self):
        seqs = exp.build_lookup_eval_set(n=4, seed=5)
        model, history = exp.train_lookup_model(
            2, 0, steps=4, batch_size=4, learning_rate=0.02, eval_every=2, eval_sequences=seqs
        )
        self.assertEqual(history["record_steps"], [0, 2, 4])
        self.assertEqual(len(history["test_losses"]), 3)
        self.assertLess(history["test_losses"][-1], history["test_losses"][0])
        self.assertEqual(model.num_heads, 2)

    def test_head_attention_summary(self):
        rng = random.Random(0)
        seqs = [exp.make_lookup_sequence(rng) for _ in range(3)]
        model = at.MultiHeadAttention(exp.LOOKUP_D_MODEL, 2, seed=0)
        summary = exp.head_attention_summary(model, seqs)
        self.assertEqual(summary["rows"], 3 * exp.LOOKUP_N)
        self.assertEqual(len(summary["mean_weights"]), 2)
        for head_map in summary["mean_weights"]:
            for row in head_map:
                self.assertAlmostEqual(sum(row), 1.0, places=12)
        for h in range(2):
            self.assertGreaterEqual(summary["prev_weight"][h], 0.0)
            self.assertLessEqual(summary["prev_weight"][h], 1.0)
            self.assertGreaterEqual(summary["next_weight"][h], 0.0)
            self.assertLessEqual(summary["next_weight"][h], 1.0)
            self.assertGreaterEqual(summary["prev_match_rate"][h] + summary["next_match_rate"][h], 0.0)
            self.assertLessEqual(summary["prev_match_rate"][h] + summary["next_match_rate"][h], 1.0)
        with self.assertRaises(ValueError):
            exp.head_attention_summary(model, [])

    def test_single_head_ablation_restores_weights(self):
        rng = random.Random(0)
        seqs = [exp.make_lookup_sequence(rng) for _ in range(3)]
        model = at.MultiHeadAttention(exp.LOOKUP_D_MODEL, 1, seed=0)
        before = [row[:] for row in model.W_v]
        result = exp.single_head_ablation(model, seqs)
        self.assertEqual(model.W_v, before)
        self.assertAlmostEqual(result["original_mse"], exp.mean_squared_error(model, seqs))
        self.assertGreater(result["weight_std_mean"], 0.0)
        self.assertTrue(math.isfinite(result["no_position_value_mse"]))


class TestScalingExperiment(unittest.TestCase):
    def test_small_scaling_experiment_relationships(self):
        result = exp.run_scaling_experiment(d_k_values=(8, 32), seeds=(0, 1, 2))
        self.assertEqual(len(result["rows"]), 4)
        by_key = {(row["d_k"], row["scaled"]): row for row in result["rows"]}
        for d_k in (8, 32):
            scaled = by_key[(d_k, True)]
            unscaled = by_key[(d_k, False)]
            self.assertAlmostEqual(scaled["scale_value"], 1.0 / math.sqrt(d_k))
            self.assertEqual(unscaled["scale_value"], 1.0)
            self.assertAlmostEqual(scaled["logit_var_theory"], 1.0)
            self.assertAlmostEqual(unscaled["logit_var_theory"], float(d_k))
            self.assertGreater(scaled["logit_var_mean"], 0.4)
            self.assertLess(scaled["logit_var_mean"], 1.8)
            self.assertGreater(unscaled["logit_var_mean"], 3.0 * scaled["logit_var_mean"])
            self.assertGreater(unscaled["max_weight_mean"], scaled["max_weight_mean"])
            self.assertLess(unscaled["entropy_normalized"], scaled["entropy_normalized"])
            self.assertLess(unscaled["softmax_jacobian_norm"], scaled["softmax_jacobian_norm"])
            self.assertLess(unscaled["dS_rms_mean"], scaled["dS_rms_mean"])
            self.assertGreater(unscaled["effective_keys_mean"], 1.0)
            self.assertLessEqual(scaled["effective_keys_mean"], exp.SCALING_N)
        self.assertEqual(set(result["example_rows"]["8"].keys()), {"scaled", "unscaled"})
        self.assertEqual(len(result["example_rows"]["8"]["scaled"]), exp.SCALING_N)
        self.assertAlmostEqual(sum(result["example_rows"]["32"]["unscaled"]), 1.0, places=12)

    def test_format_scaling_table(self):
        result = exp.run_scaling_experiment(d_k_values=(8,), seeds=(0,))
        text = exp.format_scaling_table(result)
        self.assertIn("scaled (1/√d_k)", text)
        self.assertIn("unscaled (=1.0)", text)
        self.assertEqual(len(text.splitlines()), 2 + 2)  # 헤더 + 구분선 + 두 행


class TestMaskExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = exp.run_mask_experiment()

    def test_causal_properties(self):
        causal = self.result["causal"]
        self.assertEqual(causal["upper_triangle_max_abs_weight"], 0.0)
        self.assertLess(causal["row_sum_max_abs_error"], 1e-12)
        self.assertEqual(causal["leakage_causal_max"], 0.0)
        self.assertGreater(causal["leakage_no_mask_mean"], 0.1)
        self.assertEqual(len(causal["leakage_causal_by_pos"]), exp.MASK_SEQ_LEN - 1)
        self.assertEqual(len(causal["leakage_full_by_pos"]), exp.MASK_SEQ_LEN - 1)
        self.assertTrue(all(value == 0.0 for value in causal["leakage_causal_by_pos"]))
        self.assertTrue(all(value > 0.0 for value in causal["leakage_full_by_pos"]))

    def test_gradient_leakage(self):
        causal = self.result["causal"]
        self.assertEqual(causal["grad_leakage_causal"], 0.0)
        self.assertGreater(causal["grad_leakage_no_mask"], 0.1)

    def test_permutation_and_positional_encoding(self):
        perm = self.result["permutation"]
        self.assertEqual(len(perm["permutation"]), exp.MASK_SEQ_LEN)
        self.assertLess(perm["output_equivariance_error"], 1e-12)
        self.assertLess(perm["weight_equivariance_error"], 1e-12)
        self.assertGreater(perm["with_pe_permutation_error"], 1e-3)
        self.assertGreater(perm["with_pe_effect_mean_abs"], 1e-3)

    def test_head_cost_invariant(self):
        rows = self.result["head_cost"]
        self.assertEqual(len(rows), len(exp.MASK_HEAD_VALUES))
        self.assertEqual({row["num_parameters"] for row in rows}, {288})
        self.assertEqual({row["score_multiplications"] for row in rows}, {288})
        self.assertEqual([row["d_k"] for row in rows], [8, 4, 2])

    def test_average_weights(self):
        avg_causal = self.result["average_weights_causal"]
        avg_full = self.result["average_weights_full"]
        self.assertEqual(len(avg_causal), exp.MASK_HEADS)
        for head_map in avg_causal:
            for i, row in enumerate(head_map):
                self.assertAlmostEqual(sum(row), 1.0, places=9)
                for j in range(i + 1, exp.MASK_SEQ_LEN):
                    self.assertEqual(row[j], 0.0)
        for head_map in avg_full:
            for row in head_map:
                self.assertAlmostEqual(sum(row), 1.0, places=9)

    def test_format_mask_table(self):
        text = exp.format_mask_table(self.result)
        self.assertIn("causal 마스크", text)
        self.assertIn("순서 등변성", text)
        self.assertIn("head 수에 따른 비용", text)


class TestSaveResults(unittest.TestCase):
    def test_save_results_roundtrip(self):
        scaling = exp.run_scaling_experiment(d_k_values=(8,), seeds=(0,))
        lookup = {
            "description": "test",
            "problem": {"baseline_mse": 1.0},
            "rows": [],
        }
        mask = exp.run_mask_experiment()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "day05_results.json")
            saved = exp.save_results(scaling, lookup, mask, path=path)
            self.assertEqual(saved, path)
            self.assertTrue(os.path.exists(path))
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertEqual(set(payload.keys()), {"scaling_experiment", "lookup_experiment", "mask_experiment"})
            self.assertIsNone(payload["scaling_experiment"]["rows"][0].get("non_existent"))
            # NaN은 null로 저장된다
            scaling["rows"][0]["bad"] = float("nan")
            payload_clean = exp._clean(scaling)
            self.assertIsNone(payload_clean["rows"][0]["bad"])


if __name__ == "__main__":
    unittest.main()
