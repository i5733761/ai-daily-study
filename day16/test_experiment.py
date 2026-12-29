"""Day 16 - 실험 도우미 · 축소 실험 함수 · 저장 JSON/그림 검증 테스트.

    python3 -m pytest day16 -q
    python3 -m unittest discover -s day16 -t . -v
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

try:  # 패키지로 import 될 때
    from . import experiment as exp
    from . import moe
except ImportError:  # 폴더 안에서 단독 실행될 때
    import experiment as exp  # type: ignore[no-redef]
    import moe  # type: ignore[no-redef]


class TestHelpers(unittest.TestCase):
    def test_mean_and_std(self):
        self.assertEqual(exp.mean([2.0, 4.0]), 3.0)
        self.assertEqual(exp.std([2.0, 2.0]), 0.0)
        self.assertEqual(exp.std([5.0]), 0.0)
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
        cleaned = exp._clean(
            {
                "a": 1.23456789,
                "b": [0.000123456789, 2],
                "c": (1.0, 0.0),
                "d": float("nan"),
                "e": float("inf"),
                "f": True,
                "g": None,
                "h": "text",
            }
        )
        self.assertEqual(cleaned["a"], 1.23457)  # type: ignore[index]
        self.assertEqual(cleaned["b"], [0.000123457, 2])  # type: ignore[index]
        self.assertEqual(cleaned["c"], [1.0, 0.0])  # type: ignore[index]
        self.assertIsNone(cleaned["d"])  # type: ignore[index]
        self.assertIsNone(cleaned["e"])  # type: ignore[index]
        self.assertIs(cleaned["f"], True)  # type: ignore[index]
        self.assertIsNone(cleaned["g"])  # type: ignore[index]

    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "day16_test.json")
            payload = {"meta": {"day": 16}, "values": [1.5, 0.0, float("nan")]}
            saved = exp.save_results(payload, path)
            self.assertEqual(saved, path)
            self.assertTrue(os.path.exists(path))
            loaded = exp.load_results(path)
            self.assertEqual(loaded["meta"]["day"], 16)
            self.assertEqual(loaded["values"], [1.5, 0.0, None])

    def test_gram_schmidt_orthonormal(self):
        rng = exp.random.Random(3)
        rows = exp.gram_schmidt(exp.randn_matrix(4, 6, rng))
        for i, row in enumerate(rows):
            self.assertAlmostEqual(sum(v * v for v in row), 1.0, places=12)
            for j in range(i):
                self.assertAlmostEqual(sum(a * b for a, b in zip(row, rows[j])), 0.0, places=12)
        with self.assertRaises(ValueError):
            exp.gram_schmidt([[0.0, 0.0]])

    def test_nmi(self):
        self.assertAlmostEqual(exp.mutual_information_nmi([0, 0, 1, 1], [2, 2, 0, 0], 2, 3), 1.0, places=12)
        self.assertEqual(exp.mutual_information_nmi([0, 0, 1, 1], [0, 0, 0, 0], 2, 2), 0.0)
        low = exp.mutual_information_nmi([0, 1, 0, 1, 0, 1, 0, 1], [0, 0, 0, 0, 1, 1, 1, 1], 2, 2)
        self.assertLess(low, 0.01)
        self.assertGreaterEqual(low, 0.0)
        with self.assertRaises(ValueError):
            exp.mutual_information_nmi([0, 1], [0], 2, 2)

    def test_best_permutation_accuracy(self):
        diag = [[10, 0, 0], [0, 10, 0], [0, 0, 10]]
        self.assertAlmostEqual(exp.best_permutation_accuracy(diag), 1.0, places=12)
        permuted = [[0, 10, 0], [0, 0, 10], [10, 0, 0]]
        self.assertAlmostEqual(exp.best_permutation_accuracy(permuted), 1.0, places=12)
        collapsed = [[25, 0, 0], [25, 0, 0], [25, 0, 0]]
        self.assertAlmostEqual(exp.best_permutation_accuracy(collapsed), 1 / 3, places=12)
        with self.assertRaises(ValueError):
            exp.best_permutation_accuracy([[1, 0], [0, 1], [1, 1]])

    def test_eval_steps_grid(self):
        self.assertEqual(exp._eval_steps_grid(10, 5), [0, 5, 10])
        self.assertEqual(exp._eval_steps_grid(7, 5), [0, 5, 7])
        self.assertEqual(exp._eval_steps_grid(0, 5), [0])


class TestRoutingBasicsExperiment(unittest.TestCase):
    def test_small_run(self):
        out = exp.routing_basics_experiment(
            num_tokens=64,
            d_model=4,
            num_experts=4,
            top_k_values=(1, 2),
            skew_values=(0.0, 1.0, 3.0),
            seed=1,
        )
        self.assertEqual(set(out), {"setup", "by_top_k", "skew_sweep", "zero_gate"})
        self.assertEqual(out["setup"]["num_tokens"], 64)
        rows = out["by_top_k"]
        self.assertEqual([r["top_k"] for r in rows], [1, 2])
        self.assertEqual(rows[0]["assignments"], 64)
        self.assertEqual(rows[1]["assignments"], 128)
        for row in rows:
            self.assertAlmostEqual(sum(row["shares"]), 1.0, places=12)
            self.assertAlmostEqual(row["weight_sum_mean"], 1.0, places=12)
            self.assertGreater(row["aux"], 0.9)
            self.assertLessEqual(row["aux"], 4.0 + 1e-9)
            self.assertGreaterEqual(row["max_share"], 0.25)
        skew = out["skew_sweep"]
        self.assertEqual(len(skew), 3)
        self.assertLess(skew[0]["expert0_share"], skew[1]["expert0_share"])
        self.assertLess(skew[1]["expert0_share"], skew[2]["expert0_share"])
        self.assertLess(skew[0]["aux"], skew[2]["aux"])
        zg = out["zero_gate"]
        self.assertEqual(zg["shares"][0], 1.0)
        self.assertEqual(zg["effective_experts"], 1.0)
        self.assertAlmostEqual(zg["aux"], 1.0, places=12)


class TestAuxLossExperiment(unittest.TestCase):
    def test_small_run(self):
        out = exp.aux_loss_experiment(
            num_tokens=64, d_model=4, num_experts=4, steps=12, lr=0.5, seed=3
        )
        self.assertEqual(set(out), {
            "setup", "patterns", "trajectory", "initial_logit_grad", "final_aux", "final_share0"
        })
        patterns = {row["name"]: row for row in out["patterns"]}
        self.assertAlmostEqual(patterns["uniform_balanced"]["aux"], 1.0, places=12)
        self.assertAlmostEqual(patterns["uniform_probs_collapsed_assign"]["aux"], 1.0, places=12)
        self.assertAlmostEqual(patterns["collapsed_both"]["aux"], 4.0, places=12)
        self.assertAlmostEqual(patterns["concentrated_assign_split_prob"]["aux"], 2.0, places=12)
        self.assertAlmostEqual(patterns["uniform_balanced"]["max_share"], 0.25, places=12)
        self.assertAlmostEqual(patterns["uniform_probs_collapsed_assign"]["max_share"], 1.0, places=12)

        traj = out["trajectory"]
        self.assertEqual(traj[0]["step"], 0)
        self.assertEqual(traj[-1]["step"], 12)
        self.assertEqual(out["final_aux"], traj[-1]["aux"])
        self.assertLess(traj[-1]["aux"], traj[0]["aux"])
        self.assertLessEqual(traj[-1]["aux"], 1.2)
        self.assertEqual(len(out["initial_logit_grad"]), 4)
        self.assertGreater(out["initial_logit_grad"][0], 0.0)
        self.assertLess(min(out["initial_logit_grad"]), 0.0)


class TestCapacityExperiment(unittest.TestCase):
    def test_small_run(self):
        out = exp.capacity_experiment(
            num_tokens_list=(64,),
            num_experts=4,
            d_model=8,
            cap_factors=(1.0, 1.5),
            seed=2,
        )
        self.assertEqual(set(out), {"setup", "gates", "policies", "expert_choice"})
        self.assertEqual(set(out["gates"]), {"orthogonal", "random", "skew"})
        for gate_name, rows in out["gates"].items():
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertAlmostEqual(
                row["needed_capacity_factor"], row["e_times_max_share"], places=12
            )
            self.assertEqual(len(row["drops"]), 2)
            for drop in row["drops"]:
                self.assertGreaterEqual(drop["drop_rate"], 0.0)
                self.assertLessEqual(drop["drop_rate"], 1.0)
                if gate_name == "orthogonal":
                    self.assertIn("theory_drop_rate", drop)
                    self.assertGreaterEqual(drop["theory_drop_rate"], 0.0)
                else:
                    self.assertNotIn("theory_drop_rate", drop)
            # capacity factor가 커지면 버림률은 줄어든다
            self.assertGreaterEqual(row["drops"][0]["drop_rate"], row["drops"][1]["drop_rate"])

        policies = out["policies"]
        self.assertEqual([p["policy"] for p in policies], ["first", "highest_prob", "random"])
        self.assertEqual(policies[0]["drop_total"], policies[1]["drop_total"])
        self.assertEqual(policies[1]["drop_total"], policies[2]["drop_total"])
        self.assertGreater(policies[1]["kept_mean_prob"], policies[1]["dropped_mean_prob"])

        ec = out["expert_choice"]
        self.assertEqual(len(ec), 3)
        self.assertLessEqual(ec[0]["coverage_rate"], ec[1]["coverage_rate"])
        self.assertLessEqual(ec[1]["coverage_rate"], ec[2]["coverage_rate"])
        self.assertAlmostEqual(ec[1]["mean_experts_per_token"], 1.0, places=12)
        self.assertIn("token_choice_drop_rate", ec[0])


class TestTrainingExperiment(unittest.TestCase):
    def test_small_run(self):
        configs = (
            {"name": "dense_h4", "kind": "dense", "hidden": 4},
            {"name": exp.HEATMAP_CONFIG, "kind": "moe", "alpha": 0.05, "top_k": 1, "renormalize": False},
            {"name": "moe_top2", "kind": "moe", "alpha": 0.05, "top_k": 2, "renormalize": True},
        )
        collapsed = (
            {"name": "collapsed_a0", "alpha": 0.0},
            {"name": "collapsed_a0.05", "alpha": 0.05},
        )
        out = exp.training_experiment(
            steps=6,
            seeds=(0,),
            train_per_cluster=12,
            test_per_cluster=8,
            batch=8,
            lr=0.01,
            eval_every=3,
            d_hidden_moe=4,
            configs=configs,
            collapsed_configs=collapsed,
            task_seed=2026,
        )
        setup = out["setup"]
        self.assertEqual(setup["train_size"], 48)
        self.assertEqual(setup["test_size"], 32)
        self.assertGreater(setup["target_variance"], 0.0)
        self.assertGreater(setup["nearest_center_accuracy"], 0.8)
        self.assertEqual(setup["eval_every"], 3)

        cfg = {c["name"]: c for c in out["configs"]}
        self.assertEqual(set(cfg), {"dense_h4", exp.HEATMAP_CONFIG, "moe_top2"})
        dense = cfg["dense_h4"]
        self.assertEqual(dense["total_params"], 8 * 4 + 4 + 4 * 8 + 8)
        self.assertEqual(dense["active_params"], dense["total_params"])
        self.assertEqual(dense["eval_steps"], [0, 3, 6])
        self.assertEqual(len(dense["curve_mean"]), 3)
        self.assertEqual(len(dense["curve_std"]), 3)
        self.assertAlmostEqual(dense["mse_mean"], dense["curve_mean"][-1], places=12)
        self.assertEqual(len(dense["seed_mse"]), 1)

        expert_params = 8 * 4 + 4 + 4 * 8 + 8
        moe1 = cfg[exp.HEATMAP_CONFIG]
        self.assertEqual(moe1["kind"], "moe")
        self.assertEqual(moe1["total_params"], 4 * 8 + 4 * expert_params)
        self.assertEqual(moe1["active_params"], 4 * 8 + expert_params)
        self.assertEqual(moe1["top_k"], 1)
        self.assertFalse(moe1["collapsed_init"])
        self.assertEqual(len(moe1["shares_mean"]), 4)
        self.assertEqual(len(moe1["confusion_seed0"]), 4)
        self.assertEqual(len(moe1["confusion_seed0"][0]), 4)
        self.assertEqual(sum(sum(r) for r in moe1["confusion_seed0"]), 32)
        for row in moe1["confusion_fractions_seed0"]:
            self.assertAlmostEqual(sum(row), 1.0, places=12)
        for key in ("purity_mean", "nmi_mean", "perm_accuracy_mean", "aux_mean", "dead_experts_mean"):
            self.assertIn(key, moe1)
            self.assertGreaterEqual(moe1[key], 0.0)
        self.assertLessEqual(moe1["nmi_mean"], 1.0 + 1e-9)

        moe2 = cfg["moe_top2"]
        self.assertEqual(moe2["active_params"], 4 * 8 + 2 * expert_params)
        self.assertTrue(moe2["renormalize"])

        coll = {c["name"]: c for c in out["collapsed_configs"]}
        self.assertEqual(set(coll), {"collapsed_a0", "collapsed_a0.05"})
        for entry in coll.values():
            self.assertTrue(entry["collapsed_init"])
            self.assertEqual(len(entry["init_shares_mean"]), 4)
            self.assertAlmostEqual(sum(entry["init_shares_mean"]), 1.0, places=12)
            self.assertGreater(entry["init_max_share_mean"], 0.5)
            self.assertGreater(entry["init_aux_mean"], 1.0)

        self.assertEqual(out["heatmap_config"], exp.HEATMAP_CONFIG)
        self.assertEqual(len(out["heatmap_confusion"]), 4)
        self.assertEqual(sum(sum(r) for r in out["heatmap_confusion"]), 32)
        for row in out["heatmap_confusion_fractions"]:
            self.assertAlmostEqual(sum(row), 1.0, places=12)

    def test_make_cluster_task_deterministic(self):
        a = exp.make_cluster_task(train_per_cluster=4, test_per_cluster=3, d_model=4, num_clusters=2, seed=9)
        b = exp.make_cluster_task(train_per_cluster=4, test_per_cluster=3, d_model=4, num_clusters=2, seed=9)
        self.assertEqual(a["X_train"], b["X_train"])
        self.assertEqual(a["Y_test"], b["Y_test"])
        self.assertEqual(len(a["X_train"]), 8)
        self.assertEqual(len(a["X_test"]), 6)
        self.assertEqual(set(a["cluster_test"]), {0, 1})


class TestEfficiency(unittest.TestCase):
    def test_architecture_params(self):
        eff = exp.efficiency_experiment()
        arch = {row["key"]: row for row in eff["architectures"]}
        self.assertEqual(set(arch), {"llama_7b_dense", "switch_7b_e8_top1", "mixtral_8x7b"})
        llama = arch["llama_7b_dense"]
        self.assertEqual(llama["total_params"], 6_738_681_856)
        self.assertEqual(llama["active_params"], llama["total_params"])
        self.assertEqual(llama["gate_per_layer"], 0)
        self.assertAlmostEqual(llama["active_fraction"], 1.0, places=12)
        mixtral = arch["mixtral_8x7b"]
        self.assertEqual(mixtral["total_params"], 46_703_058_944)
        self.assertEqual(mixtral["active_params"], 12_880_191_488)
        self.assertEqual(mixtral["gate_per_layer"], 8 * 4096)
        self.assertAlmostEqual(mixtral["active_fraction"], 12_880_191_488 / 46_703_058_944, places=12)
        self.assertAlmostEqual(mixtral["sparsity_ratio"], 46_703_058_944 / 12_880_191_488, places=12)
        self.assertGreater(mixtral["expert_share_of_total"], 0.9)
        self.assertAlmostEqual(mixtral["fp16_total_gib"], 46_703_058_944 * 2 / 1024**3, places=9)
        switch = arch["switch_7b_e8_top1"]
        self.assertLess(switch["active_params"], mixtral["active_params"])
        self.assertLess(switch["active_fraction"], 0.2)

    def test_expert_sweep(self):
        eff = exp.efficiency_experiment()
        sweep = eff["expert_sweep"]
        valid = sum(1 for e in exp.EFF_SWEEP_EXPERTS for k in exp.EFF_SWEEP_TOP_K if k <= e)
        self.assertEqual(len(sweep), valid)
        top1 = [row for row in sweep if row["top_k"] == 1]
        self.assertEqual([row["num_experts"] for row in top1], list(exp.EFF_SWEEP_EXPERTS))
        for a, b in zip(top1, top1[1:]):
            self.assertGreater(a["active_fraction"], b["active_fraction"])
            self.assertLess(a["sparsity_ratio"], b["sparsity_ratio"])
            self.assertLess(a["total_params"], b["total_params"])
        biggest = top1[-1]
        self.assertLess(biggest["active_fraction"], 0.03)
        self.assertGreater(biggest["sparsity_ratio"], 30.0)
        for row in sweep:
            self.assertLessEqual(row["active_params"], row["total_params"])
            if row["top_k"] < row["num_experts"]:
                self.assertLess(row["active_params"], row["total_params"])
            else:
                self.assertEqual(row["active_params"], row["total_params"])
            self.assertGreater(row["dispatch_bytes_per_token_one_way"], 0)

    def test_capacity_table_and_dispatch(self):
        eff = exp.efficiency_experiment()
        table = {(r["num_tokens"], r["capacity_factor"]): r for r in eff["capacity_table"]}
        self.assertEqual(table[(1024, 1.0)]["capacity"], 256)
        self.assertAlmostEqual(table[(1024, 1.0)]["fill_ratio"], 1.0, places=12)
        self.assertEqual(table[(1024, 1.25)]["capacity"], 320)
        self.assertAlmostEqual(table[(1024, 1.25)]["fill_ratio"], 0.8, places=12)
        self.assertEqual(table[(8192, 1.0)]["capacity"], 2048)
        dispatch = eff["mixtral_dispatch"]
        self.assertEqual(dispatch["dispatch_kib_per_token_per_layer_one_way"], 16.0)
        self.assertEqual(dispatch["dispatch_kib_per_token_one_way"], 512.0)
        self.assertEqual(dispatch["dispatch_kib_per_token_roundtrip"], 1024.0)
        self.assertEqual(dispatch["hidden_kib_per_token_per_layer"], 8.0)
        self.assertEqual(dispatch["batch_1024_one_way_mib"], 512.0)


class TestSavedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = os.path.join(os.path.dirname(os.path.abspath(exp.__file__)), "results", "day16_results.json")
        if os.path.exists(cls.path):
            with open(cls.path, encoding="utf-8") as handle:
                cls.data = json.load(handle)
        else:
            cls.data = None

    def setUp(self):
        if self.data is None:
            self.skipTest("day16_results.json 이 아직 없습니다 — experiment.py를 먼저 실행하세요")

    def test_meta_and_keys(self):
        data = self.data
        self.assertEqual(data["meta"]["day"], 16)
        for key in ("routing_basics", "aux_loss", "capacity", "training", "efficiency"):
            self.assertIn(key, data)
        text = json.dumps(data)
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)

    def test_routing_and_aux(self):
        rb = self.data["routing_basics"]
        self.assertEqual([r["top_k"] for r in rb["by_top_k"]], [1, 2, 4])
        self.assertEqual(len(rb["skew_sweep"]), 8)
        self.assertAlmostEqual(rb["zero_gate"]["aux"], 1.0, places=9)
        self.assertEqual(rb["zero_gate"]["shares"][0], 1.0)
        aux = self.data["aux_loss"]
        patterns = {r["name"]: r for r in aux["patterns"]}
        self.assertAlmostEqual(patterns["collapsed_both"]["aux"], 8.0, places=9)
        self.assertAlmostEqual(patterns["concentrated_assign_split_prob"]["aux"], 4.0, places=9)
        self.assertAlmostEqual(aux["final_aux"], 1.0, places=3)
        self.assertLess(aux["final_share0"], 0.2)

    def test_capacity(self):
        cap = self.data["capacity"]
        orth = {r["num_tokens"]: r for r in cap["gates"]["orthogonal"]}
        for n in (256, 1024, 4096, 16384):
            self.assertIn(n, orth)
        d1024 = orth[1024]["drops"][0]
        self.assertAlmostEqual(d1024["capacity_factor"], 1.0, places=12)
        self.assertEqual(d1024["capacity"], 128)
        self.assertGreater(d1024["theory_drop_rate"], 0.01)
        self.assertLess(d1024["drop_rate"], 0.08)
        # N이 커지면 버림률이 줄어든다
        self.assertGreater(orth[256]["drops"][0]["drop_rate"], orth[16384]["drops"][0]["drop_rate"])
        skew = {r["num_tokens"]: r for r in cap["gates"]["skew"]}
        self.assertGreater(skew[1024]["drops"][0]["drop_rate"], 0.2)
        self.assertEqual(len(cap["policies"]), 3)
        self.assertEqual(len(cap["expert_choice"]), 3)

    def test_training(self):
        tr = self.data["training"]
        self.assertEqual(
            [c["name"] for c in tr["configs"]],
            [
                "dense_h16",
                "dense_h32",
                "moe_top1_a0",
                "moe_top1_a0.01",
                "moe_top1_a0.05",
                "moe_top1_a0.2",
                "moe_top2_a0.05",
            ],
        )
        self.assertEqual(
            [c["name"] for c in tr["collapsed_configs"]],
            ["collapsed_a0", "collapsed_a0.01", "collapsed_a0.05", "collapsed_a0.2"],
        )
        cfg = {c["name"]: c for c in tr["configs"]}
        self.assertEqual(cfg["dense_h16"]["total_params"], 280)
        self.assertEqual(cfg["dense_h32"]["total_params"], 552)
        self.assertEqual(cfg["moe_top1_a0"]["total_params"], 880)
        self.assertEqual(cfg["moe_top1_a0"]["active_params"], 244)
        self.assertEqual(cfg["moe_top2_a0.05"]["active_params"], 456)
        self.assertEqual(len(cfg["moe_top1_a0.05"]["curve_mean"]), 7)  # 0,50,...,300
        # MoE가 같은 활성 파라미터 예산의 dense보다 낮은 MSE
        self.assertLess(cfg["moe_top1_a0.01"]["mse_mean"], cfg["dense_h16"]["mse_mean"])
        self.assertLess(cfg["moe_top2_a0.05"]["mse_mean"], cfg["dense_h32"]["mse_mean"])
        # 붕괴 초기화: aux 없이 두면 붕괴 유지 (NMI 낮음), aux 0.05는 회복
        coll = {c["name"]: c for c in tr["collapsed_configs"]}
        self.assertLess(coll["collapsed_a0"]["nmi_mean"], 0.3)
        self.assertLess(coll["collapsed_a0"]["perm_accuracy_mean"], 0.45)
        self.assertGreater(coll["collapsed_a0"]["aux_mean"], 2.0)
        self.assertGreater(coll["collapsed_a0.05"]["nmi_mean"], coll["collapsed_a0"]["nmi_mean"])
        self.assertLess(coll["collapsed_a0.05"]["aux_mean"], 1.1)
        self.assertLess(coll["collapsed_a0.05"]["mse_mean"], coll["collapsed_a0"]["mse_mean"])
        self.assertGreater(coll["collapsed_a0"]["purity_mean"], 0.8)  # 순도만 보면 속는다

        self.assertEqual(tr["heatmap_config"], "moe_top1_a0.05")
        self.assertEqual(len(tr["heatmap_confusion"]), 4)
        self.assertEqual(sum(sum(r) for r in tr["heatmap_confusion"]), 400)

    def test_efficiency(self):
        eff = self.data["efficiency"]
        arch = {row["key"]: row for row in eff["architectures"]}
        self.assertEqual(arch["llama_7b_dense"]["total_params"], 6_738_681_856)
        self.assertEqual(arch["mixtral_8x7b"]["total_params"], 46_703_058_944)
        self.assertEqual(arch["mixtral_8x7b"]["active_params"], 12_880_191_488)
        self.assertEqual(len(eff["expert_sweep"]), 20)
        self.assertEqual(len(eff["capacity_table"]), 4)

    def test_figures_exist_and_nonempty(self):
        figure_dir = os.path.join(os.path.dirname(os.path.abspath(exp.__file__)), "figures")
        for name in ("day16_moe_routing_load.png", "day16_moe_specialization_efficiency.png"):
            path = os.path.join(figure_dir, name)
            self.assertTrue(os.path.exists(path), f"그림이 없습니다: {path}")
            self.assertGreater(os.path.getsize(path), 50_000)
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(8), b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
