"""Day 13 - 실험 도우미 · 네 실험 함수(축소 설정) · 저장 JSON/그림 검증 테스트.

    python3 -m pytest day13 -q
    python3 -m unittest discover -s day13 -t . -v
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

try:  # 패키지로 import 될 때
    from . import experiment as exp
    from . import scheduler as sc
except ImportError:  # 폴더 안에서 단독 실행될 때
    import experiment as exp  # type: ignore[no-redef]
    import scheduler as sc  # type: ignore[no-redef]


class TestHelpers(unittest.TestCase):
    def test_mean_and_median(self):
        self.assertEqual(exp.mean([2.0, 4.0]), 3.0)
        self.assertEqual(exp.median_length([3, 1, 2]), 2.0)
        self.assertEqual(exp.median_length([4, 1, 3, 2]), 2.5)
        with self.assertRaises(ValueError):
            exp.mean([])
        with self.assertRaises(ValueError):
            exp.median_length([])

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
        self.assertAlmostEqual(cleaned["a"], 1.23457, places=6)
        self.assertAlmostEqual(cleaned["b"][0], 0.000123457, places=12)
        self.assertEqual(cleaned["b"][1], 2)
        self.assertEqual(cleaned["c"], [1.0, 0.0])
        self.assertIsNone(cleaned["d"])
        self.assertIsNone(cleaned["e"])
        self.assertIs(cleaned["f"], True)
        self.assertIsNone(cleaned["g"])
        self.assertEqual(cleaned["h"], "text")

    def test_save_and_load_roundtrip(self):
        data = {"meta": {"day": 13}, "x": [1.23456789, float("nan"), None, True]}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "results.json")
            saved = exp.save_results(data, path)
            self.assertEqual(saved, path)
            self.assertTrue(os.path.exists(path))
            with open(path, encoding="utf-8") as handle:
                loaded = json.load(handle)
            self.assertEqual(loaded["meta"]["day"], 13)
            self.assertIsNone(loaded["x"][1])
            self.assertIs(loaded["x"][3], True)
            self.assertEqual(exp.load_results(path)["x"][2], None)


class TestPagedMemoryExperiment(unittest.TestCase):
    def _run(self, seed=5):
        return exp.paged_memory_experiment(
            n_requests=12, median=12.0, sigma=0.6, low=4, high=32, max_len=32,
            block_sizes=(1, 4, 16), seed=seed,
        )

    def test_structure_and_accounting(self):
        result = self._run()
        self.assertEqual(result["config"]["n_requests"], 12)
        workload = result["workload"]
        total = workload["total_tokens"]
        self.assertEqual(workload["pool_slots"], 12 * 32)
        self.assertGreaterEqual(workload["min_length"], 4)
        self.assertLessEqual(workload["max_length"], 32)
        self.assertEqual(workload["pool_slots"], 384)
        naive_max = result["naive"]["max_len"]
        self.assertEqual(naive_max["allocated_slots"], 384)
        self.assertAlmostEqual(naive_max["utilization"], total / 384, places=12)
        self.assertAlmostEqual(naive_max["waste_fraction"], 1.0 - total / 384, places=12)
        naive_p95 = result["naive"]["p95"]
        self.assertEqual(naive_p95["allocated_slots"], 12 * naive_p95["reservation_slots_per_request"])
        self.assertGreater(naive_p95["reservation_slots_per_request"], 0)
        self.assertAlmostEqual(naive_p95["utilization"], total / naive_p95["allocated_slots"], places=12)

        rows = {row["block_size"]: row for row in result["paged"]}
        self.assertEqual(sorted(rows), [1, 4, 16])
        for block_size, row in rows.items():
            self.assertEqual(row["allocated_slots"], row["used_blocks"] * block_size)
            self.assertEqual(row["internal_fragmentation_slots"], row["allocated_slots"] - total)
            self.assertAlmostEqual(row["utilization"], total / row["allocated_slots"], places=12)
            self.assertAlmostEqual(row["waste_fraction"], 1.0 - row["utilization"], places=12)
            self.assertAlmostEqual(row["pool_fraction"], row["allocated_slots"] / 384, places=12)
            self.assertEqual(row["block_table_entries_total"], row["used_blocks"])
            self.assertEqual(row["used_blocks"], sum(math.ceil(x / block_size) for x in self._lengths()))
        self.assertEqual(rows[1]["internal_fragmentation_slots"], 0)
        self.assertGreaterEqual(rows[16]["internal_fragmentation_slots"], 0)
        self.assertLessEqual(rows[16]["utilization"], 1.0)

    def _lengths(self):
        return sc.lognormal_lengths(12, 5, median=12.0, sigma=0.6, low=4, high=32)

    def test_deterministic(self):
        self.assertEqual(self._run(seed=5), self._run(seed=5))
        self.assertNotEqual(self._run(seed=5)["workload"]["sample_lengths"], self._run(seed=6)["workload"]["sample_lengths"])


class TestPrefixSharingExperiment(unittest.TestCase):
    def _run(self):
        return exp.prefix_sharing_experiment(
            block_size=8, n_list=(1, 4, 8), prefix_lengths=(0, 16, 32), suffix=8,
            cow_prompt_len=21, cow_gen_len=12, cow_branches=(1, 2, 4),
        )

    def test_sharing_rows(self):
        result = self._run()
        rows = result["sharing"]
        self.assertEqual(len(rows), 3 * 3)
        for row in rows:
            self.assertEqual(row["block_size"], 8)
            self.assertLessEqual(row["with_sharing_blocks"], row["without_sharing_blocks"])
            self.assertAlmostEqual(
                row["saving_fraction"],
                1.0 - row["with_sharing_blocks"] / row["without_sharing_blocks"],
                places=12,
            )
            if row["prefix_tokens"] == 0:
                self.assertEqual(row["saved_blocks"], 0)
                self.assertEqual(row["saving_fraction"], 0.0)
            elif row["n_requests"] == 1:
                self.assertEqual(row["saving_fraction"], 0.0)  # 갈래가 하나면 공유할 대상이 없다
            else:
                self.assertGreater(row["saved_blocks"], 0)
            if row["prefix_tokens"] % 8 == 0:
                expected = math.ceil(row["prefix_tokens"] / 8) + row["n_requests"] * math.ceil(row["suffix_tokens"] / 8)
                self.assertEqual(row["with_sharing_blocks"], expected)
            self.assertEqual(
                row["without_sharing_blocks"],
                row["n_requests"] * math.ceil((row["prefix_tokens"] + row["suffix_tokens"]) / 8),
            )

    def test_cow_rows(self):
        result = self._run()
        cow = result["cow"]
        self.assertEqual([row["branches"] for row in cow], [1, 2, 4])
        offset = 21 % 8  # 5
        for row in cow:
            k = row["branches"]
            self.assertEqual(row["partial_offset"], offset)
            self.assertEqual(row["independent_blocks"], k * math.ceil((21 + 12) / 8))
            self.assertTrue(row["matches_theoretical_min"])
            self.assertEqual(row["fork_cow_blocks"], row["theoretical_min_blocks"])
            self.assertEqual(row["shared_full_prefix_blocks"], 21 // 8)
            # 첫 갈래가 COW하면 마지막 남은 참조는 복사 없이 쓰므로 복사 횟수는 k−1
            self.assertEqual(row["cow_copies_total"], max(k - 1, 0))
            self.assertEqual(row["tokens_copied_total"], max(k - 1, 0) * offset)
            self.assertGreaterEqual(row["saving_fraction"], 0.0)
            if k == 1:
                self.assertEqual(row["saved_blocks"], 0)
            else:
                self.assertGreater(row["saved_blocks"], 0)
            if 21 // 8 > 0:
                self.assertEqual(row["shared_full_block_refcount"], k)


class TestAttentionExperiment(unittest.TestCase):
    def test_random_attention_check_small(self):
        result = exp.random_attention_check(head_dim=4, block_sizes=(1, 3, 4), lengths=tuple(range(1, 8)), seed=1)
        self.assertEqual(result["cases"], 3 * 7)
        self.assertLess(result["max_abs_error"], 1e-12)
        self.assertEqual(result["exact_equality_cases"], result["cases"])
        poisoned = sum(1 for b in (1, 3, 4) for n in range(1, 8) if n % b != 0)
        self.assertEqual(result["poisoned_cases"], poisoned)
        self.assertIsNone(result["worst_case"])

    def test_minigpt_equivalence_small(self):
        result = exp.minigpt_equivalence_experiment(
            block_sizes=(1, 3, 8), steps=4, prompt_lengths=(1, 4), prompt_seed=7,
        )
        self.assertEqual(result["token_sequence_mismatches"], 0)
        self.assertLess(result["max_logit_abs_error"], 1e-9)
        # 비교 횟수 = 프롬프트별 (prompt 길이 + steps) × 블록 크기 수
        expected_comparisons = ((1 + 4) + (4 + 4)) * 3
        self.assertEqual(result["logit_comparisons"], expected_comparisons)
        self.assertEqual(len(result["sample_generations"]), 2)
        for entry in result["sample_generations"]:
            self.assertEqual(entry["dense_tokens"], entry["paged_tokens"])
            self.assertEqual(len(entry["dense_tokens"]), 4)

    def test_prefix_fork_equivalence_small(self):
        result = exp.prefix_fork_equivalence_experiment(
            block_sizes=(2, 4, 8, 16), prompt_length=5, prompt_seed=11, steps=4,
        )
        self.assertLess(result["overall_max_logit_abs_error"], 1e-9)
        by_size = {row["block_size"]: row for row in result["by_block_size"]}
        self.assertEqual(sorted(by_size), [2, 4, 8, 16])
        for block_size, row in by_size.items():
            self.assertLess(row["max_logit_abs_error"], 1e-9)
            self.assertEqual(row["cow_copies_total"], 2)  # 두 갈래가 각각 1회
            self.assertEqual(row["tokens_copied_total"], 2 * (5 % block_size))
            self.assertEqual(row["root_prefix_length"], 5)


class TestBatchingExperiment(unittest.TestCase):
    def _run(self):
        return exp.batching_experiment(
            n_offline=16, max_batches=(1, 4, 16), median=30.0, sigma=0.7, low=2, high=80, seed=7,
            focus_batch=4, online_max_batch=4, online_horizon=200, online_load=0.8,
            online_arrival_seed=5, online_length_seed=6, online_curve_stride=25,
        )

    def test_offline_sweep(self):
        result = self._run()
        workload = result["offline_workload"]
        total = workload["total_tokens"]
        self.assertEqual(total, sum(sc.lognormal_lengths(16, 7, median=30.0, sigma=0.7, low=2, high=80)))
        rows = result["offline_sweep"]
        self.assertEqual([row["max_batch"] for row in rows], [1, 4, 16])
        self.assertEqual(len(rows), 3)
        for row in rows:
            s, c = row["static"], row["continuous"]
            self.assertEqual(s["total_tokens"], total)
            self.assertEqual(c["total_tokens"], total)
            self.assertEqual(s["completed"], 16)
            self.assertEqual(c["completed"], 16)
            self.assertEqual(row["ideal_steps"], max(math.ceil(total / row["max_batch"]), workload["max_length"]))
            self.assertGreaterEqual(s["steps"], row["ideal_steps"])
            self.assertGreaterEqual(c["steps"], row["ideal_steps"])
            self.assertLessEqual(c["steps"], s["steps"])
            self.assertAlmostEqual(s["throughput_tokens_per_step"], total / s["steps"], places=9)
            self.assertAlmostEqual(s["slot_occupancy"], total / (s["steps"] * row["max_batch"]), places=9)
            self.assertGreaterEqual(c["slot_occupancy"], s["slot_occupancy"] - 1e-12)
            self.assertGreaterEqual(s["mean_latency"], workload["mean_length"])
            self.assertGreaterEqual(c["mean_latency"], workload["mean_length"])
        # B=1과 B=n(=16)에서는 두 정책이 같다
        self.assertEqual(rows[0]["static"]["steps"], rows[0]["continuous"]["steps"])
        self.assertEqual(rows[2]["static"]["steps"], rows[2]["continuous"]["steps"])
        # 가운데(B=4)에서는 continuous가 strict하게 빠르거나 같아야 한다
        self.assertLessEqual(rows[1]["continuous"]["steps"], rows[1]["static"]["steps"])

    def test_focus_block(self):
        result = self._run()
        focus = result["focus"]
        self.assertEqual(focus["max_batch"], 4)
        self.assertEqual(len(focus["static_latencies"]), 16)
        self.assertEqual(len(focus["continuous_latencies"]), 16)
        self.assertEqual(len(focus["static"]), 9)
        self.assertEqual(focus["static"][0]["percentile"], 0.0)
        self.assertEqual(focus["static"][-1]["percentile"], 1.0)
        lat = focus["static"]
        self.assertEqual([p["latency"] for p in lat], sorted(p["latency"] for p in lat))
        self.assertIn("mean_latency", focus["static_summary"])
        self.assertIn("mean_latency", focus["continuous_summary"])

    def test_online(self):
        result = self._run()
        online = result["online"]
        cfg = online["config"]
        self.assertGreater(cfg["n_requests"], 0)
        self.assertAlmostEqual(cfg["actual_load"], cfg["rate_per_step"] * cfg["mean_length"] / cfg["max_batch"], places=9)
        self.assertTrue(0 <= cfg["first_arrival"] < cfg["last_arrival"] < cfg["horizon_steps"])
        for policy in ("static", "continuous"):
            entry = online[policy]
            self.assertEqual(entry["completed"], cfg["n_requests"])
            self.assertGreater(entry["total_tokens"], 0)
        self.assertEqual(online["static"]["total_tokens"], online["continuous"]["total_tokens"])
        self.assertLessEqual(online["continuous"]["steps"], online["static"]["steps"])
        self.assertGreaterEqual(online["continuous"]["slot_occupancy"], online["static"]["slot_occupancy"])
        for policy in ("static", "continuous"):
            curve = online[f"{policy}_curve"]
            counts = [c for _, c in curve]
            steps = [s for s, _ in curve]
            self.assertEqual(curve[0], (0, 0))
            self.assertEqual(curve[-1], (online[policy]["steps"], cfg["n_requests"]))
            self.assertEqual(counts, sorted(counts))
            self.assertEqual(steps, sorted(steps))
            self.assertEqual(len(set(steps)), len(steps))

    def test_deterministic(self):
        self.assertEqual(self._run(), self._run())


class TestSavedResults(unittest.TestCase):
    def test_results_file_and_figures(self):
        self.assertTrue(os.path.exists(exp.RESULT_PATH), f"결과 JSON이 없습니다: {exp.RESULT_PATH}")
        data = exp.load_results(exp.RESULT_PATH)
        self.assertEqual(data["meta"]["day"], 13)
        for key in ("paged_memory", "prefix_sharing", "attention", "batching"):
            self.assertIn(key, data)
        # [1]
        mem = data["paged_memory"]
        self.assertEqual(len(mem["paged"]), len(mem["config"]["block_sizes"]))
        self.assertLess(mem["naive"]["max_len"]["utilization"], 0.5)
        for row in mem["paged"]:
            self.assertAlmostEqual(row["utilization"], 1.0 - row["waste_fraction"], places=5)
            self.assertLessEqual(row["utilization"], 1.0)
        self.assertGreater(next(r for r in mem["paged"] if r["block_size"] == 16)["utilization"], 0.9)
        # [2]
        self.assertEqual(len(data["prefix_sharing"]["sharing"]), len(data["prefix_sharing"]["config"]["n_list"]) * len(data["prefix_sharing"]["config"]["prefix_lengths"]))
        self.assertTrue(all(row["matches_theoretical_min"] for row in data["prefix_sharing"]["cow"]))
        # [3]
        self.assertEqual(data["attention"]["random"]["max_abs_error"], 0.0)
        self.assertEqual(data["attention"]["minigpt"]["token_sequence_mismatches"], 0)
        self.assertEqual(data["attention"]["minigpt"]["max_logit_abs_error"], 0.0)
        self.assertEqual(data["attention"]["prefix_fork"]["overall_max_logit_abs_error"], 0.0)
        # [4]
        batching = data["batching"]
        self.assertEqual(len(batching["offline_sweep"]), 8)
        self.assertEqual(batching["focus"]["max_batch"], 16)
        self.assertEqual(len(batching["focus"]["static_latencies"]), batching["config"]["n_offline"])
        self.assertEqual(batching["online"]["static"]["completed"], batching["online"]["config"]["n_requests"])
        self.assertEqual(batching["online"]["continuous"]["completed"], batching["online"]["config"]["n_requests"])
        self.assertLess(batching["online"]["continuous"]["steps"], batching["online"]["static"]["steps"])
        self.assertGreater(batching["online"]["continuous"]["throughput_tokens_per_step"], batching["online"]["static"]["throughput_tokens_per_step"])

    def test_figures_exist_and_nonempty(self):
        figure_dir = os.path.join(os.path.dirname(os.path.abspath(exp.__file__)), "figures")
        for name in ("day13_paged_memory.png", "day13_continuous_batching.png"):
            path = os.path.join(figure_dir, name)
            self.assertTrue(os.path.exists(path), f"그림이 없습니다: {path}")
            self.assertGreater(os.path.getsize(path), 50_000)
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(8), b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
