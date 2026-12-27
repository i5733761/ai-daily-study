"""Day 14 - IO 산술 모델 테스트: SRAM 타일 예산 · 타일 스케줄 · HBM 트래픽 · 작업 공간.

    python3 -m pytest day14 -q
    python3 -m unittest discover -s day14 -t . -v
"""

from __future__ import annotations

import math
import unittest

try:  # 패키지로 import 될 때
    from . import io_model as io
except ImportError:  # 폴더 안에서 단독 실행될 때
    import io_model as io  # type: ignore[no-redef]


class TestSramBudget(unittest.TestCase):
    def test_sram_tile_bytes_formula(self):
        # (2·Bq·d + 2·Bk·d + Bq·Bk) · 2 bytes
        self.assertEqual(io.sram_tile_bytes(64, 64, 128), (2 * 64 * 128 + 2 * 64 * 128 + 64 * 64) * 2)
        self.assertEqual(io.sram_tile_bytes(64, 64, 128), 73728)  # 72 KiB
        self.assertEqual(io.sram_tile_bytes(128, 128, 64), 98304)  # 96 KiB
        self.assertEqual(io.sram_tile_bytes(4, 4, 2), (16 + 16 + 16) * 2)
        self.assertEqual(io.sram_tile_bytes(4, 4, 2, elem_bytes=4), 48 * 4)

    def test_sram_tile_bytes_validation(self):
        for bad in (0, -1, 1.5, True, "4"):
            with self.assertRaises(io.FlashAttentionError):
                io.sram_tile_bytes(bad, 4, 4)  # type: ignore[arg-type]
            with self.assertRaises(io.FlashAttentionError):
                io.sram_tile_bytes(4, bad, 4)  # type: ignore[arg-type]
            with self.assertRaises(io.FlashAttentionError):
                io.sram_tile_bytes(4, 4, bad)  # type: ignore[arg-type]
            with self.assertRaises(io.FlashAttentionError):
                io.sram_tile_bytes(4, 4, 4, elem_bytes=bad)  # type: ignore[arg-type]

    def test_tile_fits_sram_boundary(self):
        self.assertTrue(io.tile_fits_sram(64, 64, 128, sram_bytes=73728))
        self.assertFalse(io.tile_fits_sram(64, 64, 128, sram_bytes=73727))
        self.assertTrue(io.tile_fits_sram(128, 128, 64, sram_bytes=102400))
        self.assertFalse(io.tile_fits_sram(128, 128, 64, sram_bytes=98303))
        with self.assertRaises(io.FlashAttentionError):
            io.tile_fits_sram(4, 4, 4, sram_bytes=0)

    def test_max_square_tile_default_budget(self):
        self.assertEqual(io.SRAM_BUDGET_BYTES, 102400)
        self.assertEqual(io.max_square_tile(64), 128)
        self.assertEqual(io.max_square_tile(128), 64)
        self.assertEqual(io.max_square_tile(32), 128)
        for d, b in ((64, 128), (128, 64), (32, 128)):
            self.assertTrue(io.tile_fits_sram(b, b, d))
            self.assertFalse(io.tile_fits_sram(b * 2, b * 2, d))

    def test_max_square_tile_custom_budget_and_errors(self):
        # 예산 1024 B, d=16, 2 B: (4·B·16 + B²)·2 ≤ 1024 → B=4 (272·2=544 ≤ 1024), B=8 (576·2=1152 > 1024)
        self.assertEqual(io.max_square_tile(16, sram_bytes=1024), 4)
        with self.assertRaises(io.FlashAttentionError):
            io.max_square_tile(16, sram_bytes=1)
        with self.assertRaises(io.FlashAttentionError):
            io.max_square_tile(0)
        with self.assertRaises(io.FlashAttentionError):
            io.max_square_tile(16, sram_bytes=0)


class TestTileSchedule(unittest.TestCase):
    def test_non_causal(self):
        sched = io.tile_schedule(10, 10, 4, 4)
        self.assertEqual(sched["tiles_grid"], 9)
        self.assertEqual(sched["tiles_computed"], 9)
        self.assertEqual(sched["tiles_skipped"], 0)
        self.assertEqual(sched["tiles_partial"], 0)
        self.assertEqual(sched["computed_elements"], 100)
        self.assertEqual(sched["valid_elements"], 100)

    def test_non_causal_rectangular(self):
        sched = io.tile_schedule(10, 7, 4, 3)
        self.assertEqual(sched["tiles_grid"], 3 * 3)
        self.assertEqual(sched["tiles_computed"], 9)
        self.assertEqual(sched["computed_elements"], 10 * 7)
        self.assertEqual(sched["valid_elements"], 10 * 7)

    def test_causal_hand_computed(self):
        sched = io.tile_schedule(8, 8, 4, 4, causal=True)
        self.assertEqual(sched["tiles_grid"], 4)
        self.assertEqual(sched["tiles_computed"], 3)
        self.assertEqual(sched["tiles_skipped"], 1)
        self.assertEqual(sched["tiles_partial"], 2)
        self.assertEqual(sched["computed_elements"], 48)
        self.assertEqual(sched["valid_elements"], 36)

    def test_causal_large(self):
        sched = io.tile_schedule(1024, 1024, 64, 64, causal=True)
        self.assertEqual(sched["tiles_grid"], 256)
        self.assertEqual(sched["tiles_computed"], 136)  # 1+2+…+16
        self.assertEqual(sched["tiles_skipped"], 120)
        self.assertEqual(sched["tiles_partial"], 16)
        self.assertEqual(sched["computed_elements"], 136 * 64 * 64)
        self.assertEqual(sched["valid_elements"], 1024 * 1025 // 2)
        self.assertAlmostEqual(sched["tiles_computed"] / sched["tiles_grid"], 136 / 256, places=12)

    def test_causal_non_square_blocks(self):
        sched = io.tile_schedule(12, 12, 5, 3, causal=True)
        # 질의 블록 [0..4]: 키 0..2 타일만 (k_start=0 ≤ 4), [3..5]는 k_start=3 ≤ 4 → 포함
        # 질의 [5..9]: k_start 0,3,6,9? 9 ≤ 9 → 4타일. 질의 [10..11]: k_start 0,3,6,9 (12 > 11 제외) → 4타일
        # 직접 세어 본다: q0 [0,4]: k0(0..2) k1(3..5) → 2 ; q1 [5,9]: k0..k3(9..11) → 4 ; q2 [10,11]: k0..k3 → 4
        self.assertEqual(sched["tiles_computed"], 10)
        self.assertEqual(sched["tiles_grid"], 3 * 4)
        self.assertEqual(sched["tiles_skipped"], 2)
        self.assertEqual(sched["valid_elements"], 12 * 13 // 2)

    def test_validation(self):
        with self.assertRaises(io.FlashAttentionError):
            io.tile_schedule(0, 4, 2, 2)
        with self.assertRaises(io.FlashAttentionError):
            io.tile_schedule(4, 4, 0, 2)
        with self.assertRaises(io.FlashAttentionError):
            io.tile_schedule(4, 5, 2, 2, causal=True)
        with self.assertRaises(io.FlashAttentionError):
            io.tile_schedule(4, 4, 2, 2, causal=1)  # type: ignore[arg-type]


class TestStandardIO(unittest.TestCase):
    def test_self_attention_total(self):
        n, d = 1024, 64
        res = io.standard_io_bytes(n, n, d)
        eb = io.FP16_BYTES
        self.assertEqual(res["q_read_bytes"], n * d * eb)
        self.assertEqual(res["kv_read_bytes"], 2 * n * d * eb)
        self.assertEqual(res["score_matrix_read_bytes"], 2 * n * n * eb)
        self.assertEqual(res["score_matrix_write_bytes"], 2 * n * n * eb)
        self.assertEqual(res["o_write_bytes"], n * d * eb)
        self.assertEqual(res["total_elements"], 4 * n * d + 4 * n * n)
        self.assertEqual(res["total_bytes"], (4 * n * d + 4 * n * n) * eb)
        self.assertEqual(res["read_bytes"] + res["write_bytes"], res["total_bytes"])

    def test_cross_attention_total(self):
        n_q, n_k, d = 5, 7, 3
        res = io.standard_io_bytes(n_q, n_k, d)
        self.assertEqual(res["total_elements"], 2 * n_q * d + 2 * n_k * d + 4 * n_q * n_k)

    def test_elem_bytes_and_validation(self):
        res = io.standard_io_bytes(8, 8, 2, elem_bytes=4)
        res2 = io.standard_io_bytes(8, 8, 2)
        self.assertEqual(res["total_bytes"], 2 * res2["total_bytes"])
        with self.assertRaises(io.FlashAttentionError):
            io.standard_io_bytes(0, 8, 2)
        with self.assertRaises(io.FlashAttentionError):
            io.standard_io_bytes(8, 8, 2, elem_bytes=0)


class TestFlashIO(unittest.TestCase):
    def test_non_causal_formula(self):
        n, d, b = 4096, 128, 64
        res = io.flash_io_bytes(n, n, d, b, b)
        eb = 2
        blocks = n // b
        # Q 한 번 + O 한 번 + K,V를 질의 타일마다 다시 (blocks 번)
        expected_elems = 2 * n * d + 2 * n * d * blocks
        self.assertEqual(res["total_elements"], expected_elems)
        self.assertEqual(res["q_read_bytes"], n * d * eb)
        self.assertEqual(res["o_write_bytes"], n * d * eb)
        self.assertEqual(res["kv_read_bytes"], 2 * n * d * blocks * eb)
        self.assertEqual(res["kv_block_loads"], 2 * blocks * blocks)
        self.assertEqual(res["total_bytes"], expected_elems * eb)

    def test_causal_small_hand_computed(self):
        n, d, b = 8, 2, 4
        res = io.flash_io_bytes(n, n, d, b, b, causal=True)
        # 질의 타일 [0..3] → 키 4개, [4..7] → 키 8개 → 열 합 12
        self.assertEqual(res["total_elements"], 8 * 2 + 8 * 2 + 2 * 12 * 2)
        self.assertEqual(res["kv_block_loads"], 2 * (1 + 2))
        self.assertEqual(res["total_bytes"], res["total_elements"] * 2)
        # causal이면 non-causal보다 KV 재읽기가 적다
        full = io.flash_io_bytes(n, n, d, b, b, causal=False)
        self.assertLess(res["kv_read_bytes"], full["kv_read_bytes"])

    def test_smaller_block_reads_kv_more(self):
        n, d = 1024, 64
        big = io.flash_io_bytes(n, n, d, 128, 128)
        small = io.flash_io_bytes(n, n, d, 64, 64)
        self.assertGreater(small["kv_read_bytes"], big["kv_read_bytes"])
        self.assertEqual(small["q_read_bytes"], big["q_read_bytes"])
        self.assertEqual(small["o_write_bytes"], big["o_write_bytes"])

    def test_ratio_d64_block128(self):
        n, d, b = 16384, 64, 128
        std = io.standard_io_bytes(n, n, d)
        fl = io.flash_io_bytes(n, n, d, b, b)
        self.assertAlmostEqual(fl["total_bytes"] / std["total_bytes"], 0.2509, places=3)
        flc = io.flash_io_bytes(n, n, d, b, b, causal=True)
        self.assertAlmostEqual(flc["total_bytes"] / std["total_bytes"], 0.1274, places=3)
        # d=128, B=64 은 트래픽 이득이 거의 없다 (비율 ≈ 1)
        std128 = io.standard_io_bytes(n, n, 128)
        fl128 = io.flash_io_bytes(n, n, 128, 64, 64)
        self.assertAlmostEqual(fl128["total_bytes"] / std128["total_bytes"], 0.996, places=2)
        self.assertLess(fl128["total_bytes"], std128["total_bytes"])

    def test_validation(self):
        with self.assertRaises(io.FlashAttentionError):
            io.flash_io_bytes(8, 8, 2, 0, 2)
        with self.assertRaises(io.FlashAttentionError):
            io.flash_io_bytes(8, 6, 2, 2, 2, causal=True)
        with self.assertRaises(io.FlashAttentionError):
            io.flash_io_bytes(8, 8, 2, 2, 2, causal="yes")  # type: ignore[arg-type]
        with self.assertRaises(io.FlashAttentionError):
            io.flash_io_bytes(8, 8, 2, 2, 2, elem_bytes=0)


class TestWorkspace(unittest.TestCase):
    def test_workspace_sizes(self):
        n = 1024
        self.assertEqual(io.standard_workspace_bytes(n, n), 2 * n * n * 2)
        self.assertEqual(io.flash_tile_workspace_bytes(64, 64), 64 * 64 * 2)
        self.assertEqual(io.flash_tile_workspace_bytes(64, 64), 8192)
        self.assertEqual(io.standard_workspace_bytes(16384, 16384), 1024 ** 3)  # N=16384 → 1 GiB (S+P, fp16)
        with self.assertRaises(io.FlashAttentionError):
            io.standard_workspace_bytes(0, 4)
        with self.assertRaises(io.FlashAttentionError):
            io.flash_tile_workspace_bytes(4, 0)

    def test_unit_helpers(self):
        self.assertEqual(io.mib(1024 * 1024), 1.0)
        self.assertEqual(io.gib(1024 ** 3), 1.0)
        self.assertEqual(io.ceil_div(10, 4), 3)
        self.assertEqual(io.ceil_div(8, 4), 2)
        self.assertEqual(io.ceil_div(0, 4), 0)
        self.assertAlmostEqual(io.asymptotic_ratio(64, 128), 0.25)
        self.assertEqual(io.asymptotic_ratio(128, 64), 1.0)
        self.assertAlmostEqual(io.asymptotic_ratio(128, 128), 0.5)
        with self.assertRaises(io.FlashAttentionError):
            io.asymptotic_ratio(0, 64)
        with self.assertRaises(io.FlashAttentionError):
            io.asymptotic_ratio(64, 0)

    def test_harmonic(self):
        self.assertEqual(io.harmonic(1), 1.0)
        self.assertEqual(io.harmonic(2), 1.5)
        self.assertAlmostEqual(io.harmonic(4), 1 + 0.5 + 1 / 3 + 0.25, places=15)
        self.assertAlmostEqual(io.harmonic(512), math.log(512) + 0.5772156649, places=2)
        with self.assertRaises(io.FlashAttentionError):
            io.harmonic(0)


if __name__ == "__main__":
    unittest.main()
