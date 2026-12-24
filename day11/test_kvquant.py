"""Day 11 - 양자화 핵심(균일 양자화·블록 배치·오차 지표·QuantizedKVCache·저장량 공식) 단위 테스트.

    python3 -m pytest day11 -q
    python3 -m unittest discover -s day11 -t . -v
"""

from __future__ import annotations

import math
import os
import random
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:  # 패키지로 import 될 때
    from . import kvquant as kq
    from .kvquant import (
        QuantError,
        QuantizedKVCache,
        QuantizedMatrix,
        block_count,
        check_matrix,
        dequantize,
        error_summary,
        kv_cache_fp16_bytes,
        kv_cache_quant_bytes,
        max_abs_error,
        mixed_cache_bytes,
        quantize,
        quantize_dequantize,
        relative_frobenius_error,
        sqnr_db,
        storage_bytes,
    )
except ImportError:  # 폴더 안에서 단독 실행될 때
    import kvquant as kq  # type: ignore[no-redef]
    from kvquant import (  # type: ignore[no-redef]
        QuantError,
        QuantizedKVCache,
        QuantizedMatrix,
        block_count,
        check_matrix,
        dequantize,
        error_summary,
        kv_cache_fp16_bytes,
        kv_cache_quant_bytes,
        max_abs_error,
        mixed_cache_bytes,
        quantize,
        quantize_dequantize,
        relative_frobenius_error,
        sqnr_db,
        storage_bytes,
    )

S4_C = {"bits": 4, "mode": "per_channel", "symmetric": True}
S8_T = {"bits": 8, "mode": "per_token", "symmetric": True}


def random_matrix(seed: int, rows: int, cols: int) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def max_abs_diff(a, b) -> float:
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


class TestCheckMatrix(unittest.TestCase):
    def test_accepts_and_copies(self):
        matrix = [[1, 2], [3, 4]]
        out = check_matrix(matrix)
        self.assertEqual(out, [[1.0, 2.0], [3.0, 4.0]])
        out[0][0] = 99.0
        self.assertEqual(matrix[0][0], 1)  # 복사본이므로 원본은 그대로

    def test_rejects_ragged_empty_and_nan(self):
        with self.assertRaises(QuantError):
            check_matrix([])
        with self.assertRaises(QuantError):
            check_matrix([[]])
        with self.assertRaises(QuantError):
            check_matrix([[1.0, 2.0], [3.0]])
        with self.assertRaises(QuantError):
            check_matrix([[float("nan")]])
        with self.assertRaises(QuantError):
            check_matrix([[float("inf")]])
        with self.assertRaises(QuantError):
            check_matrix([[True, False]])
        with self.assertRaises(QuantError):
            check_matrix([1.0, 2.0])  # 1차원

    def test_num_features(self):
        self.assertEqual(check_matrix([[1, 2, 3]], num_features=3), [[1.0, 2.0, 3.0]])
        with self.assertRaises(QuantError):
            check_matrix([[1, 2]], num_features=3)


class TestValidation(unittest.TestCase):
    def test_bits_validation(self):
        for bits in (1, 9, 0, -4, True, 4.0, "4"):
            with self.assertRaises(QuantError):
                quantize([[1.0, 2.0]], bits)  # type: ignore[arg-type]
        for bits in (2, 8):
            qm = quantize([[1.0, 2.0]], bits)
            self.assertEqual(qm.bits, bits)

    def test_mode_validation(self):
        with self.assertRaises(QuantError):
            quantize([[1.0, 2.0]], 4, mode="per_row")
        with self.assertRaises(QuantError):
            quantize([[1.0, 2.0]], 4, mode="per_group_rows")  # group_size 없음
        with self.assertRaises(QuantError):
            quantize([[1.0, 2.0]], 4, mode="per_group_rows", group_size=0)
        with self.assertRaises(QuantError):
            quantize([[1.0, 2.0]], 4, mode="per_token", group_size=2)  # 받지 않는 인자
        with self.assertRaises(QuantError):
            quantize([[1.0, 2.0]], 4, symmetric=1)  # type: ignore[arg-type]

    def test_block_count_validation(self):
        with self.assertRaises(QuantError):
            block_count(0, 4, "per_token")
        with self.assertRaises(QuantError):
            block_count(4, 0, "per_token")
        with self.assertRaises(QuantError):
            block_count(4, 4, "nope")


class TestBlockLayoutAndBytes(unittest.TestCase):
    def test_block_count_modes(self):
        self.assertEqual(block_count(8, 4, "per_tensor"), 1)
        self.assertEqual(block_count(8, 4, "per_token"), 8)
        self.assertEqual(block_count(8, 4, "per_channel"), 4)
        self.assertEqual(block_count(8, 4, "per_group_rows", 2), 16)
        self.assertEqual(block_count(8, 4, "per_group_cols", 2), 16)

    def test_block_count_group_edges(self):
        self.assertEqual(block_count(8, 4, "per_group_rows", 3), 3 * 4)  # ceil(8/3)=3
        self.assertEqual(block_count(8, 4, "per_group_rows", 8), 4)  # = per_channel
        self.assertEqual(block_count(8, 4, "per_group_rows", 100), 4)  # g > rows
        self.assertEqual(block_count(8, 4, "per_group_cols", 4), 8)  # = per_token
        self.assertEqual(block_count(8, 4, "per_group_cols", 100), 8)

    def test_storage_bytes_int4_per_token(self):
        # 8x4 INT4 per-token: 코드 (32*4+7)//8=16B, 스케일 8블록*2B=16B → 32B
        info = storage_bytes(8, 4, 4, "per_token")
        self.assertEqual(info["blocks"], 8)
        self.assertEqual(info["code_bytes"], 16)
        self.assertEqual(info["scale_bytes"], 16)
        self.assertEqual(info["offset_bytes"], 0)
        self.assertEqual(info["total_bytes"], 32)

    def test_storage_bytes_asymmetric_and_aux(self):
        sym = storage_bytes(8, 4, 4, "per_token", None, True, 2)
        asym = storage_bytes(8, 4, 4, "per_token", None, False, 2)
        self.assertEqual(asym["offset_bytes"], 16)
        self.assertEqual(asym["total_bytes"], sym["total_bytes"] + 16)
        aux4 = storage_bytes(8, 4, 4, "per_token", None, True, 4)
        self.assertEqual(aux4["scale_bytes"], 32)
        self.assertEqual(aux4["total_bytes"], 16 + 32)

    def test_storage_bytes_matches_matrix(self):
        x = random_matrix(0, 6, 5)
        for bits, mode, g, sym in (
            (8, "per_token", None, True),
            (4, "per_channel", None, True),
            (4, "per_group_rows", 2, False),
            (4, "per_group_cols", 3, True),
            (2, "per_tensor", None, False),
        ):
            qm = quantize(x, bits, mode=mode, group_size=g, symmetric=sym)
            info = storage_bytes(6, 5, bits, mode, g, sym)
            self.assertEqual(qm.storage_breakdown(), info)
            self.assertEqual(qm.total_bytes(), info["total_bytes"])


class TestQuantizeBasics(unittest.TestCase):
    def test_shapes(self):
        x = random_matrix(1, 4, 3)
        qm = quantize(x, 4, mode="per_token")
        self.assertIsInstance(qm, QuantizedMatrix)
        self.assertEqual(len(qm.codes), 4)
        self.assertEqual(len(qm.codes[0]), 3)
        self.assertEqual(len(qm.scales), 4)
        self.assertEqual(len(qm.scales[0]), 1)
        self.assertIsNone(qm.offsets)
        self.assertEqual(qm.num_scale_blocks, 4)
        self.assertEqual(qm.qmax, 7)
        self.assertEqual(qm.num_levels, 15)

    def test_symmetric_code_range_and_dequant(self):
        x = random_matrix(2, 6, 7)
        qm = quantize(x, 4, mode="per_channel")
        for row in qm.codes:
            for code in row:
                self.assertIsInstance(code, int)
                self.assertGreaterEqual(code, -7)
                self.assertLessEqual(code, 7)
        back = dequantize(qm)
        self.assertEqual(len(back), 6)
        self.assertEqual(len(back[0]), 7)
        # 복원값은 코드*스케일과 정확히 같다
        for i in range(6):
            for j in range(7):
                self.assertAlmostEqual(back[i][j], qm.codes[i][j] * qm.scales[0][j], places=15)

    def test_asymmetric_endpoints(self):
        x = [[-2.0, 0.0, 5.0], [1.0, 2.0, 3.0]]
        qm = quantize(x, 4, mode="per_tensor", symmetric=False)
        flat = [code for row in qm.codes for code in row]
        self.assertEqual(min(flat), 0)
        self.assertEqual(max(flat), 15)
        self.assertAlmostEqual(qm.offsets[0][0], -2.0, places=15)
        back = dequantize(qm)
        self.assertAlmostEqual(back[0][0], -2.0, places=12)
        self.assertAlmostEqual(back[0][2], 5.0, places=12)
        for row in qm.codes:
            for code in row:
                self.assertGreaterEqual(code, 0)
                self.assertLessEqual(code, 15)

    def test_zero_matrix(self):
        zeros = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        for mode in ("per_tensor", "per_token", "per_channel"):
            qm = quantize(zeros, 4, mode=mode)
            self.assertEqual(qm.codes, [[0] * 3 for _ in range(2)])
            back = dequantize(qm)
            self.assertEqual(back, [[0.0] * 3 for _ in range(2)])
        qm = quantize(zeros, 4, mode="per_token", symmetric=False)
        self.assertEqual(dequantize(qm), [[0.0] * 3 for _ in range(2)])

    def test_constant_matrix_exact(self):
        const = [[2.0, 2.0], [2.0, 2.0]]
        qm = quantize(const, 4, mode="per_tensor")
        self.assertEqual(qm.codes, [[7, 7], [7, 7]])
        self.assertAlmostEqual(qm.scales[0][0], 2.0 / 7.0, places=15)
        back = dequantize(qm)
        self.assertAlmostEqual(max_abs_diff(back, const), 0.0, places=14)

    def test_int8_sqnr_reasonable(self):
        x = random_matrix(3, 8, 16)
        k_hat = quantize_dequantize(x, 8, mode="per_token")
        v_hat = quantize_dequantize(x, 8, mode="per_channel")
        self.assertGreater(sqnr_db(x, k_hat), 35.0)
        self.assertGreater(sqnr_db(x, v_hat), 35.0)
        self.assertLessEqual(max_abs_error(x, k_hat), 0.05)

    def test_int4_sqnr_lower_than_int8(self):
        x = random_matrix(4, 8, 16)
        sq8 = sqnr_db(x, quantize_dequantize(x, 8, mode="per_token"))
        sq4 = sqnr_db(x, quantize_dequantize(x, 4, mode="per_token"))
        self.assertLess(sq4, sq8)
        self.assertGreater(sq4, 10.0)

    def test_scale_equivariance(self):
        x = random_matrix(5, 5, 6)
        doubled = [[2.0 * v for v in row] for row in x]
        a = quantize_dequantize(x, 4, mode="per_token")
        b = quantize_dequantize(doubled, 4, mode="per_token")
        self.assertLess(max_abs_diff(b, [[2.0 * v for v in row] for row in a]), 1e-12)

    def test_single_element_group_exact(self):
        x = random_matrix(6, 5, 4)
        back = quantize_dequantize(x, 4, mode="per_group_rows", group_size=1)
        self.assertLess(max_abs_diff(back, x), 1e-12)

    def test_group_full_equals_endpoints(self):
        x = random_matrix(7, 6, 4)
        ch = quantize_dequantize(x, 4, mode="per_channel")
        gr = quantize_dequantize(x, 4, mode="per_group_rows", group_size=6)
        self.assertEqual(ch, gr)
        tok = quantize_dequantize(x, 4, mode="per_token")
        gc = quantize_dequantize(x, 4, mode="per_group_cols", group_size=4)
        self.assertEqual(tok, gc)

    def test_asym_beats_or_matches_sym_roughly(self):
        # 비대칭은 범위가 넓은 블록에서 같은 비트로 더 촘촘하게 쓸 수 있다
        x = random_matrix(8, 8, 8)
        sym = sqnr_db(x, quantize_dequantize(x, 4, mode="per_token", symmetric=True))
        asym = sqnr_db(x, quantize_dequantize(x, 4, mode="per_token", symmetric=False))
        self.assertGreater(asym, sym)

    def test_quantize_dequantize_matches(self):
        x = random_matrix(9, 3, 5)
        direct = quantize_dequantize(x, 4, mode="per_group_cols", group_size=2, symmetric=False)
        via = dequantize(quantize(x, 4, mode="per_group_cols", group_size=2, symmetric=False))
        self.assertEqual(direct, via)

    def test_dequantize_rejects_non_matrix(self):
        with self.assertRaises(QuantError):
            dequantize([[1.0]])  # type: ignore[arg-type]

    def test_describe_fields(self):
        qm = quantize(random_matrix(10, 4, 4), 4, mode="per_group_rows", group_size=2)
        info = qm.describe()
        self.assertEqual(info["rows"], 4)
        self.assertEqual(info["cols"], 4)
        self.assertEqual(info["bits"], 4)
        self.assertEqual(info["mode"], "per_group_rows")
        self.assertEqual(info["group_size"], 2)
        self.assertEqual(info["num_scale_blocks"], 8)
        self.assertEqual(
            info["total_bytes"],
            info["code_bytes"] + info["scale_bytes"] + info["offset_bytes"],
        )


class TestErrorMetrics(unittest.TestCase):
    def test_sqnr_identical_is_inf(self):
        x = random_matrix(11, 3, 3)
        self.assertEqual(sqnr_db(x, x), math.inf)

    def test_sqnr_known_value(self):
        ref = [[1.0, 2.0]]
        approx = [[1.0, 1.0]]
        self.assertAlmostEqual(sqnr_db(ref, approx), 10.0 * math.log10(5.0), places=12)

    def test_relative_and_max_abs_known(self):
        ref = [[3.0, 4.0]]
        approx = [[0.0, 0.0]]
        self.assertAlmostEqual(relative_frobenius_error(ref, approx), 1.0, places=15)
        self.assertAlmostEqual(max_abs_error(ref, approx), 4.0, places=15)
        approx2 = [[3.0, 3.0]]
        self.assertAlmostEqual(relative_frobenius_error(ref, approx2), 0.2, places=15)
        self.assertAlmostEqual(max_abs_error(ref, approx2), 1.0, places=15)

    def test_zero_reference_raises(self):
        with self.assertRaises(QuantError):
            sqnr_db([[0.0, 0.0]], [[1.0, 0.0]])
        with self.assertRaises(QuantError):
            relative_frobenius_error([[0.0, 0.0]], [[0.0, 0.0]])

    def test_shape_mismatch_raises(self):
        with self.assertRaises(QuantError):
            max_abs_error([[1.0, 2.0]], [[1.0]])
        with self.assertRaises(QuantError):
            relative_frobenius_error([[1.0]], [[1.0], [2.0]])

    def test_error_summary_keys(self):
        x = random_matrix(12, 3, 4)
        summary = error_summary(x, quantize_dequantize(x, 8))
        self.assertEqual(set(summary), {"sqnr_db", "relative_error", "max_abs_error"})
        self.assertGreater(summary["sqnr_db"], 30.0)
        self.assertLess(summary["relative_error"], 0.05)


class TestCacheBytes(unittest.TestCase):
    def test_fp16_formula(self):
        self.assertEqual(kv_cache_fp16_bytes(8, 2, 4, 2), 2 * 1 * 2 * 2 * 8 * 4 * 2)
        self.assertEqual(kv_cache_fp16_bytes(8, 2, 4, 2, batch_size=3), 3 * 512)
        self.assertEqual(kv_cache_fp16_bytes(8, 2, 4, 2, dtype_bytes=4), 1024)
        with self.assertRaises(QuantError):
            kv_cache_fp16_bytes(0, 2, 4, 2)

    def test_quant_cache_bytes_equals_mixed(self):
        a = kv_cache_quant_bytes(8, 2, 4, 2, {"bits": 8, "mode": "per_token"})
        b = mixed_cache_bytes(8, 2, 4, 2, S8_T, S8_T)
        for key in ("blocks", "code_bytes", "scale_bytes", "offset_bytes", "total_bytes"):
            self.assertEqual(a[key], b[key])

    def test_seven_b_mha_arithmetic(self):
        # head_dim 128, 32층, KV 32, ctx 4096, 배치 1
        fp16 = kv_cache_fp16_bytes(4096, 32, 128, 32)  # 2 GiB
        self.assertEqual(fp16, 2 * 1024**3)
        int8 = kv_cache_quant_bytes(4096, 32, 128, 32, {"bits": 8, "mode": "per_token"})
        # 코드: 0.5×fp16 = 1 GiB, 스케일: 4096*2B*2*32*32 = 16 MiB
        self.assertEqual(int8["code_bytes"], 1024**3)
        self.assertEqual(int8["scale_bytes"], 16 * 1024**2)
        self.assertEqual(int8["total_bytes"], 1024**3 + 16 * 1024**2)
        self.assertAlmostEqual(int8["total_bytes"] / fp16, 0.5078125, places=12)
        int4 = kv_cache_quant_bytes(4096, 32, 128, 32, {"bits": 4, "mode": "per_token"})
        self.assertEqual(int4["code_bytes"], 512 * 1024**2)
        self.assertEqual(int4["total_bytes"], 528 * 1024**2)

    def test_mixed_none_sides(self):
        fp16 = kv_cache_fp16_bytes(8, 2, 4, 2)
        none_none = mixed_cache_bytes(8, 2, 4, 2, None, None)
        self.assertEqual(none_none["total_bytes"], fp16)
        k8_vnone = mixed_cache_bytes(8, 2, 4, 2, S8_T, None)
        both8 = mixed_cache_bytes(8, 2, 4, 2, S8_T, S8_T)
        self.assertLess(k8_vnone["total_bytes"], fp16)
        self.assertGreater(k8_vnone["total_bytes"], both8["total_bytes"])
        # K INT4 per-channel + V INT8 per-token = 8x4×2층×2kv: K 96B + V 192B = 288B
        mixed = mixed_cache_bytes(8, 2, 4, 2, S4_C, S8_T)
        self.assertEqual(mixed["total_bytes"], 288)


class TestQuantizedKVCache(unittest.TestCase):
    def _build(self, layers=2, kv=2, dk=4, seq=8, seed=0):
        rng = random.Random(seed)
        keys = [
            [
                [[rng.gauss(0.0, 1.0) for _ in range(dk)] for _ in range(seq)]
                for _ in range(kv)
            ]
            for _ in range(layers)
        ]
        values = [
            [
                [[rng.gauss(0.0, 1.0) for _ in range(dk)] for _ in range(seq)]
                for _ in range(kv)
            ]
            for _ in range(layers)
        ]
        return keys, values

    def test_matches_formula(self):
        keys, values = self._build()
        cache = QuantizedKVCache(2, 2, 4, S4_C, S8_T)
        cache.quantize_from(keys, values)
        self.assertEqual(cache.num_bytes(), 288)
        self.assertEqual(cache.num_bytes(), mixed_cache_bytes(8, 2, 4, 2, S4_C, S8_T)["total_bytes"])
        breakdown = cache.storage_breakdown()
        self.assertEqual(breakdown["total_bytes"], 288)
        self.assertEqual(
            breakdown["total_bytes"],
            breakdown["code_bytes"] + breakdown["scale_bytes"] + breakdown["offset_bytes"],
        )
        self.assertEqual(cache.seq_len, 8)

    def test_dequantized_roundtrip(self):
        keys, values = self._build(seed=1)
        cache = QuantizedKVCache(2, 2, 4, S4_C, S8_T)
        cache.quantize_from(keys, values)
        k_back, v_back = cache.dequantized()
        self.assertEqual(len(k_back), 2)
        self.assertEqual(len(k_back[0]), 2)
        self.assertEqual(len(k_back[0][0]), 8)
        self.assertEqual(len(k_back[0][0][0]), 4)
        v_diff = max(
            abs(values[l][g][i][j] - v_back[l][g][i][j])
            for l in range(2)
            for g in range(2)
            for i in range(8)
            for j in range(4)
        )
        self.assertLess(v_diff, 0.2)  # INT8 per-token 복원 오차는 작다
        k_diff = max(
            abs(keys[l][g][i][j] - k_back[l][g][i][j])
            for l in range(2)
            for g in range(2)
            for i in range(8)
            for j in range(4)
        )
        self.assertGreater(k_diff, 0.0)  # INT4는 손실이 있다

    def test_validation(self):
        keys, values = self._build()
        cache = QuantizedKVCache(2, 2, 4, S4_C, S8_T)
        with self.assertRaises(QuantError):
            cache.dequantized()  # quantize_from 전
        with self.assertRaises(QuantError):
            cache.quantize_from(keys[:1], values)  # 층 수
        bad_heads = [layer[:1] for layer in keys]
        with self.assertRaises(QuantError):
            cache.quantize_from(bad_heads, values)
        bad_dim = [[[[1.0, 2.0] for _ in range(8)] for _ in range(2)] for _ in range(2)]
        bad_vals = [[[[1.0, 2.0] for _ in range(8)] for _ in range(2)] for _ in range(2)]
        with self.assertRaises(QuantError):
            cache.quantize_from(bad_dim, bad_vals)  # head_dim
        bad_seq = [[head[:4] for head in keys[0]], keys[1]]
        with self.assertRaises(QuantError):
            cache.quantize_from(bad_seq, values)  # 토큰 수 불일치

    def test_describe(self):
        keys, values = self._build(seed=2)
        cache = QuantizedKVCache(2, 2, 4, S4_C, S8_T)
        cache.quantize_from(keys, values)
        info = cache.describe()
        self.assertEqual(info["num_layers"], 2)
        self.assertEqual(info["num_kv_heads"], 2)
        self.assertEqual(info["head_dim"], 4)
        self.assertEqual(info["seq_len"], 8)
        self.assertEqual(info["total_bytes"], 288)
        self.assertEqual(info["k_spec"]["mode"], "per_channel")
        self.assertEqual(info["v_spec"]["bits"], 8)


if __name__ == "__main__":
    unittest.main()
