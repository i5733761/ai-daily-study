"""Day 18 - quantptq 단위 테스트: 검증 · 대칭/비대칭 양자화 · 저장 바이트 · 활성화 · SmoothQuant · AWQ · GPTQ · 메모리/대역폭.

    python3 -m pytest day18 -q
    python3 -m unittest discover -s day18 -t . -v
"""

from __future__ import annotations

import math
import random
import unittest

try:  # 패키지로 import 될 때
    from . import quantptq as qp
except ImportError:  # 폴더 안에서 단독 실행될 때
    import quantptq as qp  # type: ignore[no-redef]


def _rand_matrix(rows: int, cols: int, seed: int = 1, scale: float = 1.0) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]


def _max_diff(a: list[list[float]], b: list[list[float]]) -> float:
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


# ---------------------------------------------------------------------------
class TestValidation(unittest.TestCase):
    def test_round_half_away(self):
        self.assertEqual(qp.round_half_away(0.5), 1)
        self.assertEqual(qp.round_half_away(1.5), 2)
        self.assertEqual(qp.round_half_away(2.5), 3)  # 파이썬 round(2.5)=2와 다름
        self.assertEqual(qp.round_half_away(-0.5), -1)
        self.assertEqual(qp.round_half_away(-2.5), -3)
        self.assertEqual(qp.round_half_away(1.49), 1)
        self.assertEqual(qp.round_half_away(-1.49), -1)
        self.assertEqual(qp.round_half_away(0.0), 0)

    def test_check_bits(self):
        for bits in range(2, 9):
            self.assertEqual(qp.check_bits(bits), bits)
        for bad in (1, 9, 0, -3, 4.0, True, "4", None):
            with self.assertRaises(qp.QuantPTQError):
                qp.check_bits(bad)

    def test_qmax_and_levels(self):
        self.assertEqual(qp.symmetric_qmax(8), 127)
        self.assertEqual(qp.symmetric_qmax(4), 7)
        self.assertEqual(qp.symmetric_qmax(2), 1)
        self.assertEqual(qp.asymmetric_levels(8), 255)
        self.assertEqual(qp.asymmetric_levels(4), 15)
        self.assertEqual(qp.asymmetric_levels(2), 3)
        with self.assertRaises(qp.QuantPTQError):
            qp.symmetric_qmax(9)
        with self.assertRaises(qp.QuantPTQError):
            qp.asymmetric_levels(1)

    def test_check_granularity(self):
        self.assertEqual(qp.check_granularity("per_tensor"), ("per_tensor", None))
        self.assertEqual(qp.check_granularity("per_channel", None), ("per_channel", None))
        self.assertEqual(qp.check_granularity("per_group", 128), ("per_group", 128))
        with self.assertRaises(qp.QuantPTQError):
            qp.check_granularity("per_group", None)
        with self.assertRaises(qp.QuantPTQError):
            qp.check_granularity("per_group", 0)
        with self.assertRaises(qp.QuantPTQError):
            qp.check_granularity("per_tensor", 128)
        with self.assertRaises(qp.QuantPTQError):
            qp.check_granularity("per_row")
        with self.assertRaises(qp.QuantPTQError):
            qp.check_granularity(None)

    def test_check_positive_int(self):
        self.assertEqual(qp.check_positive_int(3, "n"), 3)
        for bad in (0, -1, 2.0, True, "2", None):
            with self.assertRaises(qp.QuantPTQError):
                qp.check_positive_int(bad, "n")

    def test_check_matrix_rejects_bad(self):
        with self.assertRaises(qp.QuantPTQError):
            qp.check_matrix([])
        with self.assertRaises(qp.QuantPTQError):
            qp.check_matrix([[]])
        with self.assertRaises(qp.QuantPTQError):
            qp.check_matrix([[1.0, 2.0], [3.0]])
        with self.assertRaises(qp.QuantPTQError):
            qp.check_matrix([[1.0, float("nan")]])
        with self.assertRaises(qp.QuantPTQError):
            qp.check_matrix([[float("inf")]])
        with self.assertRaises(qp.QuantPTQError):
            qp.check_matrix([[True, 1.0]])
        with self.assertRaises(qp.QuantPTQError):
            qp.check_matrix("1,2")
        with self.assertRaises(qp.QuantPTQError):
            qp.check_matrix(5)
        ok = qp.check_matrix(((1, 2), (3, 4)))
        self.assertEqual(ok, [[1.0, 2.0], [3.0, 4.0]])


# ---------------------------------------------------------------------------
class TestSymmetric(unittest.TestCase):
    def test_known_codes_per_tensor(self):
        w = [[1.0, -1.0, 0.5, -0.5, 0.0, 0.25, -0.25, 0.75]]
        qw = qp.quantize_symmetric(w, 4, "per_tensor")
        self.assertEqual(qw.scales, [[1.0 / 7.0]])
        self.assertEqual(qw.codes[0], [7, -7, 4, -4, 0, 2, -2, 5])
        self.assertAlmostEqual(qw.storage_bytes()["total_bytes"], 1 * 8 * 4 / 8 + 2)
        w_hat = qp.dequantize(qw)
        self.assertAlmostEqual(w_hat[0][2], 4.0 / 7.0)

    def test_per_channel_scales(self):
        w = [[1.0, -1.0], [2.0, -1.0], [0.0, 0.0]]
        qw = qp.quantize_symmetric(w, 4, "per_channel")
        self.assertEqual(qw.gran, "per_channel")
        self.assertIsNone(qw.group_size)
        self.assertAlmostEqual(qw.scales[0][0], 1.0 / 7.0)
        self.assertAlmostEqual(qw.scales[1][0], 2.0 / 7.0)
        self.assertEqual(qw.scales[2][0], 0.0)
        self.assertEqual(qw.codes[2], [0, 0])
        self.assertEqual(qw.num_blocks, 3)

    def test_per_group_blocks_uneven(self):
        w = [[1.0, -2.0, 3.0, -4.0, 5.0], [0.5, 0.5, 0.5, 0.5, 0.5]]
        qw = qp.quantize_symmetric(w, 4, "per_group", 2)
        self.assertEqual(qw.blocks_per_row(), 3)
        self.assertEqual(qw.num_blocks, 6)
        self.assertEqual([len(s) for s in qw.scales], [3, 3])
        self.assertAlmostEqual(qw.scales[0][0], 2.0 / 7.0)
        self.assertAlmostEqual(qw.scales[0][1], 4.0 / 7.0)
        self.assertAlmostEqual(qw.scales[0][2], 5.0 / 7.0)  # 마지막 블록은 원소 1개
        self.assertAlmostEqual(qw.scales[1][2], 0.5 / 7.0)
        self.assertEqual(qw.scale_for(0, 4)[0], qw.scales[0][2])
        self.assertEqual(qw.scale_for(0, 3)[0], qw.scales[0][1])

    def test_zero_matrix(self):
        w = [[0.0, 0.0], [0.0, 0.0]]
        for gran, g in (("per_tensor", None), ("per_channel", None), ("per_group", 1)):
            qw = qp.quantize_symmetric(w, 4, gran, g)
            self.assertEqual(qp.dequantize(qw), [[0.0, 0.0], [0.0, 0.0]])
            self.assertTrue(all(c == 0 for row in qw.codes for c in row))

    def test_error_bound_half_step(self):
        w = _rand_matrix(6, 10, seed=3, scale=2.0)
        for gran, g in (("per_tensor", None), ("per_channel", None), ("per_group", 4)):
            qw = qp.quantize_symmetric(w, 4, gran, g)
            w_hat = qp.dequantize(qw)
            for i in range(6):
                for j in range(10):
                    scale = qw.scale_for(i, j)[0]
                    self.assertLessEqual(abs(w[i][j] - w_hat[i][j]), 0.5 * scale + 1e-12)

    def test_codes_within_bounds_random(self):
        w = _rand_matrix(7, 13, seed=4, scale=3.0)
        for bits in (2, 3, 4, 8):
            qmax = qp.symmetric_qmax(bits)
            for gran, g in (("per_tensor", None), ("per_channel", None), ("per_group", 5)):
                qw = qp.quantize_symmetric(w, bits, gran, g)
                self.assertTrue(all(-qmax <= c <= qmax for row in qw.codes for c in row))
                self.assertTrue(qw.symmetric)
                self.assertIsNone(qw.zeros)

    def test_two_bit_levels(self):
        w = [[1.0, 0.6, 0.2, -1.0]]
        qw = qp.quantize_symmetric(w, 2, "per_tensor")
        self.assertEqual(qw.codes[0], [1, 1, 0, -1])
        self.assertAlmostEqual(qp.dequantize(qw)[0][1], 1.0)

    def test_quantize_dispatch(self):
        w = _rand_matrix(4, 8, seed=5)
        a = qp.quantize(w, 4, symmetric=True, gran="per_group", group_size=4)
        b = qp.quantize_symmetric(w, 4, "per_group", 4)
        self.assertEqual(a.codes, b.codes)
        self.assertEqual(a.scales, b.scales)
        c = qp.quantize(w, 4, symmetric=False, gran="per_group", group_size=4)
        d = qp.quantize_asymmetric(w, 4, "per_group", 4)
        self.assertEqual(c.codes, d.codes)
        self.assertEqual(c.zeros, d.zeros)


# ---------------------------------------------------------------------------
class TestAsymmetric(unittest.TestCase):
    def test_known_full_range(self):
        w = [[0.0, 10.0]]
        qw = qp.quantize_asymmetric(w, 4, "per_tensor")
        self.assertAlmostEqual(qw.scales[0][0], 10.0 / 15.0)
        self.assertAlmostEqual(qw.zeros[0][0], 0.0)
        self.assertEqual(qw.codes[0], [0, 15])
        w_hat = qp.dequantize(qw)
        self.assertAlmostEqual(w_hat[0][0], 0.0)
        self.assertAlmostEqual(w_hat[0][1], 10.0)

    def test_known_nonnegative_range(self):
        w = [[-3.0, 5.0]]
        qw = qp.quantize_asymmetric(w, 4, "per_tensor")
        self.assertAlmostEqual(qw.scales[0][0], 8.0 / 15.0)
        self.assertAlmostEqual(qw.zeros[0][0], -3.0)
        self.assertEqual(qw.codes[0], [0, 15])
        w_hat = qp.dequantize(qw)
        self.assertAlmostEqual(w_hat[0][0], -3.0)
        self.assertAlmostEqual(w_hat[0][1], 5.0)

    def test_midpoint_codes(self):
        w = [[-3.0, 1.0, 5.0]]
        qw = qp.quantize_asymmetric(w, 4, "per_tensor")
        scale = 8.0 / 15.0
        # 1.0 → (1-(-3))/scale = 4/0.53333 = 7.5 → floor(7.5+0.5)=8
        self.assertEqual(qw.codes[0], [0, 8, 15])
        self.assertAlmostEqual(qp.dequantize(qw)[0][1], -3.0 + 8 * scale)

    def test_constant_block(self):
        w = [[2.5, 2.5, 2.5]]
        qw = qp.quantize_asymmetric(w, 4, "per_channel")
        self.assertEqual(qw.scales[0][0], 0.0)
        self.assertEqual(qw.zeros[0][0], 2.5)
        self.assertEqual(qw.codes[0], [0, 0, 0])
        self.assertEqual(qp.dequantize(qw), [[2.5, 2.5, 2.5]])

    def test_bounds_and_error_bound(self):
        w = _rand_matrix(5, 11, seed=6, scale=1.5)
        for bits in (2, 4, 8):
            levels = qp.asymmetric_levels(bits)
            for gran, g in (("per_tensor", None), ("per_channel", None), ("per_group", 3)):
                qw = qp.quantize_asymmetric(w, bits, gran, g)
                self.assertTrue(all(0 <= c <= levels for row in qw.codes for c in row))
                self.assertFalse(qw.symmetric)
                self.assertIsNotNone(qw.zeros)
                w_hat = qp.dequantize(qw)
                for i in range(5):
                    for j in range(11):
                        scale = qw.scale_for(i, j)[0]
                        self.assertLessEqual(abs(w[i][j] - w_hat[i][j]), 0.5 * scale + 1e-12)

    def test_asymmetric_beats_symmetric_on_positive_data(self):
        rng = random.Random(9)
        w = [[rng.uniform(0.0, 1.0) for _ in range(32)] for _ in range(4)]
        sym = qp.fake_quantize(w, 4, symmetric=True, gran="per_channel")
        asym = qp.fake_quantize(w, 4, symmetric=False, gran="per_channel")
        self.assertGreater(qp.sqnr_db(w, asym), qp.sqnr_db(w, sym))
        self.assertGreater(qp.sqnr_db(w, asym) - qp.sqnr_db(w, sym), 3.0)

    def test_extremes_preserved_asymmetric(self):
        w = [[-7.5, 0.3, 12.25, -2.0]]
        qw = qp.quantize_asymmetric(w, 8, "per_tensor")
        w_hat = qp.dequantize(qw)[0]
        self.assertAlmostEqual(w_hat[0], -7.5, places=9)
        self.assertAlmostEqual(w_hat[2], 12.25, places=9)

    def test_asymmetric_per_group_offsets_per_block(self):
        w = [[1.0, 2.0, 10.0, 20.0]]
        qw = qp.quantize_asymmetric(w, 4, "per_group", 2)
        self.assertEqual(len(qw.zeros[0]), 2)
        self.assertAlmostEqual(qw.zeros[0][0], 1.0)
        self.assertAlmostEqual(qw.zeros[0][1], 10.0)
        self.assertEqual(qw.codes[0], [0, 15, 0, 15])


# ---------------------------------------------------------------------------
class TestStorage(unittest.TestCase):
    def test_storage_bytes_group_sym(self):
        w = _rand_matrix(2, 256, seed=7)
        qw = qp.quantize_symmetric(w, 4, "per_group", 128)
        st = qw.storage_bytes()
        self.assertEqual(st["code_bytes"], 2 * 256 * 4 / 8)
        self.assertEqual(qw.num_blocks, 4)
        self.assertEqual(st["aux_bytes"], 4 * 2.0)
        self.assertEqual(st["total_bytes"], 264.0)
        self.assertAlmostEqual(st["bits_per_param"], 4.125)

    def test_storage_bytes_group_asym(self):
        w = _rand_matrix(2, 256, seed=8)
        qw = qp.quantize_asymmetric(w, 4, "per_group", 128)
        st = qw.storage_bytes()
        self.assertEqual(st["aux_bytes"], 4 * 4.0)  # 스케일 2 + offset 2
        self.assertAlmostEqual(st["bits_per_param"], 4.25)

    def test_storage_bytes_per_tensor_and_channel(self):
        w = _rand_matrix(4, 16, seed=9)
        st_t = qp.quantize_symmetric(w, 8, "per_tensor").storage_bytes()
        self.assertEqual(st_t["aux_bytes"], 2.0)
        self.assertAlmostEqual(st_t["bits_per_param"], 8.0 + 16.0 / (4 * 16))
        st_c = qp.quantize_symmetric(w, 8, "per_channel").storage_bytes()
        self.assertEqual(st_c["aux_bytes"], 8.0)  # 행 4개 × 2바이트
        self.assertAlmostEqual(st_c["bits_per_param"], 8.0 + 8 * 8.0 / 64)

    def test_storage_invalid_args(self):
        qw = qp.quantize_symmetric([[1.0, 2.0]], 4, "per_channel")
        with self.assertRaises(qp.QuantPTQError):
            qw.storage_bytes(scale_bytes=0)
        with self.assertRaises(qp.QuantPTQError):
            qw.storage_bytes(zero_bytes=0)

    def test_scale_for_per_tensor(self):
        qw = qp.quantize_symmetric([[1.0, -1.0], [0.5, -0.5]], 4, "per_tensor")
        self.assertEqual(qw.scale_for(0, 0), qw.scale_for(1, 1))
        qa = qp.quantize_asymmetric([[0.0, 1.0], [2.0, 3.0]], 4, "per_tensor")
        scale, zero = qa.scale_for(1, 0)
        self.assertAlmostEqual(scale, 3.0 / 15.0)
        self.assertEqual(zero, 0.0)


# ---------------------------------------------------------------------------
class TestActivation(unittest.TestCase):
    def test_per_token_independent_rows(self):
        x = [[1.0, 2.0, 3.0, 4.0], [0.01, 0.02, 0.03, 0.04]]
        out = qp.quantize_activation(x, bits=8, per_token=True)
        scaled = [[v * 100.0 for v in x[1]]]
        out2 = qp.quantize_activation([x[0], scaled[0]], bits=8, per_token=True)
        # 행마다 자기 스케일 → 첫 행 복원은 둘째 행 크기에 무관
        self.assertEqual(out[0], out2[0])

    def test_per_tensor_outlier_contaminates_other_rows(self):
        x = [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
        base = qp.quantize_activation(x, bits=4, per_token=False)
        self.assertAlmostEqual(base[0][0], 1.0, places=9)
        contaminated = [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 50.0]]
        out = qp.quantize_activation(contaminated, bits=4, per_token=False)
        # 같은 1.0인데 이제 step이 커져 복원 오차가 생긴다
        self.assertGreater(abs(out[0][0] - 1.0), 0.1)
        per_token = qp.quantize_activation(contaminated, bits=4, per_token=True)
        self.assertAlmostEqual(per_token[0][0], 1.0, places=9)

    def test_zero_rows_activation(self):
        x = [[0.0, 0.0], [1.0, -1.0]]
        out = qp.quantize_activation(x, bits=8, per_token=True)
        self.assertEqual(out[0], [0.0, 0.0])
        self.assertAlmostEqual(out[1][0], 1.0, places=2)

    def test_channel_stats(self):
        x = [[1.0, -4.0, 0.0], [-3.0, 2.0, 1.0]]
        self.assertEqual(qp.activation_channel_max(x), [3.0, 4.0, 1.0])
        self.assertEqual(qp.activation_channel_mean(x), [2.0, 3.0, 0.5])
        w = [[1.0, -8.0, 2.0], [-2.0, 4.0, 0.0]]
        self.assertEqual(qp.weight_channel_max(w), [2.0, 8.0, 2.0])
        self.assertEqual(qp.weight_channel_mean(w), [1.5, 6.0, 1.0])

    def test_activation_asymmetric(self):
        x = [[0.0, 1.0, 2.0], [1.0, 1.0, 1.0]]
        out = qp.quantize_activation(x, bits=8, per_token=True, symmetric=False)
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(out[0][2], 2.0, places=6)
        self.assertAlmostEqual(out[1][0], 1.0, places=9)


# ---------------------------------------------------------------------------
class TestMetricsAndMatmul(unittest.TestCase):
    def test_relative_error_and_sqnr_known(self):
        ref = [[1.0, 0.0], [0.0, 0.0]]
        approx = [[0.9, 0.0], [0.0, 0.0]]
        self.assertAlmostEqual(qp.relative_frobenius_error(ref, approx), 0.1, places=12)
        self.assertAlmostEqual(qp.sqnr_db(ref, approx), 20.0, places=9)
        self.assertAlmostEqual(qp.max_abs_error(ref, approx), 0.1, places=12)

    def test_identical_metrics(self):
        a = _rand_matrix(3, 4, seed=10)
        self.assertEqual(qp.relative_frobenius_error(a, a), 0.0)
        self.assertEqual(qp.max_abs_error(a, a), 0.0)
        self.assertEqual(qp.sqnr_db(a, a), math.inf)

    def test_zero_reference(self):
        z = [[0.0, 0.0]]
        self.assertEqual(qp.relative_frobenius_error(z, z), 0.0)
        self.assertEqual(qp.relative_frobenius_error(z, [[1.0, 0.0]]), math.inf)
        with self.assertRaises(qp.QuantPTQError):
            qp.sqnr_db(z, z)

    def test_shape_mismatch_metrics(self):
        with self.assertRaises(qp.QuantPTQError):
            qp.relative_frobenius_error([[1.0]], [[1.0, 2.0]])
        with self.assertRaises(qp.QuantPTQError):
            qp.sqnr_db([[1.0]], [[1.0], [2.0]])
        with self.assertRaises(qp.QuantPTQError):
            qp.max_abs_error([[1.0]], [[1.0, 2.0]])

    def test_transpose_and_matmul_known(self):
        a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        self.assertEqual(qp.transpose(a), [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
        b = [[1.0, 0.0], [0.0, 1.0], [2.0, -1.0]]
        self.assertEqual(qp.matmul(a, b), [[7.0, -1.0], [16.0, -1.0]])

    def test_matmul_dim_mismatch(self):
        with self.assertRaises(qp.QuantPTQError):
            qp.matmul([[1.0, 2.0]], [[1.0, 2.0]])

    def test_linear_forward_matches_matmul(self):
        x = _rand_matrix(5, 6, seed=11)
        w = _rand_matrix(4, 6, seed=12)
        self.assertEqual(qp.linear_forward(x, w), qp.matmul(x, qp.transpose(w)))

    def test_linear_forward_dim_mismatch(self):
        with self.assertRaises(qp.QuantPTQError):
            qp.linear_forward([[1.0, 2.0]], [[1.0, 2.0, 3.0]])


# ---------------------------------------------------------------------------
class TestSmoothQuant(unittest.TestCase):
    def test_scales_formula_endpoints(self):
        w = [[0.5, 0.1], [0.25, 0.05]]
        x = [[4.0, 1.0], [-2.0, 0.5]]
        s0 = qp.smoothquant_scales(w, x, 0.0)
        self.assertAlmostEqual(s0[0], 2.0)   # 1 / max|W col|
        self.assertAlmostEqual(s0[1], 10.0)
        s1 = qp.smoothquant_scales(w, x, 1.0)
        self.assertAlmostEqual(s1[0], 4.0)   # max|X col|
        self.assertAlmostEqual(s1[1], 1.0)

    def test_scales_alpha_half(self):
        w = [[0.5, 0.1], [0.25, 0.05]]
        x = [[4.0, 1.0], [-2.0, 0.5]]
        s = qp.smoothquant_scales(w, x, 0.5)
        self.assertAlmostEqual(s[0], math.sqrt(4.0 / 0.5))
        self.assertAlmostEqual(s[1], math.sqrt(1.0 / 0.1))

    def test_zero_channel_clamped(self):
        w = [[0.0, 1.0], [0.0, 2.0]]
        x = [[0.0, 1.0]]
        for alpha in (0.0, 0.5, 1.0):
            s = qp.smoothquant_scales(w, x, alpha, eps=1e-8, clamp=1e4)
            self.assertTrue(all(1e-4 - 1e-12 <= v <= 1e4 + 1e-9 for v in s))
            self.assertTrue(all(v > 0 for v in s))

    def test_scales_validation(self):
        w = [[1.0, 2.0]]
        x = [[1.0, 2.0]]
        with self.assertRaises(qp.QuantPTQError):
            qp.smoothquant_scales(w, x, -0.1)
        with self.assertRaises(qp.QuantPTQError):
            qp.smoothquant_scales(w, x, 1.1)
        with self.assertRaises(qp.QuantPTQError):
            qp.smoothquant_scales(w, x, 0.5, eps=0.0)
        with self.assertRaises(qp.QuantPTQError):
            qp.smoothquant_scales([[1.0, 2.0, 3.0]], x, 0.5)  # 채널 수 불일치

    def test_apply_invariance_exact(self):
        w = _rand_matrix(5, 7, seed=13, scale=0.3)
        x = _rand_matrix(6, 7, seed=14)
        scales = [0.5, 1.0, 2.0, 5.0, 0.25, 8.0, 1.5]
        w_s, x_s = qp.apply_smoothquant(w, x, scales)
        y = qp.linear_forward(x, w)
        y_s = qp.linear_forward(x_s, w_s)
        self.assertLess(_max_diff(y, y_s), 1e-9)
        self.assertAlmostEqual(w_s[2][3], w[2][3] * 5.0)
        self.assertAlmostEqual(x_s[1][3], x[1][3] / 5.0)

    def test_apply_errors(self):
        w = [[1.0, 2.0]]
        x = [[1.0, 2.0]]
        with self.assertRaises(qp.QuantPTQError):
            qp.apply_smoothquant(w, x, [1.0])
        with self.assertRaises(qp.QuantPTQError):
            qp.apply_smoothquant(w, x, [1.0, 0.0])
        with self.assertRaises(qp.QuantPTQError):
            qp.apply_smoothquant(w, x, [1.0, -2.0])

    def test_smoothquant_reduces_outlier_error(self):
        rng = random.Random(7)
        tokens, in_dim, out_dim = 16, 32, 8
        x = [[rng.gauss(0.0, 1.0) for _ in range(in_dim)] for _ in range(tokens)]
        for t in range(tokens):
            x[t][3] = 30.0 + rng.gauss(0.0, 3.0)
            x[t][17] = -28.0 + rng.gauss(0.0, 3.0)
        w = [[rng.gauss(0.0, 1.0 / math.sqrt(in_dim)) for _ in range(in_dim)] for _ in range(out_dim)]
        y_ref = qp.linear_forward(x, w)
        w_hat = qp.fake_quantize(w, 8, True, "per_tensor")
        x_hat = qp.quantize_activation(x, 8, per_token=False)
        naive = qp.relative_frobenius_error(y_ref, qp.linear_forward(x_hat, w_hat))
        w_sq, x_sq = qp.smoothquant_quantize(w, x, 0.5, bits=8, weight_gran="per_tensor", act_per_token=False)
        sq = qp.relative_frobenius_error(y_ref, qp.linear_forward(x_sq, w_sq))
        self.assertLess(sq, 0.5 * naive)

    def test_smoothquant_quantize_validation_and_shapes(self):
        w = _rand_matrix(3, 5, seed=15, scale=0.2)
        x = _rand_matrix(4, 5, seed=16)
        w_h, x_h = qp.smoothquant_quantize(w, x, 0.5, bits=8)
        self.assertEqual(len(w_h), 3)
        self.assertEqual(len(w_h[0]), 5)
        self.assertEqual((len(x_h), len(x_h[0])), (4, 5))
        with self.assertRaises(qp.QuantPTQError):
            qp.smoothquant_quantize(w, x, 1.5)
        with self.assertRaises(qp.QuantPTQError):
            qp.smoothquant_quantize(w, x, 0.5, bits=9)
        with self.assertRaises(qp.QuantPTQError):
            qp.smoothquant_quantize(w, x, 0.5, weight_gran="per_group", group_size=None)  # type: ignore[call-arg]
        with self.assertRaises(qp.QuantPTQError):
            qp.smoothquant_quantize(w, x, 0.5, bits=8, weight_gran="bad")
        with self.assertRaises(qp.QuantPTQError):
            qp.smoothquant_quantize(w, _rand_matrix(4, 6, seed=17), 0.5)

    def test_smoothquant_alpha1_normalizes_activation_range(self):
        w = [[1.0, 10.0], [2.0, 20.0]]
        x = [[100.0, 1.0], [50.0, 2.0]]
        scales = qp.smoothquant_scales(w, x, 1.0)
        _, x_s = qp.apply_smoothquant(w, x, [s if s < 1e4 else 1e4 for s in scales])
        self.assertAlmostEqual(max(abs(v) for row in x_s for v in row), 1.0)


# ---------------------------------------------------------------------------
class TestAWQ(unittest.TestCase):
    def test_awq_scales_formula(self):
        w = [[1.0, -1.0], [2.0, -2.0]]      # 열 평균 절대값 [1.5, 1.5]
        x = [[10.0, 2.0], [20.0, 4.0]]      # 열 평균 절대값 [15.0, 3.0]
        s = qp.awq_scales(w, x, 0.5)
        self.assertAlmostEqual(s[0], math.sqrt(15.0 / 1.5))
        self.assertAlmostEqual(s[1], math.sqrt(3.0 / 1.5))
        s0 = qp.awq_scales(w, x, 0.0)
        self.assertAlmostEqual(s0[0], 1.0 / 1.5)
        s1 = qp.awq_scales(w, x, 1.0)
        self.assertAlmostEqual(s1[0], 15.0)

    def test_awq_protects_salient_channel(self):
        w = [[0.01, 1.0], [-0.01, -1.0]]
        x = [[100.0, 1.0]]
        y_ref = qp.linear_forward(x, w)
        rtn = qp.fake_quantize(w, 4, symmetric=True, gran="per_group", group_size=2)
        y_rtn = qp.linear_forward(x, rtn)
        w_awq = qp.awq_quantize(w, x, 0.5, bits=4, gran="per_group", group_size=2, symmetric=True)
        y_awq = qp.linear_forward(x, w_awq)
        # RTN 그룹은 1.0에 맞춘 계단(1/7)에서 0.01이 0으로 반올림되어 소실된다
        self.assertGreater(qp.relative_frobenius_error(y_ref, y_rtn), 0.4)
        self.assertLess(qp.relative_frobenius_error(y_ref, y_awq), 1e-9)

    def test_awq_quantize_matches_formula(self):
        w = _rand_matrix(4, 8, seed=18, scale=0.5)
        x = _rand_matrix(6, 8, seed=19)
        alpha = 0.4
        scales = qp.awq_scales(w, x, alpha)
        w_scaled = [[row[j] * scales[j] for j in range(8)] for row in w]
        expected = qp.fake_quantize(w_scaled, 4, True, "per_group", 4)
        expected = [[row[j] / scales[j] for j in range(8)] for row in expected]
        got = qp.awq_quantize(w, x, alpha, bits=4, gran="per_group", group_size=4, symmetric=True)
        self.assertLess(_max_diff(got, expected), 1e-12)

    def test_awq_invalid_inputs(self):
        w = [[1.0, 2.0]]
        x = [[1.0, 2.0]]
        with self.assertRaises(qp.QuantPTQError):
            qp.awq_scales(w, x, 2.0)
        with self.assertRaises(qp.QuantPTQError):
            qp.awq_scales([[1.0]], x, 0.5)
        with self.assertRaises(qp.QuantPTQError):
            qp.awq_quantize(w, x, 0.5, bits=4, gran="per_group", group_size=None)


# ---------------------------------------------------------------------------
class TestGPTQ(unittest.TestCase):
    def test_invert_matrix_known(self):
        inv = qp.invert_matrix([[4.0, 7.0], [2.0, 6.0]])
        self.assertAlmostEqual(inv[0][0], 0.6)
        self.assertAlmostEqual(inv[0][1], -0.7)
        self.assertAlmostEqual(inv[1][0], -0.2)
        self.assertAlmostEqual(inv[1][1], 0.4)

    def test_invert_matrix_product_identity(self):
        a = [[3.0, 0.5, -1.0, 0.2], [0.1, 2.5, 0.4, -0.3], [-0.2, 0.1, 4.0, 0.6], [0.3, -0.4, 0.2, 2.0]]
        inv = qp.invert_matrix(a)
        prod = qp.matmul(a, inv)
        for i in range(4):
            for j in range(4):
                self.assertAlmostEqual(prod[i][j], 1.0 if i == j else 0.0, places=9)

    def test_invert_matrix_errors(self):
        with self.assertRaises(qp.QuantPTQError):
            qp.invert_matrix([[1.0, 2.0], [2.0, 4.0]])
        with self.assertRaises(qp.QuantPTQError):
            qp.invert_matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    def test_hessian_xx_known(self):
        x = [[1.0, 2.0], [3.0, 4.0]]
        h = qp.hessian_xx(x)
        self.assertEqual(h, [[10.0, 14.0], [14.0, 20.0]])

    def test_gptq_prepare_stats_and_validation(self):
        x = _rand_matrix(10, 5, seed=20)
        prep = qp.gptq_prepare(x, 0.01)
        h = qp.hessian_xx(x)
        self.assertEqual(prep["diag"], [h[i][i] for i in range(5)])
        self.assertAlmostEqual(float(prep["mean_diag"]), sum(h[i][i] for i in range(5)) / 5)
        self.assertEqual(prep["damp"], 0.01)
        self.assertEqual(len(prep["hinv"]), 5)  # type: ignore[arg-type]
        with self.assertRaises(qp.QuantPTQError):
            qp.gptq_prepare(x, -0.1)
        with self.assertRaises(qp.QuantPTQError):
            qp.gptq_prepare([[0.0, 0.0], [0.0, 0.0]], 0.01)

    def test_gptq_per_channel_layout_and_bounds(self):
        w = _rand_matrix(5, 9, seed=21)
        x = _rand_matrix(12, 9, seed=22)
        qw = qp.gptq_quantize(w, x, bits=4, group_size=None, symmetric=False, damp=0.01)
        self.assertEqual(qw.gran, "per_channel")
        self.assertIsNone(qw.group_size)
        self.assertEqual(qw.blocks_per_row(), 1)
        self.assertEqual([len(s) for s in qw.scales], [1] * 5)
        self.assertTrue(all(0 <= c <= 15 for row in qw.codes for c in row))
        self.assertEqual(len(qp.dequantize(qw)), 5)
        self.assertEqual(len(qp.dequantize(qw)[0]), 9)

    def test_gptq_group_layout_and_bounds(self):
        w = _rand_matrix(5, 8, seed=23)
        x = _rand_matrix(16, 8, seed=24)
        qw = qp.gptq_quantize(w, x, bits=4, group_size=4, symmetric=True, damp=0.01)
        self.assertEqual(qw.gran, "per_group")
        self.assertEqual(qw.group_size, 4)
        self.assertEqual(qw.blocks_per_row(), 2)
        self.assertEqual([len(s) for s in qw.scales], [2] * 5)
        self.assertTrue(all(-7 <= c <= 7 for row in qw.codes for c in row))
        self.assertIsNone(qw.zeros)

    def test_gptq_act_order_requires_per_channel(self):
        w = _rand_matrix(3, 8, seed=25)
        x = _rand_matrix(10, 8, seed=26)
        with self.assertRaises(qp.QuantPTQError):
            qp.gptq_quantize(w, x, bits=4, group_size=4, act_order=True)

    def test_gptq_act_order_runs(self):
        w = _rand_matrix(4, 8, seed=27)
        x = _rand_matrix(16, 8, seed=28)
        qw = qp.gptq_quantize(w, x, bits=4, group_size=None, symmetric=False, damp=0.01, act_order=True)
        self.assertEqual(qw.gran, "per_channel")
        self.assertTrue(all(0 <= c <= 15 for row in qw.codes for c in row))
        w_hat = qp.dequantize(qw)
        self.assertEqual((len(w_hat), len(w_hat[0])), (4, 8))

    def test_gptq_reduces_output_error(self):
        rng = random.Random(11)
        x = []
        for _ in range(16):
            a = rng.gauss(0.0, 1.0)
            x.append([a + 0.01 * rng.gauss(0.0, 1.0) for _ in range(8)])
        w = [[rng.gauss(0.0, 0.5) for _ in range(8)] for _ in range(4)]
        y_ref = qp.linear_forward(x, w)
        w_rtn = qp.fake_quantize(w, 4, symmetric=False, gran="per_channel")
        w_gptq = qp.dequantize(qp.gptq_quantize(w, x, bits=4, group_size=None, symmetric=False, damp=0.01))
        err_rtn = qp.relative_frobenius_error(y_ref, qp.linear_forward(x, w_rtn))
        err_gptq = qp.relative_frobenius_error(y_ref, qp.linear_forward(x, w_gptq))
        self.assertLess(err_gptq, 0.7 * err_rtn)

    def test_gptq_weight_error_can_be_larger(self):
        # GPTQ는 출력 오차를 줄이는 대신 가중치 자체의 오차는 커질 수 있다 (상관된 입력)
        rng = random.Random(29)
        tokens, cols = 32, 4
        rho = 0.9
        tail = math.sqrt(1.0 - rho * rho)
        x = []
        for _ in range(tokens):
            z = [rng.gauss(0.0, 1.0) for _ in range(cols)]
            row = [z[0]]
            for j in range(1, cols):
                row.append(rho * row[-1] + tail * z[j])
            x.append(row)
        w_rng = random.Random(30)
        w = [[w_rng.gauss(0.0, 0.5) for _ in range(cols)] for _ in range(4)]
        w_rtn = qp.fake_quantize(w, 4, symmetric=False, gran="per_channel")
        w_gptq = qp.dequantize(qp.gptq_quantize(w, x, bits=4, group_size=None, symmetric=False, damp=0.01))
        self.assertGreater(
            qp.relative_frobenius_error(w, w_gptq),
            qp.relative_frobenius_error(w, w_rtn),
        )
        y_ref = qp.linear_forward(x, w)
        self.assertLess(
            qp.relative_frobenius_error(y_ref, qp.linear_forward(x, w_gptq)),
            0.7 * qp.relative_frobenius_error(y_ref, qp.linear_forward(x, w_rtn)),
        )

    def test_gptq_large_damp_approaches_rtn(self):
        w = _rand_matrix(4, 8, seed=30)
        x = _rand_matrix(16, 8, seed=31)
        w_rtn = qp.fake_quantize(w, 4, symmetric=False, gran="per_channel")
        w_gptq = qp.dequantize(
            qp.gptq_quantize(w, x, bits=4, group_size=None, symmetric=False, damp=1e8, prepared=qp.gptq_prepare(x, 1e8))
        )
        self.assertLess(_max_diff(w_rtn, w_gptq), 1e-4)

    def test_gptq_prepared_matches_unprepared(self):
        w = _rand_matrix(4, 8, seed=32)
        x = _rand_matrix(12, 8, seed=33)
        prep = qp.gptq_prepare(x, 0.01)
        a = qp.gptq_quantize(w, x, bits=4, group_size=4, symmetric=False, damp=0.01)
        b = qp.gptq_quantize(w, x, bits=4, group_size=4, symmetric=False, damp=0.01, prepared=prep)
        self.assertEqual(a.codes, b.codes)
        self.assertEqual(a.scales, b.scales)
        self.assertEqual(a.zeros, b.zeros)

    def test_gptq_zero_row_safe(self):
        w = [[0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 0.5, -0.5]]
        x = _rand_matrix(8, 4, seed=34)
        qw = qp.gptq_quantize(w, x, bits=4, group_size=2, symmetric=True, damp=0.01)
        w_hat = qp.dequantize(qw)
        self.assertEqual(w_hat[0], [0.0, 0.0, 0.0, 0.0])

    def test_gptq_validation_errors(self):
        w = _rand_matrix(3, 4, seed=35)
        x = _rand_matrix(8, 4, seed=36)
        with self.assertRaises(qp.QuantPTQError):
            qp.gptq_quantize(w, _rand_matrix(8, 5, seed=37), bits=4)
        with self.assertRaises(qp.QuantPTQError):
            qp.gptq_quantize(w, x, bits=9)
        with self.assertRaises(qp.QuantPTQError):
            qp.gptq_quantize(w, x, bits=4, group_size=0)
        with self.assertRaises(qp.QuantPTQError):
            qp.gptq_quantize(w, [[0.0] * 4 for _ in range(8)], bits=4)

    def test_gptq_helper_matches(self):
        w = _rand_matrix(3, 6, seed=38)
        x = _rand_matrix(10, 6, seed=39)
        a = qp.gptq_quantize_dequantize(w, x, bits=4, group_size=3, symmetric=True, damp=0.01)
        b = qp.dequantize(qp.gptq_quantize(w, x, bits=4, group_size=3, symmetric=True, damp=0.01))
        self.assertEqual(a, b)

    def test_gptq_damp_zero_full_rank(self):
        w = _rand_matrix(3, 4, seed=40)
        x = _rand_matrix(16, 4, seed=41)
        qw = qp.gptq_quantize(w, x, bits=4, group_size=None, symmetric=False, damp=0.0)
        self.assertEqual(len(qp.dequantize(qw)), 3)


# ---------------------------------------------------------------------------
class TestMemoryBandwidth(unittest.TestCase):
    def test_format_bits_per_param_table(self):
        self.assertEqual(qp.format_bits_per_param(16), 16.0)
        self.assertEqual(qp.format_bits_per_param(4, True, "per_tensor"), 4.0)
        self.assertAlmostEqual(qp.format_bits_per_param(4, True, "per_group", 128), 4.125)
        self.assertAlmostEqual(qp.format_bits_per_param(4, False, "per_group", 128), 4.25)
        self.assertAlmostEqual(qp.format_bits_per_param(4, True, "per_group", 64), 4.25)
        self.assertAlmostEqual(qp.format_bits_per_param(4, False, "per_group", 32), 5.0)
        self.assertAlmostEqual(qp.format_bits_per_param(8, True, "per_channel", None, 4096), 8.0 + 16.0 / 4096)
        self.assertAlmostEqual(qp.format_bits_per_param(3, False, "per_group", 128), 3.25)

    def test_format_validation(self):
        with self.assertRaises(qp.QuantPTQError):
            qp.format_bits_per_param(9)
        with self.assertRaises(qp.QuantPTQError):
            qp.format_bits_per_param(4, True, "per_group", None)
        with self.assertRaises(qp.QuantPTQError):
            qp.format_bits_per_param(4, True, "bad")
        with self.assertRaises(qp.QuantPTQError):
            qp.format_bits_per_param(0)

    def test_model_weight_bytes_fp16_and_int4(self):
        params = 6_738_681_856
        fp16 = qp.model_weight_bytes(params, 16)
        self.assertEqual(fp16["total_bytes"], params * 2.0)
        self.assertEqual(fp16["aux_bytes"], 0.0)
        self.assertEqual(fp16["bits_per_param"], 16.0)
        int4 = qp.model_weight_bytes(params, 4, True, "per_group", 128)
        self.assertAlmostEqual(int4["bits_per_param"], 4.125)
        self.assertAlmostEqual(int4["total_bytes"], params * 4.125 / 8.0, places=0)
        self.assertEqual(int4["aux_bytes"], (params // 128) * 2.0)

    def test_model_weight_bytes_per_channel_and_asym(self):
        params = 1_000_000_000
        pc = qp.model_weight_bytes(params, 8, True, "per_channel", None, out_channels=4096)
        self.assertAlmostEqual(pc["bits_per_param"], 8.0 + 16.0 / 4096)
        self.assertEqual(pc["aux_bytes"], 4096 * 2.0)
        asym = qp.model_weight_bytes(params, 4, False, "per_group", 128)
        self.assertAlmostEqual(asym["bits_per_param"], 4.25)
        self.assertEqual(asym["aux_bytes"], (params // 128) * 4.0)
        # 전체 바이트 = 파라미터×bpp/8 과 보조 바이트 + 코드 바이트가 일치
        self.assertAlmostEqual(
            asym["total_bytes"], params * 4 / 8.0 + asym["aux_bytes"], places=3
        )
        with self.assertRaises(qp.QuantPTQError):
            qp.model_weight_bytes(0, 4)

    def test_gpus_needed(self):
        self.assertEqual(qp.gpus_needed(137.956e9), 2)
        self.assertEqual(qp.gpus_needed(69.0e9), 1)
        self.assertEqual(qp.gpus_needed(80.0e9), 1)
        self.assertEqual(qp.gpus_needed(80.0e9 + 1.0), 2)
        self.assertEqual(qp.gpus_needed(0.0), 1)
        with self.assertRaises(qp.QuantPTQError):
            qp.gpus_needed(1.0, 0.0)

    def test_decode_time_and_tokens_per_second(self):
        total = 13.477363712e9
        ms = qp.decode_time_ms(total, 3.35e12, 1)
        self.assertAlmostEqual(ms, 4.0231, places=3)
        tok_s = qp.tokens_per_second(total, 3.35e12, 1)
        self.assertAlmostEqual(tok_s, 1000.0 / ms, places=9)
        self.assertAlmostEqual(tok_s, 248.565, places=2)
        # GPU 2장이면 시간은 절반, 토큰/초는 2배
        self.assertAlmostEqual(qp.decode_time_ms(total, 3.35e12, 2), ms / 2.0, places=9)

    def test_decode_validation(self):
        with self.assertRaises(qp.QuantPTQError):
            qp.decode_time_ms(1e9, 0.0)
        with self.assertRaises(qp.QuantPTQError):
            qp.decode_time_ms(1e9, 3.35e12, 0)
        with self.assertRaises(qp.QuantPTQError):
            qp.tokens_per_second(1e9, -1.0)

    def test_context_tokens_to_match_weights(self):
        total = 6_738_681_856 * 2.0
        ctx = qp.context_tokens_to_match_weights(total, 512 * 1024)
        self.assertAlmostEqual(ctx, 25706.0, places=1)
        with self.assertRaises(qp.QuantPTQError):
            qp.context_tokens_to_match_weights(total, 0.0)

    def test_int4_7b_numbers(self):
        mem = qp.model_weight_bytes(6_738_681_856, 4, False, "per_group", 128)
        self.assertAlmostEqual(mem["total_bytes"] / 1e9, 3.5799, places=3)
        ms = qp.decode_time_ms(mem["total_bytes"], 3.35e12, 1)
        self.assertAlmostEqual(ms, 1.0686, places=3)


if __name__ == "__main__":
    unittest.main()
