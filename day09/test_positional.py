"""Day 09 - sinusoidal PE·RoPE 단위 테스트.

    python3 -m pytest day09 -q
    python3 -m unittest discover -s day09 -t . -v
"""

from __future__ import annotations

import math
import unittest

try:  # 패키지로 import 될 때
    from . import positional as pos
except ImportError:  # 폴더 안에서 단독 실행될 때
    import positional as pos  # type: ignore[no-redef]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


class TestSinusoidalHelpers(unittest.TestCase):
    def test_angles_match_definition(self):
        angles = pos.sinusoidal_angles(8, 10000.0)
        self.assertEqual(len(angles), 4)
        for i, angle in enumerate(angles):
            self.assertAlmostEqual(angle, 10000.0 ** (-2.0 * i / 8), places=15)
        # 가장 빠른 쌍은 theta_0 = 1
        self.assertEqual(angles[0], 1.0)

    def test_angles_require_even_positive_d_model(self):
        with self.assertRaises(pos.PositionalError):
            pos.sinusoidal_angles(7)
        with self.assertRaises(pos.PositionalError):
            pos.sinusoidal_angles(0)
        with self.assertRaises(pos.PositionalError):
            pos.sinusoidal_angles(8, base=0.0)
        with self.assertRaises(pos.PositionalError):
            pos.sinusoidal_angles(8, base=float("inf"))
        with self.assertRaises(pos.PositionalError):
            pos.sinusoidal_angles(8, base=True)  # type: ignore[arg-type]

    def test_wavelengths_are_two_pi_over_theta(self):
        wavelengths = pos.sinusoidal_wavelengths(8)
        self.assertEqual(len(wavelengths), 4)
        self.assertAlmostEqual(wavelengths[0], 2.0 * math.pi, places=12)
        self.assertAlmostEqual(wavelengths[1], 2.0 * math.pi * 10.0, places=10)
        self.assertAlmostEqual(wavelengths[-1], 2.0 * math.pi * 1000.0, places=6)
        # 차원 쌍이 뒤로 갈수록 파장이 길다
        self.assertTrue(all(a < b for a, b in zip(wavelengths, wavelengths[1:])))

    def test_small_base_shortens_wavelengths(self):
        wide = pos.sinusoidal_wavelengths(16, 10000.0)
        narrow = pos.sinusoidal_wavelengths(16, 500.0)
        self.assertTrue(all(b < a for a, b in zip(wide[1:], narrow[1:])))

    def test_encoding_shape_and_position_zero(self):
        pe = pos.sinusoidal_encoding(5, 6)
        self.assertEqual(len(pe), 5)
        self.assertTrue(all(len(row) == 6 for row in pe))
        # pos 0: sin 0 = 0, cos 0 = 1
        self.assertEqual(pe[0], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
        # 각 위치 벡터의 노름은 sqrt(d/2)로 같다
        for row in pe:
            self.assertAlmostEqual(_dot(row, row), 3.0, places=12)

    def test_encoding_values_match_formula(self):
        pe = pos.sinusoidal_encoding(4, 4)
        angles = pos.sinusoidal_angles(4)
        for p in range(4):
            for i, angle in enumerate(angles):
                self.assertAlmostEqual(pe[p][2 * i], math.sin(p * angle), places=14)
                self.assertAlmostEqual(pe[p][2 * i + 1], math.cos(p * angle), places=14)

    def test_encoding_validation(self):
        with self.assertRaises(pos.PositionalError):
            pos.sinusoidal_encoding(0, 4)
        with self.assertRaises(pos.PositionalError):
            pos.sinusoidal_encoding(3, 5)
        with self.assertRaises(pos.PositionalError):
            pos.sinusoidal_encoding(True, 4)  # type: ignore[arg-type]

    def test_relative_dot_identity(self):
        # PE(p)·PE(p+delta) = sum_i cos(delta * theta_i), 절대 위치 p와 무관
        d_model = 8
        pe = pos.sinusoidal_encoding(40, d_model)
        for delta in (0, 1, 2, 5, 17):
            theory = pos.sinusoidal_dot(d_model, delta)
            for p in (0, 3, 19, 40 - 1 - delta if 40 - 1 - delta > 0 else 0):
                self.assertAlmostEqual(_dot(pe[p], pe[p + delta]), theory, places=11)

    def test_sinusoidal_dot_and_similarity(self):
        self.assertAlmostEqual(pos.sinusoidal_similarity(8, 0), 1.0, places=15)
        dot = pos.sinusoidal_dot(8, 1)
        sim = pos.sinusoidal_similarity(8, 1)
        self.assertAlmostEqual(sim, dot / 4.0, places=15)
        self.assertGreater(sim, 0.0)
        self.assertLess(sim, 1.0)
        with self.assertRaises(pos.PositionalError):
            pos.sinusoidal_dot(8, 1.5)  # type: ignore[arg-type]
        with self.assertRaises(pos.PositionalError):
            pos.sinusoidal_similarity(7, 1)

    def test_sinusoidal_dot_even_and_negative_delta(self):
        self.assertAlmostEqual(pos.sinusoidal_dot(8, -3), pos.sinusoidal_dot(8, 3), places=14)

    def test_add_positional_encoding(self):
        X = [[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0]]
        pe = pos.sinusoidal_encoding(2, 4)
        out = pos.add_positional_encoding(X, pe)
        self.assertEqual(out[0], [1.0 + pe[0][0], 2.0 + pe[0][1], 3.0 + pe[0][2], 4.0 + pe[0][3]])
        self.assertEqual(out[1], pe[1])
        # 원본은 바뀌지 않는다
        self.assertEqual(X[0], [1.0, 2.0, 3.0, 4.0])

    def test_add_positional_encoding_shape_mismatch(self):
        X = [[1.0, 2.0, 3.0, 4.0]]
        with self.assertRaises(pos.PositionalError):
            pos.add_positional_encoding(X, pos.sinusoidal_encoding(2, 4))
        with self.assertRaises(pos.PositionalError):
            pos.add_positional_encoding(X, pos.sinusoidal_encoding(1, 6))
        with self.assertRaises(pos.PositionalError):
            pos.add_positional_encoding([], pos.sinusoidal_encoding(1, 4))


class TestRoPE(unittest.TestCase):
    def setUp(self):
        self.q = [1.0, 0.0, 0.5, -0.5, 0.2, 0.1, 0.0, -0.3]
        self.k = [0.0, 1.0, -0.2, 0.4, -0.1, 0.3, 0.2, 0.0]

    def test_rotate_position_zero_is_identity(self):
        self.assertEqual(pos.rotate_vector(self.q, 0), self.q)

    def test_rotate_hand_computed_pair(self):
        d_model = 4
        x = [1.0, 2.0, 3.0, 4.0]
        position = 1.0
        out = pos.rotate_vector(x, position, base=10000.0)
        theta0 = 1.0
        theta1 = 10000.0 ** (-2.0 / 4.0)
        c0, s0 = math.cos(position * theta0), math.sin(position * theta0)
        c1, s1 = math.cos(position * theta1), math.sin(position * theta1)
        self.assertAlmostEqual(out[0], 1.0 * c0 - 2.0 * s0, places=14)
        self.assertAlmostEqual(out[1], 1.0 * s0 + 2.0 * c0, places=14)
        self.assertAlmostEqual(out[2], 3.0 * c1 - 4.0 * s1, places=14)
        self.assertAlmostEqual(out[3], 3.0 * s1 + 4.0 * c1, places=14)

    def test_rotate_preserves_norm(self):
        for position in (1, 7, 123, 2048):
            rotated = pos.rotate_vector(self.q, position)
            self.assertAlmostEqual(_dot(rotated, rotated), _dot(self.q, self.q), places=12)

    def test_inverse_rotation_restores_vector(self):
        for position in (1, 7, 123, 2048):
            rotated = pos.rotate_vector(self.q, position)
            restored = pos.rotate_vector_inverse(rotated, position)
            for a, b in zip(restored, self.q):
                self.assertAlmostEqual(a, b, places=13)
        # rotate_vector_inverse(x, p) == rotate_vector(x, -p)
        self.assertEqual(pos.rotate_vector_inverse(self.q, 5), pos.rotate_vector(self.q, -5))

    def test_rotation_composition_adds_angles(self):
        # R(a) R(b) x = R(a+b) x
        composed = pos.rotate_vector(pos.rotate_vector(self.q, 3), 4)
        direct = pos.rotate_vector(self.q, 7)
        for a, b in zip(composed, direct):
            self.assertAlmostEqual(a, b, places=12)

    def test_rotate_validation(self):
        with self.assertRaises(pos.PositionalError):
            pos.rotate_vector([1.0, 2.0, 3.0], 1)
        with self.assertRaises(pos.PositionalError):
            pos.rotate_vector([], 1)
        with self.assertRaises(pos.PositionalError):
            pos.rotate_vector([1.0, 2.0], float("nan"))
        with self.assertRaises(pos.PositionalError):
            pos.rotate_vector([1.0, 2.0], True)  # type: ignore[arg-type]
        with self.assertRaises(pos.PositionalError):
            pos.rotate_vector([1.0, 2.0], 1, base=-1.0)
        with self.assertRaises(pos.PositionalError):
            pos.rotate_vector_inverse([1.0, 2.0], "1")  # type: ignore[arg-type]

    def test_apply_rope_default_positions_and_custom(self):
        matrix = [list(self.q), list(self.k)]
        out = pos.apply_rope(matrix)
        self.assertEqual(len(out), 2)
        self.assertEqual(len(out[0]), len(self.q))
        self.assertEqual(out[0], pos.rotate_vector(self.q, 0))
        self.assertEqual(out[1], pos.rotate_vector(self.k, 1))
        custom = pos.apply_rope(matrix, positions=[10, 4])
        self.assertEqual(custom[0], pos.rotate_vector(self.q, 10))
        self.assertEqual(custom[1], pos.rotate_vector(self.k, 4))

    def test_apply_rope_validation(self):
        matrix = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
        with self.assertRaises(pos.PositionalError):
            pos.apply_rope(matrix, positions=[0])
        with self.assertRaises(pos.PositionalError):
            pos.apply_rope(matrix, positions=[0, "x"])  # type: ignore[list-item]
        with self.assertRaises(pos.PositionalError):
            pos.apply_rope([[1.0, 2.0, 3.0]])
        with self.assertRaises(pos.PositionalError):
            pos.apply_rope([])

    def test_rope_dot_shift_invariance(self):
        # 같은 delta라면 절대 위치를 옮겨도 내적이 같다
        for delta in (1, 4, 9):
            base_score = pos.rope_dot(self.q, self.k, delta + 100, 100)
            for shift in (0, 7, 50, 300, 1500):
                self.assertAlmostEqual(pos.rope_dot(self.q, self.k, shift + delta, shift), base_score, places=11)

    def test_rope_dot_equals_closed_form(self):
        for delta in (-5, 0, 1, 4, 17):
            direct = pos.rope_dot(self.q, self.k, 50 + delta, 50)
            self.assertAlmostEqual(direct, pos.rope_relative_score(self.q, self.k, delta), places=12)
            # delta를 유지한 채 양쪽 위치를 모두 음수/큰 수로 이동해도 같다
            self.assertAlmostEqual(
                pos.rope_dot(self.q, self.k, 1000 + delta, 1000), direct, places=11
            )

    def test_rope_dot_validation(self):
        with self.assertRaises(pos.PositionalError):
            pos.rope_dot(self.q, [1.0, 2.0], 1, 0)
        with self.assertRaises(pos.PositionalError):
            pos.rope_dot([1.0, 2.0, 3.0], self.k, 1, 0)
        with self.assertRaises(pos.PositionalError):
            pos.rope_relative_score(self.q, self.k, float("inf"))
        with self.assertRaises(pos.PositionalError):
            pos.rope_relative_score(self.q, [1.0, 2.0], 1)

    def test_rope_self_similarity_closed_property(self):
        # q · R(delta) q = sum_i (q_{2i}^2 + q_{2i+1}^2) cos(delta * theta_i)
        d_model = len(self.q)
        angles = pos.sinusoidal_angles(d_model)
        for delta in (0, 1, 4, 16):
            lhs = _dot(self.q, pos.rotate_vector(self.q, delta))
            rhs = sum(
                (self.q[2 * i] ** 2 + self.q[2 * i + 1] ** 2) * math.cos(delta * angles[i])
                for i in range(d_model // 2)
            )
            self.assertAlmostEqual(lhs, rhs, places=12)
            self.assertAlmostEqual(
                pos.rope_self_similarity(self.q, delta), lhs / _dot(self.q, self.q), places=12
            )

    def test_rope_self_similarity_at_zero_is_one(self):
        self.assertAlmostEqual(pos.rope_self_similarity(self.q, 0), 1.0, places=14)

    def test_rope_self_similarity_zero_vector_error(self):
        with self.assertRaises(pos.PositionalError):
            pos.rope_self_similarity([0.0, 0.0, 0.0, 0.0], 1)

    def test_long_term_decay_with_base(self):
        # base가 작을수록 각속도가 커서 멀어질수록 더 빨리 식는다
        d_model = 32
        fast = pos.sinusoidal_similarity(d_model, 64, base=500.0)
        slow = pos.sinusoidal_similarity(d_model, 64, base=100000.0)
        self.assertLess(fast, slow)


if __name__ == "__main__":
    unittest.main()
