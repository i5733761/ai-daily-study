"""Day 15 - 스펙트럼 도구 테스트: 대칭 행렬 Jacobi 고유값 · 특이값 · 에너지 · Eckart–Young.

    python3 -m pytest day15 -q
    python3 -m unittest discover -s day15 -t . -v
"""

from __future__ import annotations

import math
import random
import unittest

try:  # 패키지로 import 될 때
    from . import lora as lr
except ImportError:  # 폴더 안에서 단독 실행될 때
    import lora as lr  # type: ignore[no-redef]


def _random_symmetric(n: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    m = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
    return [[0.5 * (m[i][j] + m[j][i]) for j in range(n)] for i in range(n)]


class TestJacobi(unittest.TestCase):
    def test_2x2_known(self):
        eig = sorted(lr.jacobi_eigenvalues_symmetric([[2.0, 1.0], [1.0, 2.0]]))
        self.assertAlmostEqual(eig[0], 1.0, places=10)
        self.assertAlmostEqual(eig[1], 3.0, places=10)
        eig2 = sorted(lr.jacobi_eigenvalues_symmetric([[0.0, 1.0], [1.0, 0.0]]))
        self.assertAlmostEqual(eig2[0], -1.0, places=10)
        self.assertAlmostEqual(eig2[1], 1.0, places=10)

    def test_diagonal_is_unchanged(self):
        eig = lr.jacobi_eigenvalues_symmetric([[5.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, 1.5]])
        self.assertAlmostEqual(eig[0], 5.0, places=12)
        self.assertAlmostEqual(eig[1], -2.0, places=12)
        self.assertAlmostEqual(eig[2], 1.5, places=12)

    def test_3x3_block_known(self):
        eig = sorted(lr.jacobi_eigenvalues_symmetric([[2.0, 0.0, 0.0], [0.0, 3.0, 1.0], [0.0, 1.0, 3.0]]))
        for expected, got in zip((2.0, 2.0, 4.0), eig):
            self.assertAlmostEqual(got, expected, places=10)

    def test_invariants_random(self):
        for n in (1, 2, 4, 6):
            a = _random_symmetric(n, seed=10 + n)
            eig = lr.jacobi_eigenvalues_symmetric(a)
            trace = sum(a[i][i] for i in range(n))
            fro2 = sum(v * v for row in a for v in row)
            self.assertAlmostEqual(sum(eig), trace, places=9)
            self.assertAlmostEqual(sum(e * e for e in eig), fro2, places=8)

    def test_single_element(self):
        self.assertEqual(lr.jacobi_eigenvalues_symmetric([[-3.0]]), [-3.0])

    def test_errors(self):
        with self.assertRaises(lr.LoRAError):
            lr.jacobi_eigenvalues_symmetric([[1.0, 2.0], [3.0, 4.0]])  # 비대칭
        with self.assertRaises(lr.LoRAError):
            lr.jacobi_eigenvalues_symmetric([[1.0, 2.0]])  # 비정사각
        with self.assertRaises(lr.LoRAError):
            lr.jacobi_eigenvalues_symmetric([[1.0, float("nan")], [float("nan"), 1.0]])
        with self.assertRaises(lr.LoRAError):
            lr.jacobi_eigenvalues_symmetric([])


class TestSingularValues(unittest.TestCase):
    def test_rectangular_diagonal(self):
        sigmas = lr.singular_values([[3.0, 0.0], [0.0, 4.0], [0.0, 0.0]])
        self.assertEqual(len(sigmas), 2)
        self.assertAlmostEqual(sigmas[0], 4.0, places=10)
        self.assertAlmostEqual(sigmas[1], 3.0, places=10)

    def test_squared_norm_equals_frobenius(self):
        rng = random.Random(4)
        m = [[rng.gauss(0.0, 1.0) for _ in range(5)] for _ in range(3)]
        sigmas = lr.singular_values(m)
        self.assertEqual(len(sigmas), 3)
        self.assertAlmostEqual(sum(s * s for s in sigmas), lr.frobenius_norm(m) ** 2, places=9)
        self.assertEqual(sigmas, sorted(sigmas, reverse=True))

    def test_low_rank_matrix_has_r_nonzero(self):
        delta = lr.make_low_rank_matrix(9, 7, 2, random.Random(3), target_norm=1.0)
        sigmas = lr.singular_values(delta)
        self.assertEqual(len(sigmas), 7)
        self.assertGreater(sigmas[1], 0.5)
        self.assertLess(sigmas[2], 1e-8)

    def test_zero_matrix(self):
        sigmas = lr.singular_values([[0.0, 0.0], [0.0, 0.0]])
        self.assertEqual(sigmas, [0.0, 0.0])
        self.assertEqual(lr.energy_captured(sigmas, 2), 0.0)
        self.assertEqual(lr.best_rank_r_relative_error(sigmas, 1), 0.0)

    def test_errors(self):
        with self.assertRaises(lr.LoRAError):
            lr.singular_values([])
        with self.assertRaises(lr.LoRAError):
            lr.singular_values([[1.0, 2.0], [3.0]])


class TestEnergyAndEckartYoung(unittest.TestCase):
    def test_energy_captured(self):
        sigmas = [4.0, 3.0, 0.0]
        self.assertAlmostEqual(lr.energy_captured(sigmas, 1), 16.0 / 25.0, places=12)
        self.assertAlmostEqual(lr.energy_captured(sigmas, 2), 1.0, places=12)
        self.assertEqual(lr.energy_captured(sigmas, 0), 0.0)
        with self.assertRaises(lr.LoRAError):
            lr.energy_captured(sigmas, -1)
        with self.assertRaises(lr.LoRAError):
            lr.energy_captured([1.0], -1)

    def test_best_rank_r_relative_error(self):
        sigmas = [4.0, 3.0, 0.0]
        self.assertAlmostEqual(lr.best_rank_r_relative_error(sigmas, 0), 1.0, places=12)
        self.assertAlmostEqual(lr.best_rank_r_relative_error(sigmas, 1), 3.0 / 5.0, places=12)
        self.assertAlmostEqual(lr.best_rank_r_relative_error(sigmas, 2), 0.0, places=12)
        self.assertEqual(lr.best_rank_r_relative_error(sigmas, 5), 0.0)
        with self.assertRaises(lr.LoRAError):
            lr.best_rank_r_relative_error(sigmas, -1)

    def test_equal_singular_values_theory(self):
        sigmas = [1.0, 1.0, 1.0, 1.0]
        self.assertAlmostEqual(lr.best_rank_r_relative_error(sigmas, 1), math.sqrt(3.0 / 4.0), places=12)
        self.assertAlmostEqual(lr.best_rank_r_relative_error(sigmas, 2), math.sqrt(2.0 / 4.0), places=12)
        self.assertAlmostEqual(lr.best_rank_r_relative_error(sigmas, 3), math.sqrt(1.0 / 4.0), places=12)


if __name__ == "__main__":
    unittest.main()
