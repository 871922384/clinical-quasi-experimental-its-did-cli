"""Tests for the dense linear algebra helpers."""

from __future__ import annotations

import math
import unittest

from clinical_its_did_cli import _linalg as la


class TestMatrixBasics(unittest.TestCase):
    def test_transpose(self):
        self.assertEqual(la.mat_transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]])

    def test_transpose_empty(self):
        self.assertEqual(la.mat_transpose([]), [])

    def test_matmul_identity(self):
        a = [[1.0, 2.0], [3.0, 4.0]]
        ident = [[1.0, 0.0], [0.0, 1.0]]
        self.assertEqual(la.mat_mul(a, ident), a)

    def test_matmul_known(self):
        a = [[1, 2], [3, 4]]
        b = [[5, 6], [7, 8]]
        self.assertEqual(la.mat_mul(a, b), [[19, 22], [43, 50]])

    def test_matmul_empty(self):
        self.assertEqual(la.mat_mul([], [[1]]), [])

    def test_matvec(self):
        self.assertEqual(la.mat_vec([[1, 2], [3, 4]], [1, 1]), [3, 7])

    def test_quadratic_form_identity(self):
        self.assertAlmostEqual(la.quadratic_form([[1, 0], [0, 1]], [3, 4]), 25.0)

    def test_quadratic_form_symmetric(self):
        a = [[2.0, 1.0], [1.0, 2.0]]
        self.assertAlmostEqual(la.quadratic_form(a, [1.0, -1.0]), 2.0)

    def test_quadratic_form_zero_vector(self):
        self.assertEqual(la.quadratic_form([[1, 0], [0, 1]], [0, 0]), 0.0)


class TestLeastSquares(unittest.TestCase):
    def test_exact_line(self):
        x = [[1.0, float(i)] for i in range(1, 11)]
        y = [3.0 + 2.5 * i for i in range(1, 11)]
        beta, _, rss = la.lstsq(x, y)
        self.assertAlmostEqual(beta[0], 3.0, places=10)
        self.assertAlmostEqual(beta[1], 2.5, places=10)
        self.assertAlmostEqual(rss, 0.0, places=18)

    def test_xtx_inverse(self):
        x = [[1.0, float(i), float(i * i)] for i in range(1, 21)]
        _, inv, _ = la.lstsq(x, [1.0] * 20)
        xtx = [[sum(row[i] * row[j] for row in x) for j in range(3)] for i in range(3)]
        prod = la.mat_mul(xtx, inv)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(prod[i][j], 1.0 if i == j else 0.0, places=11)

    def test_known_multiple_regression(self):
        x = [
            [1.0, 1.0, 2.0],
            [1.0, 2.0, 1.0],
            [1.0, 3.0, 4.0],
            [1.0, 4.0, 3.0],
            [1.0, 5.0, 6.0],
        ]
        beta_true = [0.5, 1.5, -0.75]
        y = [sum(a * b for a, b in zip(row, beta_true)) for row in x]
        beta, _, rss = la.lstsq(x, y)
        for got, want in zip(beta, beta_true):
            self.assertAlmostEqual(got, want, places=10)
        self.assertAlmostEqual(rss, 0.0, places=16)

    def test_rank_deficient_raises(self):
        x = [[1.0, 1.0, 2.0], [1.0, 2.0, 4.0], [1.0, 3.0, 6.0]]
        with self.assertRaises(la.LinearAlgebraError):
            la.lstsq(x, [1.0, 2.0, 3.0])

    def test_empty_design_raises(self):
        with self.assertRaises(la.LinearAlgebraError):
            la.lstsq([], [])

    def test_ragged_design_raises(self):
        with self.assertRaises(la.LinearAlgebraError):
            la.lstsq([[1.0, 2.0], [1.0]], [1.0, 2.0])

    def test_response_length_mismatch(self):
        with self.assertRaises(la.LinearAlgebraError):
            la.lstsq([[1.0], [1.0]], [1.0])

    def test_constant_column_no_variation(self):
        with self.assertRaises(la.LinearAlgebraError):
            la.lstsq([[0.0], [0.0]], [1.0, 2.0])

    def test_intercept_only(self):
        beta, _, rss = la.lstsq([[1.0], [1.0], [1.0]], [2.0, 3.0, 4.0])
        self.assertAlmostEqual(beta[0], 3.0, places=12)
        self.assertAlmostEqual(rss, 2.0, places=12)

    def test_rss_nonnegative(self):
        x = [[1.0, float(i)] for i in range(10)]
        y = [math.sin(i) for i in range(10)]
        _, _, rss = la.lstsq(x, y)
        self.assertGreaterEqual(rss, 0.0)


class TestCholesky(unittest.TestCase):
    def test_solve_identity(self):
        out = la.chol_solve([[1.0, 0.0], [0.0, 1.0]], [3.0, 4.0])
        self.assertEqual(out, [3.0, 4.0])

    def test_solve_spd(self):
        a = [[4.0, 2.0], [2.0, 3.0]]
        out = la.chol_solve(a, [10.0, 8.0])
        self.assertAlmostEqual(a[0][0] * out[0] + a[0][1] * out[1], 10.0, places=12)
        self.assertAlmostEqual(a[1][0] * out[0] + a[1][1] * out[1], 8.0, places=12)

    def test_logdet_diagonal(self):
        self.assertAlmostEqual(la.chol_logdet([[2.0, 0.0], [0.0, 3.0]]), math.log(6.0), places=12)

    def test_logdet_known(self):
        self.assertAlmostEqual(la.chol_logdet([[4.0, 2.0], [2.0, 3.0]]), math.log(8.0), places=12)

    def test_non_positive_definite_raises(self):
        with self.assertRaises(la.LinearAlgebraError):
            la.chol_solve([[1.0, 2.0], [2.0, 1.0]], [1.0, 1.0])

    def test_factor_roundtrip(self):
        a = [[5.0, 1.0], [1.0, 4.0]]
        low = la.chol_factor(a)
        product = la.mat_mul(low, la.mat_transpose(low))
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(product[i][j], a[i][j], places=12)


if __name__ == "__main__":
    unittest.main()
