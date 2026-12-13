"""Tests for the distribution functions."""

from __future__ import annotations

import math
import unittest

from clinical_its_did_cli import _distributions as dist


class TestNormal(unittest.TestCase):
    def test_cdf_median(self):
        self.assertAlmostEqual(dist.norm_cdf(0.0), 0.5, places=15)

    def test_cdf_symmetry(self):
        self.assertAlmostEqual(dist.norm_cdf(-1.3), 1.0 - dist.norm_cdf(1.3), places=14)

    def test_quantile_975(self):
        self.assertAlmostEqual(dist.norm_two_sided(1.959963984540054), 0.05, places=12)

    def test_tail_decreasing(self):
        self.assertGreater(dist.norm_two_sided(1.0), dist.norm_two_sided(2.0))

    def test_sf_matches_cdf(self):
        self.assertAlmostEqual(dist.norm_sf(0.7), 1.0 - dist.norm_cdf(0.7), places=14)

    def test_extreme_tail_positive(self):
        self.assertGreater(dist.norm_two_sided(6.0), 0.0)


class TestStudentT(unittest.TestCase):
    def test_known_critical_value(self):
        self.assertAlmostEqual(dist.t_two_sided(2.086, 20), 0.049996354457, places=11)

    def test_known_p_value(self):
        self.assertAlmostEqual(dist.t_two_sided(3.5, 45), 0.001061477167, places=11)

    def test_cdf_symmetry(self):
        self.assertAlmostEqual(dist.t_cdf(-1.2, 17), 1.0 - dist.t_cdf(1.2, 17), places=13)

    def test_cdf_median(self):
        self.assertAlmostEqual(dist.t_cdf(0.0, 9), 0.5, places=14)

    def test_quantile_roundtrip(self):
        q = dist.t_quantile(0.975, 20)
        self.assertAlmostEqual(q, 2.085963447266, places=10)

    def test_quantile_lower_tail(self):
        q = dist.t_quantile(0.025, 20)
        self.assertAlmostEqual(q, -2.085963447266, places=10)

    def test_quantile_invalid(self):
        with self.assertRaises(ValueError):
            dist.t_quantile(1.0, 10)

    def test_large_df_approaches_normal(self):
        self.assertAlmostEqual(dist.t_two_sided(1.959963984540054, 1e7), 0.05, places=5)

    def test_zero_statistic(self):
        self.assertAlmostEqual(dist.t_two_sided(0.0, 12), 1.0, places=14)

    def test_infinite_statistic(self):
        self.assertEqual(dist.t_two_sided(float("inf"), 12), 0.0)


class TestBeta(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(dist.betainc(2.0, 3.0, 0.0), 0.0)
        self.assertEqual(dist.betainc(2.0, 3.0, 1.0), 1.0)

    def test_symmetry(self):
        left = dist.betainc(2.0, 5.0, 0.3)
        right = dist.betainc(5.0, 2.0, 0.7)
        self.assertAlmostEqual(left, 1.0 - right, places=13)

    def test_uniform_case(self):
        self.assertAlmostEqual(dist.betainc(1.0, 1.0, 0.37), 0.37, places=13)

    def test_monotone(self):
        self.assertLess(dist.betainc(2.0, 2.0, 0.2), dist.betainc(2.0, 2.0, 0.8))


class TestFAndChiSquare(unittest.TestCase):
    def test_f_known_tail(self):
        self.assertAlmostEqual(dist.f_sf(4.35, 2, 20), 0.027007288847, places=11)

    def test_f_known_tail_three_df(self):
        self.assertAlmostEqual(dist.f_sf(2.5, 3, 40), 0.073254352018, places=11)

    def test_f_zero(self):
        self.assertEqual(dist.f_sf(0.0, 3, 10), 1.0)

    def test_f_infinite(self):
        self.assertEqual(dist.f_sf(float("inf"), 3, 10), 0.0)

    def test_chi_square_critical(self):
        self.assertAlmostEqual(dist.chi2_sf(3.841458820694124, 1), 0.05, places=12)

    def test_chi_square_zero(self):
        self.assertEqual(dist.chi2_sf(0.0, 2), 1.0)

    def test_chi_square_large(self):
        self.assertLess(dist.chi2_sf(30.0, 2), 1e-6)

    def test_gamma_lower_regularised(self):
        self.assertAlmostEqual(dist.gammainc_lower_reg(1.0, 1.0), 1.0 - math.exp(-1.0), places=12)


if __name__ == "__main__":
    unittest.main()
