"""Tests for the controlled interrupted time series engine."""

from __future__ import annotations

import math
import unittest

from clinical_its_did_cli._data import DataError
from clinical_its_did_cli.engines import run_cits
from clinical_its_did_cli.engines.cits import SE_METHODS
from tests.helpers import cits_frame, make_table


class TestCitsCoefficients(unittest.TestCase):
    def setUp(self):
        self.beta = (10.0, 0.4, 1.0, 1.5, 0.1, 2.0, -0.05, -0.3)
        self.result = run_cits(cits_frame(n=24, t0=13, beta=self.beta), post_col="post")

    def term(self, name):
        return next(row for row in self.result["coefficients"] if row["term"] == name)

    def test_all_eight_coefficients(self):
        names = [
            "intercept",
            "time",
            "group",
            "post",
            "time_group",
            "post_group",
            "time_after",
            "time_after_group",
        ]
        self.assertEqual([row["term"] for row in self.result["coefficients"]], names)
        for name, expected in zip(names, self.beta):
            self.assertAlmostEqual(self.term(name)["estimate"], expected, places=9)

    def test_pre_slope_difference(self):
        self.assertAlmostEqual(
            self.result["effects"]["pre_slope_difference"]["estimate"], 0.1, places=9
        )

    def test_immediate_differential_level(self):
        self.assertAlmostEqual(
            self.result["effects"]["immediate_differential_level_change"]["estimate"], 2.0, places=9
        )

    def test_differential_slope_change(self):
        self.assertAlmostEqual(
            self.result["effects"]["differential_slope_change"]["estimate"], -0.3, places=9
        )

    def test_control_and_treated_slopes(self):
        effects = self.result["effects"]
        self.assertAlmostEqual(effects["control_group"]["time"], 0.4, places=9)
        self.assertAlmostEqual(effects["treated_group"]["time"], 0.5, places=9)

    def test_control_and_treated_level_change(self):
        effects = self.result["effects"]
        self.assertAlmostEqual(effects["control_group"]["post"], 1.5, places=9)
        self.assertAlmostEqual(effects["treated_group"]["post"], 3.5, places=9)

    def test_counts(self):
        self.assertEqual(self.result["n_observations"], 48)
        self.assertEqual(self.result["n_control"], 24)
        self.assertEqual(self.result["n_treated"], 24)
        self.assertEqual(self.result["n_pre"], 24)
        self.assertEqual(self.result["n_post"], 24)

    def test_intervention_time(self):
        self.assertEqual(self.result["intervention_time"], 13)

    def test_r_squared(self):
        self.assertAlmostEqual(self.result["model_fit"]["r_squared"], 1.0, places=9)

    def test_df_residual(self):
        self.assertEqual(self.result["model_fit"]["df_residual"], 40)

    def test_effect_p_values_finite(self):
        for key in (
            "pre_slope_difference",
            "immediate_differential_level_change",
            "differential_slope_change",
        ):
            p = self.result["effects"][key]["p_value"]
            self.assertTrue(math.isfinite(p))

    def test_ci_ordering(self):
        for row in self.result["coefficients"]:
            self.assertLessEqual(row["ci_low"], row["ci_high"])


class TestCitsStandardErrors(unittest.TestCase):
    def setUp(self):
        self.table = cits_frame(n=24, t0=13, wiggle=0.5)

    def test_all_methods(self):
        for method in SE_METHODS:
            result = run_cits(self.table, post_col="post", se=method)
            self.assertEqual(result["se_method"], method)

    def test_ols_se_positive(self):
        result = run_cits(self.table, post_col="post", se="ols")
        self.assertGreater(result["coefficients"][4]["std_error"], 0.0)

    def test_cluster_note(self):
        result = run_cits(self.table, post_col="post", se="cluster")
        self.assertIn("two groups", result["diagnostics"]["note"])
        self.assertEqual(result["diagnostics"]["cluster_count"], 2)

    def test_cluster_se_differs_from_ols(self):
        ols = run_cits(self.table, post_col="post", se="ols")
        cluster = run_cits(self.table, post_col="post", se="cluster")
        self.assertNotAlmostEqual(
            cluster["effects"]["pre_slope_difference"]["std_error"],
            ols["effects"]["pre_slope_difference"]["std_error"],
            places=10,
        )

    def test_newey_west_differs(self):
        ols = run_cits(self.table, post_col="post", se="ols")
        nw = run_cits(self.table, post_col="post", se="newey-west")
        self.assertNotAlmostEqual(
            ols["coefficients"][0]["std_error"], nw["coefficients"][0]["std_error"], places=8
        )

    def test_durbin_watson_range(self):
        result = run_cits(self.table, post_col="post")
        dw = result["autocorrelation"]["durbin_watson"]
        self.assertGreaterEqual(dw, 0.0)
        self.assertLessEqual(dw, 4.0)

    def test_invalid_se_raises(self):
        with self.assertRaises(DataError):
            run_cits(self.table, post_col="post", se="bootstrap")


class TestCitsValidation(unittest.TestCase):
    def test_missing_group_raises(self):
        table = make_table(
            {"time": [1, 2, 3, 4], "group": [0, 0, 0, 0], "post": [0, 0, 1, 1],
             "outcome": [1, 2, 3, 4]}
        )
        with self.assertRaises(DataError):
            run_cits(table, post_col="post")

    def test_missing_post_spec_raises(self):
        with self.assertRaises(DataError):
            run_cits(cits_frame(n=8, t0=5))

    def test_too_few_rows_raises(self):
        table = make_table({"time": [1, 1], "group": [0, 1], "post": [0, 0],
                            "outcome": [1, 2]})
        with self.assertRaises(DataError):
            run_cits(table, post_col="post")

    def test_covariate_supported(self):
        table = cits_frame(n=20, t0=11)
        n = table.n_rows
        cov = [math.sin(0.6 * i) for i in range(n)]
        outcome = [y + 0.5 * c for y, c in zip(table.float_column("outcome"), cov)]
        table = make_table(
            {
                "time": table.float_column("time"),
                "group": table.float_column("group"),
                "post": table.float_column("post"),
                "outcome": outcome,
                "covariate": cov,
            }
        )
        result = run_cits(table, post_col="post", covariates=["covariate"])
        row = next(c for c in result["coefficients"] if c["term"] == "covariate")
        self.assertAlmostEqual(row["estimate"], 0.5, places=8)

    def test_intervention_time_derivation(self):
        table = cits_frame(n=16, t0=9)
        result = run_cits(table, intervention_time=9)
        self.assertEqual(result["intervention_time"], 9)


if __name__ == "__main__":
    unittest.main()
