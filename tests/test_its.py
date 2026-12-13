"""Tests for the single-group interrupted time series engine."""

from __future__ import annotations

import math
import unittest

from clinical_its_did_cli._data import DataError
from clinical_its_did_cli.engines import run_its
from clinical_its_did_cli.engines._common import horizon_list
from clinical_its_did_cli.engines.its import SE_METHODS, build_design
from tests.helpers import its_frame, make_table


class TestItsCoefficients(unittest.TestCase):
    def setUp(self):
        self.beta = (10.0, 0.5, 2.0, -0.1)
        self.table = its_frame(n=30, t0=16, beta=self.beta)
        self.result = run_its(self.table, post_col="post")

    def term(self, name):
        return next(row for row in self.result["coefficients"] if row["term"] == name)

    def test_exact_recovery(self):
        self.assertAlmostEqual(self.term("intercept")["estimate"], 10.0, places=9)
        self.assertAlmostEqual(self.term("time")["estimate"], 0.5, places=9)
        self.assertAlmostEqual(self.term("post")["estimate"], 2.0, places=9)
        self.assertAlmostEqual(self.term("time_after")["estimate"], -0.1, places=9)

    def test_immediate_level_change(self):
        self.assertAlmostEqual(
            self.result["effects"]["immediate_level_change"]["estimate"], 2.0, places=9
        )

    def test_slope_change(self):
        self.assertAlmostEqual(self.result["effects"]["slope_change"]["estimate"], -0.1, places=9)

    def test_intervention_time(self):
        self.assertEqual(self.result["intervention_time"], 16)

    def test_n_pre_post(self):
        self.assertEqual(self.result["n_pre"], 15)
        self.assertEqual(self.result["n_post"], 15)

    def test_horizon_math(self):
        for item in self.result["effects"]["horizons"]:
            expected = 2.0 - 0.1 * (item["horizon"] - 1)
            self.assertAlmostEqual(item["absolute_effect"]["estimate"], expected, places=9)

    def test_horizon_counterfactual(self):
        item = self.result["effects"]["horizons"][0]
        t_h = 16 + item["horizon"] - 1
        self.assertAlmostEqual(item["counterfactual"], 10.0 + 0.5 * t_h, places=9)

    def test_horizon_relative_percent(self):
        item = self.result["effects"]["horizons"][1]
        expected = item["absolute_effect"]["estimate"] / item["counterfactual"] * 100.0
        self.assertAlmostEqual(item["relative_percent"]["estimate"], expected, places=8)

    def test_r_squared_exact_fit(self):
        self.assertAlmostEqual(self.result["model_fit"]["r_squared"], 1.0, places=10)

    def test_counterfactual_pre_matches_observed(self):
        series = self.result["series"]
        for i, post in enumerate(series["post"]):
            if post == 0:
                self.assertAlmostEqual(series["counterfactual"][i], series["observed"][i], places=8)

    def test_series_lengths(self):
        series = self.result["series"]
        for key in ("time", "observed", "fitted", "counterfactual", "ci_low", "ci_high", "post"):
            self.assertEqual(len(series[key]), 30)

    def test_coefficient_table_columns(self):
        row = self.term("post")
        for key in ("estimate", "std_error", "t_value", "p_value", "ci_low", "ci_high"):
            self.assertIn(key, row)

    def test_ci_ordering(self):
        for row in self.result["coefficients"]:
            self.assertLessEqual(row["ci_low"], row["ci_high"])


class TestItsSortingAndPost(unittest.TestCase):
    def test_unsorted_input_is_sorted(self):
        table = its_frame(n=20, t0=11)
        order = list(range(19, -1, -1))
        shuffled = table.subset(order)
        result = run_its(shuffled, post_col="post")
        self.assertEqual(result["series"]["time"], sorted(result["series"]["time"]))
        self.assertAlmostEqual(
            next(c for c in result["coefficients"] if c["term"] == "post")["estimate"],
            2.0,
            places=8,
        )

    def test_intervention_time_derives_post(self):
        table = make_table(
            {
                "time": list(range(1, 21)),
                "outcome": [10 + 0.5 * t + (2 if t >= 11 else 0) for t in range(1, 21)],
            }
        )
        result = run_its(table, intervention_time=11)
        self.assertEqual(result["intervention_time"], 11)
        self.assertAlmostEqual(
            next(c for c in result["coefficients"] if c["term"] == "post")["estimate"],
            2.0,
            places=8,
        )

    def test_post_column_and_time_consistent(self):
        table = its_frame(n=20, t0=11)
        result = run_its(table, post_col="post", intervention_time=11)
        self.assertEqual(result["intervention_time"], 11)

    def test_inconsistent_intervention_time_raises(self):
        with self.assertRaises(DataError):
            run_its(its_frame(n=20, t0=11), post_col="post", intervention_time=15)

    def test_missing_post_spec_raises(self):
        table = make_table({"time": [1, 2, 3], "outcome": [1, 2, 3]})
        with self.assertRaises(DataError):
            run_its(table)

    def test_no_post_raises(self):
        table = make_table({"time": [1, 2, 3], "post": [0, 0, 0], "outcome": [1, 2, 3]})
        with self.assertRaises(DataError):
            run_its(table, post_col="post")

    def test_no_pre_raises(self):
        table = make_table({"time": [1, 2, 3], "post": [1, 1, 1], "outcome": [1, 2, 3]})
        with self.assertRaises(DataError):
            run_its(table, post_col="post")

    def test_non_monotone_post_raises(self):
        table = make_table(
            {"time": [1, 2, 3, 4], "post": [0, 1, 0, 1], "outcome": [1, 2, 3, 4]}
        )
        with self.assertRaises(DataError):
            run_its(table, post_col="post")

    def test_duplicate_time_raises(self):
        table = make_table(
            {"time": [1, 1, 2, 3], "post": [0, 0, 1, 1], "outcome": [1, 2, 3, 4]}
        )
        with self.assertRaises(DataError):
            run_its(table, post_col="post")

    def test_too_few_observations_raises(self):
        table = make_table({"time": [1, 2], "post": [0, 1], "outcome": [1, 2]})
        with self.assertRaises(DataError):
            run_its(table, post_col="post")


class TestItsStandardErrors(unittest.TestCase):
    def setUp(self):
        self.table = its_frame(n=36, t0=19, wiggle=0.6)

    def test_all_methods_supported(self):
        for method in SE_METHODS:
            result = run_its(self.table, post_col="post", se=method)
            self.assertEqual(result["se_method"], method)

    def test_ols_se_positive(self):
        result = run_its(self.table, post_col="post", se="ols")
        self.assertGreater(result["coefficients"][1]["std_error"], 0.0)

    def test_newey_west_se_differs(self):
        ols = run_its(self.table, post_col="post", se="ols")
        nw = run_its(self.table, post_col="post", se="newey-west")
        self.assertNotAlmostEqual(
            ols["coefficients"][2]["std_error"], nw["coefficients"][2]["std_error"], places=6
        )

    def test_newey_west_lag_changes_se(self):
        nw0 = run_its(self.table, post_col="post", se="newey-west", max_lag=0)
        nw5 = run_its(self.table, post_col="post", se="newey-west", max_lag=5)
        self.assertNotAlmostEqual(
            nw0["coefficients"][2]["std_error"], nw5["coefficients"][2]["std_error"], places=8
        )

    def test_ar1_rho_range(self):
        result = run_its(self.table, post_col="post", se="ar1-gls")
        self.assertGreater(result["ar1"]["rho"], -1.0)
        self.assertLess(result["ar1"]["rho"], 1.0)

    def test_ar1_loglik_and_aic(self):
        result = run_its(self.table, post_col="post", se="ar1-gls")
        ar = result["ar1"]
        self.assertTrue(math.isfinite(ar["log_likelihood"]))
        self.assertAlmostEqual(ar["aic"], -2 * ar["log_likelihood"] + 2 * (4 + 2), places=9)

    def test_ar1_bic(self):
        result = run_its(self.table, post_col="post", se="ar1-gls")
        ar = result["ar1"]
        self.assertAlmostEqual(
            ar["bic"], -2 * ar["log_likelihood"] + (4 + 2) * math.log(36), places=9
        )

    def test_ar1_reml(self):
        result = run_its(self.table, post_col="post", se="ar1-gls", gls_method="reml")
        self.assertEqual(result["ar1"]["method"], "reml")
        ml = run_its(self.table, post_col="post", se="ar1-gls", gls_method="ml")
        self.assertNotAlmostEqual(result["ar1"]["rho"], ml["ar1"]["rho"], places=8)

    def test_ar1_se_differs_from_ols(self):
        ols = run_its(self.table, post_col="post", se="ols")
        gls = run_its(self.table, post_col="post", se="ar1-gls")
        self.assertNotAlmostEqual(
            ols["coefficients"][1]["std_error"], gls["coefficients"][1]["std_error"], places=6
        )

    def test_invalid_se_raises(self):
        with self.assertRaises(DataError):
            run_its(self.table, post_col="post", se="bootstrap")

    def test_durbin_watson_range(self):
        result = run_its(self.table, post_col="post", se="ols")
        dw = result["autocorrelation"]["durbin_watson"]
        self.assertGreaterEqual(dw, 0.0)
        self.assertLessEqual(dw, 4.0)

    def test_ljung_box_df(self):
        result = run_its(self.table, post_col="post", se="ols")
        self.assertEqual(result["autocorrelation"]["ljung_box"]["df"], 4)

    def test_ljung_box_p_range(self):
        result = run_its(self.table, post_col="post", se="ols")
        p = result["autocorrelation"]["ljung_box"]["p_value"]
        self.assertGreaterEqual(p, 0.0)
        self.assertLessEqual(p, 1.0)

    def test_acf_keys(self):
        result = run_its(self.table, post_col="post", se="ols")
        for lag in (1, 2, 3, 4):
            self.assertIn(f"acf_lag_{lag}", result["autocorrelation"])


class TestItsDesign(unittest.TestCase):
    def test_covariate_recovery(self):
        table = its_frame(n=30, t0=16)
        cov = [math.sin(0.7 * t) for t in range(1, 31)]
        beta_cov = 0.8
        outcome = [y + beta_cov * c for y, c in zip(table.float_column("outcome"), cov)]
        table = make_table(
            {"time": table.float_column("time"), "post": table.float_column("post"),
             "outcome": outcome, "covariate": cov}
        )
        result = run_its(table, post_col="post", covariates=["covariate"])
        row = next(c for c in result["coefficients"] if c["term"] == "covariate")
        self.assertAlmostEqual(row["estimate"], beta_cov, places=8)

    def test_season_terms_present(self):
        table = its_frame(n=48, t0=25, season_period=12, season_amplitude=2.0)
        result = run_its(table, post_col="post", season_period=12, season_harmonics=2)
        terms = [c["term"] for c in result["coefficients"]]
        self.assertIn("season_sin_1", terms)
        self.assertIn("season_cos_1", terms)
        self.assertIn("season_sin_2", terms)
        self.assertIn("season_cos_2", terms)

    def test_season_recovers_amplitude(self):
        table = its_frame(n=48, t0=25, season_period=12, season_amplitude=2.0)
        result = run_its(table, post_col="post", season_period=12)
        sin_row = next(c for c in result["coefficients"] if c["term"] == "season_sin_1")
        self.assertAlmostEqual(sin_row["estimate"], 2.0, places=8)

    def test_invalid_season_period_raises(self):
        table = its_frame(n=20, t0=11)
        with self.assertRaises(DataError):
            run_its(table, post_col="post", season_period=1.0)

    def test_invalid_harmonics_raises(self):
        table = its_frame(n=20, t0=11)
        with self.assertRaises(DataError):
            run_its(table, post_col="post", season_period=12, season_harmonics=0)

    def test_build_design_shape(self):
        x, names = build_design([1.0, 2.0], [0, 1], 2.0, [], [], [], [])
        self.assertEqual(names, ["intercept", "time", "post", "time_after"])
        self.assertEqual(x[1], [1.0, 2.0, 1.0, 0.0])

    def test_horizon_list_parsing(self):
        self.assertEqual(horizon_list("1, 3,12"), [1, 3, 12])

    def test_horizon_list_invalid(self):
        with self.assertRaises(DataError):
            horizon_list("0,3")

    def test_horizon_list_non_numeric(self):
        with self.assertRaises(DataError):
            horizon_list("a,b")

    def test_horizon_list_empty(self):
        with self.assertRaises(DataError):
            horizon_list(",")

    def test_insufficient_parameters_raises(self):
        table = make_table({"time": [1, 2, 3], "post": [0, 1, 1], "outcome": [1, 2, 3]})
        with self.assertRaises(DataError):
            run_its(table, post_col="post")


if __name__ == "__main__":
    unittest.main()
