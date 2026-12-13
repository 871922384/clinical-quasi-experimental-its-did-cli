"""Tests for two-way fixed effects DiD and event studies."""

from __future__ import annotations

import math
import unittest

from clinical_its_did_cli._data import DataError
from clinical_its_did_cli.engines import run_did
from tests.helpers import did_frame, make_table


class TestDidAtt(unittest.TestCase):
    def setUp(self):
        self.table = did_frame(units=8, periods=8, t0=5, att=-1.5)
        self.result = run_did(self.table)

    def test_att_exact(self):
        self.assertAlmostEqual(self.result["att"]["estimate"], -1.5, places=9)

    def test_counts(self):
        self.assertEqual(self.result["n_units"], 8)
        self.assertEqual(self.result["n_periods"], 8)
        self.assertEqual(self.result["n_observations"], 64)
        self.assertEqual(self.result["n_treated_units"], 4)
        self.assertEqual(self.result["n_control_units"], 4)

    def test_treatment_time(self):
        self.assertEqual(self.result["treatment_time"], 5)

    def test_df_residual(self):
        self.assertEqual(self.result["model_fit"]["df_residual"], 48)

    def test_coefficient_count(self):
        self.assertEqual(len(self.result["coefficients"]), 16)

    def test_r_squared(self):
        self.assertAlmostEqual(self.result["model_fit"]["r_squared"], 1.0, places=9)

    def test_att_row_present(self):
        self.assertIn("estimate", self.result["att"])
        self.assertIn("ci_low", self.result["att"])
        self.assertIn("ci_high", self.result["att"])

    def test_no_event_study_by_default(self):
        self.assertIsNone(self.result["event_study"])

    def test_se_method_label(self):
        self.assertIn("CR1", self.result["se_method"])


class TestDidClusterSe(unittest.TestCase):
    def setUp(self):
        self.table = did_frame(units=10, periods=8, t0=5, att=-1.5, wiggle=0.6)

    def test_se_positive(self):
        result = run_did(self.table)
        self.assertGreater(result["att"]["std_error"], 0.0)

    def test_t_and_p_finite(self):
        result = run_did(self.table)
        self.assertTrue(math.isfinite(result["att"]["t_value"]))
        self.assertTrue(math.isfinite(result["att"]["p_value"]))

    def test_ci_ordering(self):
        result = run_did(self.table)
        self.assertLessEqual(result["att"]["ci_low"], result["att"]["ci_high"])

    def test_ci_width_matches_t(self):
        result = run_did(self.table)
        half_width = (result["att"]["ci_high"] - result["att"]["ci_low"]) / 2.0
        # t critical value is about 2 for these degrees of freedom
        self.assertGreater(half_width, 1.5 * result["att"]["std_error"])
        self.assertLess(half_width, 2.5 * result["att"]["std_error"])

    def test_att_estimate_close(self):
        result = run_did(self.table)
        self.assertAlmostEqual(result["att"]["estimate"], -1.5, delta=0.25)


class TestDidEventStudy(unittest.TestCase):
    def setUp(self):
        self.table = did_frame(units=8, periods=8, t0=5, att=-1.5, dynamic=-0.3)
        self.result = run_did(self.table, event_study=True)
        self.event = self.result["event_study"]

    def test_taus(self):
        self.assertEqual(self.event["taus"], [-4, -3, -2, 0, 1, 2, 3])

    def test_reference_omitted(self):
        self.assertNotIn(-1, self.event["taus"])

    def test_reference_period(self):
        self.assertEqual(self.event["reference_period"], -1)

    def test_pre_taus(self):
        self.assertEqual(self.event["pre_taus"], [-4, -3, -2])

    def test_coefficient_count(self):
        self.assertEqual(len(self.event["coefficients"]), 7)

    def test_dynamic_effect_recovery(self):
        rows = {row["tau"]: row for row in self.event["coefficients"]}
        for tau in (0, 1, 2, 3):
            self.assertAlmostEqual(rows[tau]["estimate"], -1.5 - 0.3 * tau, places=8)

    def test_pre_coefficients_near_zero(self):
        for row in self.event["coefficients"]:
            if row["tau"] < -1:
                self.assertLess(abs(row["estimate"]), 1e-8)

    def test_pre_trend_df(self):
        self.assertEqual(self.event["pre_trend_test"]["df_num"], 3)

    def test_pre_trend_p_range(self):
        p = self.event["pre_trend_test"]["p_value"]
        self.assertGreaterEqual(p, 0.0)
        self.assertLessEqual(p, 1.0)

    def test_pre_trend_null_label(self):
        self.assertIn("zero", self.event["pre_trend_test"]["null"])

    def test_event_se_nonnegative(self):
        for row in self.event["coefficients"]:
            self.assertGreaterEqual(row["std_error"], 0.0)

    def test_noisy_event_se_positive(self):
        table = did_frame(units=8, periods=8, t0=5, att=-1.5, dynamic=-0.3, wiggle=0.3)
        event = run_did(table, event_study=True)["event_study"]
        for row in event["coefficients"]:
            self.assertGreater(row["std_error"], 0.0)

    def test_event_ci_ordering(self):
        for row in self.event["coefficients"]:
            self.assertLessEqual(row["ci_low"], row["ci_high"])

    def test_model_fit_present(self):
        self.assertIn("r_squared", self.event["model_fit"])


class TestDidEventStudyExact(unittest.TestCase):
    def test_zero_pre_trend_exact(self):
        table = did_frame(units=8, periods=8, t0=5, att=-1.5)
        event = run_did(table, event_study=True)["event_study"]
        for row in event["coefficients"]:
            if row["tau"] < -1:
                self.assertAlmostEqual(row["estimate"], 0.0, places=8)

    def test_exact_dynamic_recovery(self):
        table = did_frame(units=8, periods=8, t0=5, att=-1.5, dynamic=-0.3)
        event = run_did(table, event_study=True)["event_study"]
        rows = {row["tau"]: row["estimate"] for row in event["coefficients"]}
        for tau in (0, 1, 2, 3):
            self.assertAlmostEqual(rows[tau], -1.5 - 0.3 * tau, places=8)


class TestDidAlternativeReference(unittest.TestCase):
    def test_reference_minus_two(self):
        table = did_frame(units=8, periods=8, t0=5, att=-1.5, wiggle=0.2)
        event = run_did(table, event_study=True, reference_period=-2)["event_study"]
        self.assertEqual(event["reference_period"], -2)
        self.assertNotIn(-2, event["taus"])
        self.assertEqual(event["pre_taus"], [-4, -3])

    def test_missing_reference_raises(self):
        table = did_frame(units=8, periods=8, t0=5, att=-1.5)
        with self.assertRaises(DataError):
            run_did(table, event_study=True, reference_period=-9)


class TestDidCovariates(unittest.TestCase):
    def test_covariate_recovery(self):
        table = did_frame(units=8, periods=8, t0=5, att=-1.5, covariates=True)
        result = run_did(table, covariates=["covariate"])
        row = next(c for c in result["coefficients"] if c["term"] == "covariate")
        self.assertAlmostEqual(row["estimate"], 0.25, places=8)

    def test_covariate_changes_att(self):
        base = did_frame(units=8, periods=8, t0=5, att=-1.5)
        with_cov = did_frame(units=8, periods=8, t0=5, att=-1.5, covariates=True)
        a = run_did(base)["att"]["estimate"]
        b = run_did(with_cov, covariates=["covariate"])["att"]["estimate"]
        self.assertAlmostEqual(a, b, places=8)


class TestDidValidation(unittest.TestCase):
    def test_no_control_units_raises(self):
        table = did_frame(units=6, periods=6, t0=4)
        cols = {
            "unit": table.string_column("unit"),
            "time": table.float_column("time"),
            "treated": [1] * table.n_rows,
            "post": table.float_column("post"),
            "outcome": table.float_column("outcome"),
        }
        with self.assertRaises(DataError):
            run_did(make_table(cols))

    def test_varying_treated_status_raises(self):
        table = did_frame(units=6, periods=6, t0=4)
        treated = table.float_column("treated")
        treated[0] = 0
        with self.assertRaises(DataError):
            run_did(make_table({
                "unit": table.string_column("unit"),
                "time": table.float_column("time"),
                "treated": treated,
                "post": table.float_column("post"),
                "outcome": table.float_column("outcome"),
            }))

    def test_unbalanced_panel_raises(self):
        table = did_frame(units=6, periods=6, t0=4)
        keep = list(range(table.n_rows - 1))
        with self.assertRaises(DataError):
            run_did(table.subset(keep))

    def test_staggered_adoption_raises(self):
        table = did_frame(units=6, periods=8, t0=5)
        post = table.float_column("post")
        unit = table.string_column("unit")
        # Move the first treated unit's adoption one period later.
        for i, (u, t) in enumerate(zip(unit, table.float_column("time"))):
            if u == "SYN-U00" and t == 5:
                post[i] = 0
        with self.assertRaises(DataError):
            run_did(make_table({
                "unit": unit,
                "time": table.float_column("time"),
                "treated": table.float_column("treated"),
                "post": post,
                "outcome": table.float_column("outcome"),
            }))

    def test_treated_unit_without_post_raises(self):
        table = did_frame(units=6, periods=6, t0=4)
        post = table.float_column("post")
        unit = table.string_column("unit")
        for i, u in enumerate(unit):
            if u == "SYN-U00":
                post[i] = 0
        with self.assertRaises(DataError):
            run_did(make_table({
                "unit": unit,
                "time": table.float_column("time"),
                "treated": table.float_column("treated"),
                "post": post,
                "outcome": table.float_column("outcome"),
            }))

    def test_event_study_needs_pre_lead(self):
        table = did_frame(units=6, periods=6, t0=2)
        with self.assertRaises(DataError):
            run_did(table, event_study=True)

    def test_non_integer_time_raises(self):
        table = did_frame(units=6, periods=6, t0=3)
        times = [0.5 * t for t in table.float_column("time")]
        with self.assertRaises(DataError):
            run_did(make_table({
                "unit": table.string_column("unit"),
                "time": times,
                "treated": table.float_column("treated"),
                "post": table.float_column("post"),
                "outcome": table.float_column("outcome"),
            }), event_study=True)

    def test_missing_outcome_raises(self):
        table = did_frame(units=6, periods=6, t0=4)
        with self.assertRaises(DataError):
            run_did(make_table({
                "unit": table.string_column("unit"),
                "time": table.float_column("time"),
                "treated": table.float_column("treated"),
                "post": table.float_column("post"),
            }))


if __name__ == "__main__":
    unittest.main()
