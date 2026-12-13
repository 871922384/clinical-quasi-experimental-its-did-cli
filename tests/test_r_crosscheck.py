"""Cross-check the Python implementation against R 4.6.1 reference values.

These tests are skipped unless ``tests/r_reference_its_did.json`` exists.
CI generates it with ``Rscript examples/r_cross_check.R`` before running this
module.
"""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from clinical_its_did_cli._data import read_table
from clinical_its_did_cli.engines import run_cits, run_did, run_its

ROOT = Path(__file__).resolve().parent.parent
REF_PATH = ROOT / "tests" / "r_reference_its_did.json"


def _name(term: str) -> str:
    return {
        "intercept": "(Intercept)",
        "season_sin_1": "s1",
        "season_cos_1": "c1",
        "season_sin_2": "s2",
        "season_cos_2": "c2",
    }.get(term, term)


@unittest.skipUnless(REF_PATH.exists(), "R reference JSON not generated")
class TestItsAgainstR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = json.loads(REF_PATH.read_text(encoding="utf-8"))
        cls.table = read_table(str(ROOT / "examples" / "its_hand_hygiene_monthly.csv"))

    def test_r_version(self):
        self.assertIn("R version 4.6.1", self.ref["meta"]["r_version"])

    def test_ols_coefficients(self):
        result = run_its(self.table, post_col="post", se="ols")
        for row in result["coefficients"]:
            key = _name(row["term"])
            self.assertAlmostEqual(row["estimate"], self.ref["its_ols"]["coef"][key], places=11)
            self.assertAlmostEqual(row["std_error"], self.ref["its_ols"]["se"][key], places=11)

    def test_ols_rss_sigma(self):
        result = run_its(self.table, post_col="post", se="ols")
        self.assertAlmostEqual(result["model_fit"]["rss"], self.ref["its_ols"]["rss"], places=10)
        self.assertAlmostEqual(
            result["model_fit"]["residual_std_error"], self.ref["its_ols"]["sigma"], places=11
        )

    def test_durbin_watson(self):
        result = run_its(self.table, post_col="post", se="ols")
        self.assertAlmostEqual(
            result["autocorrelation"]["durbin_watson"],
            self.ref["its_ols"]["durbin_watson"],
            places=11,
        )

    def test_ljung_box(self):
        result = run_its(self.table, post_col="post", se="ols")
        self.assertAlmostEqual(
            result["autocorrelation"]["ljung_box"]["statistic"],
            self.ref["its_ols"]["ljung_box_q"],
            places=9,
        )

    def test_horizon_effects(self):
        result = run_its(self.table, post_col="post", se="ols")
        for got, want in zip(result["effects"]["horizons"], self.ref["its_ols"]["effects"]["horizons"]):
            self.assertAlmostEqual(got["absolute_effect"]["estimate"], want["absolute_effect"], places=10)
            self.assertAlmostEqual(got["absolute_effect"]["std_error"], want["absolute_se"], places=10)
            self.assertAlmostEqual(
                got["relative_percent"]["estimate"], want["relative_percent"], places=10
            )
            self.assertAlmostEqual(
                got["relative_percent"]["std_error"], want["relative_se"], places=9
            )

    def test_newey_west(self):
        result = run_its(self.table, post_col="post", se="newey-west")
        for row in result["coefficients"]:
            key = _name(row["term"])
            self.assertAlmostEqual(
                row["estimate"], self.ref["its_newey_west"]["coef"][key], places=11
            )
            self.assertAlmostEqual(
                row["std_error"], self.ref["its_newey_west"]["se"][key], places=11
            )

    def test_ar1_nlme_rho(self):
        result = run_its(self.table, post_col="post", se="ar1-gls", gls_method="ml")
        self.assertAlmostEqual(result["ar1"]["rho"], self.ref["its_ar1_ml"]["rho"], delta=1e-6)

    def test_ar1_nlme_loglik(self):
        result = run_its(self.table, post_col="post", se="ar1-gls", gls_method="ml")
        self.assertAlmostEqual(
            result["ar1"]["log_likelihood"], self.ref["its_ar1_ml"]["log_likelihood"], places=8
        )

    def test_ar1_nlme_aic_bic(self):
        result = run_its(self.table, post_col="post", se="ar1-gls", gls_method="ml")
        self.assertAlmostEqual(result["ar1"]["aic"], self.ref["its_ar1_ml"]["aic"], places=8)
        self.assertAlmostEqual(result["ar1"]["bic"], self.ref["its_ar1_ml"]["bic"], places=8)

    def test_ar1_refined_coefficients(self):
        result = run_its(self.table, post_col="post", se="ar1-gls", gls_method="ml")
        ref = self.ref["its_ar1_ml_refined"]
        for row in result["coefficients"]:
            key = _name(row["term"])
            self.assertAlmostEqual(row["estimate"], ref["coef"][key], delta=1e-6)
            self.assertAlmostEqual(row["std_error"], ref["se"][key], delta=1e-6)

    def test_ar1_reml_refined(self):
        result = run_its(self.table, post_col="post", se="ar1-gls", gls_method="reml")
        ref = self.ref["its_ar1_reml_refined"]
        self.assertAlmostEqual(result["ar1"]["rho"], ref["rho"], delta=1e-6)
        self.assertAlmostEqual(
            result["ar1"]["log_likelihood"], ref["log_likelihood"], places=8
        )
        for row in result["coefficients"]:
            key = _name(row["term"])
            self.assertAlmostEqual(row["estimate"], ref["coef"][key], delta=1e-6)
            self.assertAlmostEqual(row["std_error"], ref["se"][key], delta=1e-6)

    def test_seasonal_ar1_refined(self):
        table = read_table(str(ROOT / "examples" / "its_seasonal_antibiotic_ddd.csv"))
        result = run_its(table, post_col="post", se="ar1-gls", season_period=12)
        ref = self.ref["its_seasonal_ar1_ml_refined"]
        self.assertAlmostEqual(result["ar1"]["rho"], ref["rho"], delta=1e-6)
        self.assertAlmostEqual(
            result["ar1"]["log_likelihood"], ref["log_likelihood"], places=8
        )
        for row in result["coefficients"]:
            key = _name(row["term"])
            self.assertAlmostEqual(row["estimate"], ref["coef"][key], delta=1e-6)
            self.assertAlmostEqual(row["std_error"], ref["se"][key], delta=1e-6)


@unittest.skipUnless(REF_PATH.exists(), "R reference JSON not generated")
class TestCitsAgainstR(unittest.TestCase):
    def test_coefficients(self):
        ref = json.loads(REF_PATH.read_text(encoding="utf-8"))
        table = read_table(str(ROOT / "examples" / "cits_amr_stewardship.csv"))
        result = run_cits(table, post_col="post")
        for row in result["coefficients"]:
            key = _name(row["term"])
            self.assertAlmostEqual(row["estimate"], ref["cits_ols"]["coef"][key], places=11)
            self.assertAlmostEqual(row["std_error"], ref["cits_ols"]["se"][key], places=11)

    def test_durbin_watson(self):
        ref = json.loads(REF_PATH.read_text(encoding="utf-8"))
        table = read_table(str(ROOT / "examples" / "cits_amr_stewardship.csv"))
        result = run_cits(table, post_col="post")
        self.assertAlmostEqual(
            result["autocorrelation"]["durbin_watson"],
            ref["cits_ols"]["durbin_watson"],
            places=11,
        )


@unittest.skipUnless(REF_PATH.exists(), "R reference JSON not generated")
class TestDidAgainstR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = json.loads(REF_PATH.read_text(encoding="utf-8"))
        cls.table = read_table(str(ROOT / "examples" / "did_readmission_panel.csv"))

    def test_att(self):
        result = run_did(self.table, event_study=True)
        self.assertAlmostEqual(result["att"]["estimate"], self.ref["did_att"]["estimate"], places=10)
        self.assertAlmostEqual(result["att"]["std_error"], self.ref["did_att"]["se"], places=10)
        self.assertAlmostEqual(result["att"]["ci_low"], self.ref["did_att"]["ci_low"], places=10)
        self.assertAlmostEqual(result["att"]["ci_high"], self.ref["did_att"]["ci_high"], places=10)

    def test_event_coefficients(self):
        result = run_did(self.table, event_study=True)
        ref = self.ref["event_study"]
        self.assertEqual(result["event_study"]["taus"], ref["taus"])
        for row, est, se, lo, hi in zip(
            result["event_study"]["coefficients"],
            ref["estimate"],
            ref["se"],
            ref["ci_low"],
            ref["ci_high"],
        ):
            self.assertAlmostEqual(row["estimate"], est, places=10)
            self.assertAlmostEqual(row["std_error"], se, places=10)
            self.assertAlmostEqual(row["ci_low"], lo, places=10)
            self.assertAlmostEqual(row["ci_high"], hi, places=10)

    def test_pre_trend_test(self):
        result = run_did(self.table, event_study=True)
        ref = self.ref["event_study"]
        pt = result["event_study"]["pre_trend_test"]
        self.assertEqual(pt["df_num"], ref["pre_trend_df_num"])
        self.assertEqual(pt["df_den"], ref["pre_trend_df_den"])
        self.assertAlmostEqual(pt["statistic"], ref["pre_trend_F"], places=10)
        self.assertAlmostEqual(pt["p_value"], ref["pre_trend_p"], places=10)


if __name__ == "__main__":
    unittest.main()
