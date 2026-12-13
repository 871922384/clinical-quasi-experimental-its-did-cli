"""Tests for the command-line interface."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from clinical_its_did_cli.cli import _json_safe, main

ROOT = Path(__file__).resolve().parent.parent
ITS = str(ROOT / "examples" / "its_hand_hygiene_monthly.csv")
SEASONAL = str(ROOT / "examples" / "its_seasonal_antibiotic_ddd.csv")
CITS = str(ROOT / "examples" / "cits_amr_stewardship.csv")
DID = str(ROOT / "examples" / "did_readmission_panel.csv")


def run(args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(args)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 2
    return code, out.getvalue(), err.getvalue()


class TestVersionAndEngines(unittest.TestCase):
    def test_version_exit(self):
        code, out, _ = run(["--version"])
        self.assertEqual(code, 0)
        self.assertIn("1.0.0", out)

    def test_engines_human(self):
        code, out, _ = run(["engines"])
        self.assertEqual(code, 0)
        self.assertIn("its", out)
        self.assertIn("controlled ITS", out)

    def test_engines_json(self):
        code, out, _ = run(["engines", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["version"], "1.0.0")
        names = {e["name"] for e in payload["engines"]}
        self.assertIn("plot-event-study", names)

    def test_no_command_errors(self):
        code, _, err = run([])
        self.assertEqual(code, 2)
        self.assertIn("usage", err.lower())


class TestItsCommand(unittest.TestCase):
    def test_json_output(self):
        code, out, _ = run(["its", "--input", ITS, "--post", "post", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["engine"], "its")
        self.assertEqual(payload["n_observations"], 48)

    def test_human_output(self):
        code, out, _ = run(["its", "--input", ITS, "--post", "post"])
        self.assertEqual(code, 0)
        self.assertIn("Durbin-Watson", out)
        self.assertIn("Immediate level change", out)

    def test_newey_west(self):
        code, out, _ = run(
            ["its", "--input", ITS, "--post", "post", "--se", "newey-west", "--json"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["se_method"], "newey-west")

    def test_ar1_gls(self):
        code, out, _ = run(
            ["its", "--input", ITS, "--post", "post", "--se", "ar1-gls", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertIsNotNone(payload["ar1"])
        self.assertGreater(payload["ar1"]["rho"], -1.0)

    def test_horizons_option(self):
        code, out, _ = run(
            ["its", "--input", ITS, "--post", "post", "--horizons", "1,2", "--json"]
        )
        self.assertEqual(code, 0)
        self.assertEqual([h["horizon"] for h in json.loads(out)["effects"]["horizons"]], [1, 2])

    def test_intervention_time_option(self):
        code, out, _ = run(
            ["its", "--input", ITS, "--intervention-time", "25", "--json"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["intervention_time"], 25)

    def test_season_option(self):
        code, out, _ = run(
            ["its", "--input", SEASONAL, "--post", "post", "--season-period", "12", "--json"]
        )
        self.assertEqual(code, 0)
        terms = [c["term"] for c in json.loads(out)["coefficients"]]
        self.assertIn("season_sin_1", terms)

    def test_bad_se_choice(self):
        code, _, err = run(["its", "--input", ITS, "--post", "post", "--se", "bogus"])
        self.assertEqual(code, 2)
        self.assertIn("invalid choice", err)

    def test_missing_file(self):
        code, _, err = run(["its", "--input", "does_not_exist.csv", "--post", "post"])
        self.assertEqual(code, 2)
        self.assertIn("not found", err)

    def test_missing_column(self):
        code, _, err = run(["its", "--input", ITS, "--post", "nope"])
        self.assertEqual(code, 2)
        self.assertIn("missing required column", err)

    def test_no_post_option(self):
        code, _, err = run(["its", "--input", ITS])
        self.assertEqual(code, 2)
        self.assertIn("post", err)


class TestCitsCommand(unittest.TestCase):
    def test_json(self):
        code, out, _ = run(["cits", "--input", CITS, "--post", "post", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["engine"], "cits")
        self.assertEqual(payload["n_treated"], 36)

    def test_cluster(self):
        code, out, _ = run(
            ["cits", "--input", CITS, "--post", "post", "--se", "cluster", "--json"]
        )
        self.assertEqual(code, 0)
        self.assertIn("note", json.loads(out)["diagnostics"])

    def test_human(self):
        code, out, _ = run(["cits", "--input", CITS, "--post", "post"])
        self.assertEqual(code, 0)
        self.assertIn("Pre-intervention slope difference", out)


class TestDidCommand(unittest.TestCase):
    def test_json(self):
        code, out, _ = run(["did", "--input", DID, "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["engine"], "did")
        self.assertIsNone(payload["event_study"])

    def test_event_study(self):
        code, out, _ = run(["did", "--input", DID, "--event-study", "--json"])
        self.assertEqual(code, 0)
        event = json.loads(out)["event_study"]
        self.assertNotIn(-1, event["taus"])
        self.assertEqual(event["pre_trend_test"]["df_num"], 4)

    def test_human_event_study(self):
        code, out, _ = run(["did", "--input", DID, "--event-study"])
        self.assertEqual(code, 0)
        self.assertIn("Joint pre-trend test", out)

    def test_reference_period(self):
        code, out, _ = run(
            ["did", "--input", DID, "--event-study", "--reference-period", "-2", "--json"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["event_study"]["reference_period"], -2)


class TestPlots(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_plot_its(self):
        path = self.dir / "its.svg"
        code, out, _ = run(
            ["plot-its", "--input", ITS, "--post", "post", "--se", "ar1-gls",
             "--output", str(path), "--title", "Test plot"]
        )
        self.assertEqual(code, 0)
        self.assertIn("wrote", out)
        root = ET.parse(path).getroot()
        self.assertTrue(root.tag.endswith("svg"))

    def test_plot_event_study(self):
        path = self.dir / "event.svg"
        code, _, _ = run(
            ["plot-event-study", "--input", DID, "--output", str(path)]
        )
        self.assertEqual(code, 0)
        text = path.read_text(encoding="utf-8")
        self.assertIn("Pre-trend F(", text)

    def test_plot_json_summary(self):
        path = self.dir / "its.svg"
        code, out, _ = run(
            ["plot-its", "--input", ITS, "--post", "post",
             "--output", str(path), "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["engine"], "plot-its")
        self.assertGreater(payload["bytes"], 1000)

    def test_plot_requires_output(self):
        code, _, err = run(["plot-its", "--input", ITS, "--post", "post"])
        self.assertEqual(code, 2)
        self.assertIn("--output", err)


class TestRCode(unittest.TestCase):
    def test_its_ols(self):
        code, out, _ = run(["its", "--input", ITS, "--post", "post", "--r-code"])
        self.assertEqual(code, 0)
        self.assertIn("lm(", out)
        self.assertIn("read.csv", out)
        self.assertIn("summary(m)", out)

    def test_its_nw(self):
        code, out, _ = run(
            ["its", "--input", ITS, "--post", "post", "--se", "newey-west", "--r-code"]
        )
        self.assertEqual(code, 0)
        self.assertIn("newey_west_vcov(m", out)

    def test_its_gls(self):
        code, out, _ = run(
            ["its", "--input", ITS, "--post", "post", "--se", "ar1-gls", "--r-code"]
        )
        self.assertEqual(code, 0)
        self.assertIn("library(nlme)", out)
        self.assertIn("gls(", out)

    def test_cits(self):
        code, out, _ = run(["cits", "--input", CITS, "--post", "post", "--r-code"])
        self.assertEqual(code, 0)
        self.assertIn("time_group", out)

    def test_did(self):
        code, out, _ = run(["did", "--input", DID, "--event-study", "--r-code"])
        self.assertEqual(code, 0)
        self.assertIn("cluster_vcov", out)
        self.assertIn("pre-trend", out)


class TestErrorHandling(unittest.TestCase):
    def test_unknown_command(self):
        code, _, err = run(["frobnicate"])
        self.assertEqual(code, 2)
        self.assertIn("invalid choice", err)

    def test_rank_deficient_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            rows = ["time,post,outcome,cov"]
            for t in range(1, 13):
                rows.append(f"{t},{1 if t >= 7 else 0},{10 + t}, {t}")
            path.write_text("\n".join(rows), encoding="utf-8")
            code, _, err = run(
                ["its", "--input", str(path), "--post", "post", "--covariate", "cov"]
            )
            self.assertEqual(code, 2)
            self.assertIn("rank deficient", err)

    def test_non_finite_values_become_null(self):
        self.assertIsNone(_json_safe(float("nan")))
        self.assertIsNone(_json_safe(float("inf")))
        self.assertEqual(_json_safe({"a": [1.0, float("-inf")]}), {"a": [1.0, None]})
        self.assertEqual(_json_safe("x"), "x")

    def test_nonnumeric_outcome(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text("time,post,outcome\n1,0,x\n2,0,2\n3,1,3\n4,1,4\n", encoding="utf-8")
            code, _, err = run(["its", "--input", str(path), "--post", "post"])
            self.assertEqual(code, 2)
            self.assertIn("not numeric", err)


if __name__ == "__main__":
    unittest.main()
