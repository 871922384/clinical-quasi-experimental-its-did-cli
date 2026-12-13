"""Tests for deterministic SVG generation."""

from __future__ import annotations

import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from clinical_its_did_cli._data import read_table
from clinical_its_did_cli.engines import run_did, run_its
from clinical_its_did_cli.svg import (
    _nice_step,
    _snap,
    _ticks,
    render_event_study_svg,
    render_its_svg,
)

ROOT = Path(__file__).resolve().parent.parent
COORD = re.compile(r'(?:x|y|cx|cy|x1|y1|x2|y2)="(-?\d+\.\d+)"')


def _its_result(se: str = "ols") -> dict:
    table = read_table(str(ROOT / "examples" / "its_hand_hygiene_monthly.csv"))
    return run_its(table, post_col="post", se=se)


def _event_result() -> dict:
    table = read_table(str(ROOT / "examples" / "did_readmission_panel.csv"))
    return run_did(table, event_study=True)


class TestSnapping(unittest.TestCase):
    def test_snap_formats_two_decimals(self):
        self.assertEqual(_snap(1.23456789), "1.23")

    def test_snap_negative_zero(self):
        self.assertEqual(_snap(-0.0000001), "0.00")

    def test_snap_rounds_to_nearest_hundredth(self):
        self.assertEqual(_snap(1.2345674), "1.23")
        self.assertEqual(_snap(1.236), "1.24")

    def test_nice_step_positive(self):
        self.assertGreater(_nice_step(10.0), 0.0)

    def test_ticks_cover_range(self):
        ticks = _ticks(0.0, 10.0)
        self.assertGreaterEqual(len(ticks), 3)
        self.assertAlmostEqual(ticks[0], 0.0, places=9)


class TestItsSvg(unittest.TestCase):
    def setUp(self):
        self.result = _its_result()
        self.svg = render_its_svg(self.result, "Hand hygiene")

    def test_starts_and_ends(self):
        self.assertTrue(self.svg.startswith("<svg"))
        self.assertTrue(self.svg.rstrip().endswith("</svg>"))

    def test_valid_xml(self):
        root = ET.fromstring(self.svg)
        self.assertTrue(root.tag.endswith("svg"))

    def test_deterministic(self):
        again = render_its_svg(_its_result(), "Hand hygiene")
        self.assertEqual(self.svg, again)

    def test_viewbox(self):
        root = ET.fromstring(self.svg)
        self.assertEqual(root.get("viewBox"), "0 0 960 560")

    def test_custom_size(self):
        svg = render_its_svg(self.result, "T", 800, 500)
        root = ET.fromstring(svg)
        self.assertEqual(root.get("width"), "800")
        self.assertEqual(root.get("height"), "500")
        self.assertEqual(root.get("viewBox"), "0 0 800 500")

    def test_observed_points_present(self):
        self.assertGreaterEqual(self.svg.count("<circle"), 48)

    def test_counterfactual_dashed(self):
        self.assertIn("stroke-dasharray", self.svg)
        self.assertIn("counterfactual", self.svg)

    def test_stats_box(self):
        self.assertIn("Model summary", self.svg)
        self.assertIn("Level change", self.svg)
        self.assertIn("Slope change", self.svg)

    def test_intervention_label(self):
        self.assertIn("intervention", self.svg)

    def test_title_escaped(self):
        svg = render_its_svg(self.result, "<Test & Co>")
        ET.fromstring(svg)
        self.assertIn("&lt;Test &amp; Co&gt;", svg)

    def test_no_nan(self):
        self.assertNotIn("nan", self.svg.lower())

    def test_no_inf(self):
        self.assertNotIn("inf", self.svg.lower())

    def test_coordinates_two_decimals(self):
        for value in COORD.findall(self.svg):
            self.assertRegex(value, r"^-?\d+\.\d{2}$")

    def test_no_negative_zero_coordinate(self):
        self.assertNotIn('="-0.00"', self.svg)

    def test_ar1_rho_in_summary(self):
        svg = render_its_svg(_its_result("ar1-gls"), "AR1")
        self.assertIn("rho =", svg)

    def test_gallery_bytes_match(self):
        gallery = ROOT / "gallery" / "its_hand_hygiene_ols.svg"
        self.assertTrue(gallery.exists())
        committed = gallery.read_text(encoding="utf-8")
        self.assertEqual(committed, render_its_svg(self.result, "Hand hygiene compliance: segmented regression"))


class TestEventSvg(unittest.TestCase):
    def setUp(self):
        self.result = _event_result()
        self.svg = render_event_study_svg(self.result, "Event study")

    def test_valid_xml(self):
        root = ET.fromstring(self.svg)
        self.assertTrue(root.tag.endswith("svg"))

    def test_deterministic(self):
        self.assertEqual(self.svg, render_event_study_svg(_event_result(), "Event study"))

    def test_reference_label(self):
        self.assertIn("reference tau = -1", self.svg)

    def test_pretrend_badge(self):
        self.assertIn("Pre-trend F(", self.svg)

    def test_zero_line(self):
        self.assertIn('y1="', self.svg)

    def test_error_bars_present(self):
        self.assertGreater(self.svg.count("<line"), 20)

    def test_all_taus_labelled(self):
        root = ET.fromstring(self.svg)
        labels = [el.text for el in root.iter() if el.tag.endswith("text")]
        for tau in self.result["event_study"]["taus"]:
            self.assertIn(str(tau), labels)

    def test_no_nan(self):
        self.assertNotIn("nan", self.svg.lower())

    def test_gallery_bytes_match(self):
        gallery = ROOT / "gallery" / "event_study_readmission.svg"
        committed = gallery.read_text(encoding="utf-8")
        self.assertEqual(committed, render_event_study_svg(self.result, "Readmission event study with pre-trend test"))


if __name__ == "__main__":
    unittest.main()
