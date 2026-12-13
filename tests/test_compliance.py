"""Compliance, packaging and reproducibility guardrails."""

from __future__ import annotations

import ast
import csv
import re
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import clinical_its_did_cli

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "clinical_its_did_cli"
EXAMPLES = ROOT / "examples"

TEXT_FILES = [
    ROOT / "README.md",
    ROOT / "CITATION.cff",
    ROOT / "docs" / "r-crosscheck.md",
    ROOT / "examples" / "r_cross_check.R",
]


class TestPackaging(unittest.TestCase):
    def test_version(self):
        self.assertEqual(clinical_its_did_cli.__version__, "1.0.0")

    def test_pyproject_version(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('version = "1.0.0"', text)

    def test_pyproject_no_dependencies(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("dependencies = []", text)

    def test_pyproject_console_script(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('clinical-its-did = "clinical_its_did_cli.cli:main"', text)

    def test_build_backend(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('build-backend = "setuptools.build_meta"', text)

    def test_python_requires(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('requires-python = ">=3.10"', text)

    def test_mit_license(self):
        text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertTrue(text.startswith("MIT License"))
        self.assertIn("Permission is hereby granted", text)

    def test_citation_version(self):
        text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("version: 1.0.0", text)
        self.assertIn("license: MIT", text)

    def test_no_compiled_or_native_sources(self):
        for path in SRC.rglob("*"):
            self.assertNotIn(path.suffix, {".c", ".so", ".dylib", ".pyd"})


class TestNoThirdPartyImports(unittest.TestCase):
    def test_imports_are_stdlib_or_local(self):
        allowed = set(sys.stdlib_module_names) | {"clinical_its_did_cli"}
        for path in SRC.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(top, allowed, f"{path}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        continue
                    top = (node.module or "").split(".")[0]
                    self.assertIn(top, allowed, f"{path}: from {node.module}")

    def test_no_common_data_stack_imports(self):
        banned = {"numpy", "pandas", "scipy", "statsmodels", "matplotlib", "six"}
        for path in SRC.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = {alias.name.split(".")[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    names = {(node.module or "").split(".")[0]}
                else:
                    continue
                self.assertFalse(names & banned, f"{path}: {names & banned}")


class TestSyntheticData(unittest.TestCase):
    def test_example_files_present(self):
        expected = {
            "its_hand_hygiene_monthly.csv",
            "its_seasonal_antibiotic_ddd.csv",
            "cits_amr_stewardship.csv",
            "did_readmission_panel.csv",
            "r_cross_check.R",
        }
        names = {path.name for path in EXAMPLES.iterdir()}
        self.assertTrue(expected <= names)

    def test_all_ids_are_synthetic(self):
        for path in EXAMPLES.glob("*.csv"):
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.reader(handle)
                header = next(reader)
                first = header[0]
                for row in reader:
                    if row:
                        self.assertTrue(
                            row[0].startswith("SYN-"),
                            f"{path.name}: identifier {row[0]!r} is not synthetic",
                        )

    def test_no_phi_keywords(self):
        banned = ["mrn", "medical record number", "date of birth", "patient name"]
        for path in EXAMPLES.glob("*.csv"):
            text = path.read_text(encoding="utf-8").lower()
            for word in banned:
                self.assertNotIn(word, text, f"{path.name} contains {word!r}")

    def test_no_real_hospital_names(self):
        names = ["mayo clinic", "cleveland clinic", "johns hopkins", "kaiser permanente"]
        for path in TEXT_FILES + list(EXAMPLES.glob("*.csv")):
            text = path.read_text(encoding="utf-8").lower()
            for name in names:
                self.assertNotIn(name, text, f"{path.name} mentions {name!r}")

    def test_readme_states_synthetic(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8").lower()
        self.assertIn("synthetic", text)
        self.assertIn("syn-", text)


class TestClaims(unittest.TestCase):
    def test_no_impact_factor_claims(self):
        for path in TEXT_FILES:
            text = path.read_text(encoding="utf-8").lower()
            self.assertNotIn("impact factor", text)
            self.assertNotIn("journal citation reports", text)
            self.assertNotIn("sci-hub", text)

    def test_no_paywall_bypass(self):
        for path in TEXT_FILES:
            text = path.read_text(encoding="utf-8").lower()
            self.assertNotIn("bypass paywall", text)
            self.assertNotIn("bypass the paywall", text)

    def test_no_mainland_llm_brand_mentions(self):
        brands = ["deepseek", "qwen", "ernie", "kimi", "doubao", "wenxin"]
        for path in TEXT_FILES + [ROOT / "pyproject.toml"]:
            text = path.read_text(encoding="utf-8").lower()
            for brand in brands:
                self.assertNotIn(brand, text)

    def test_no_clinical_advice(self):
        patterns = [
            r"you should prescribe",
            r"recommended dose",
            r"we recommend treatment",
            r"diagnose the patient",
        ]
        for path in TEXT_FILES:
            text = path.read_text(encoding="utf-8").lower()
            for pattern in patterns:
                self.assertIsNone(re.search(pattern, text))


class TestDocsAndGallery(unittest.TestCase):
    def test_readme_live_links(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        for link in [
            "https://jikeyan.cn/en/tools/",
            "https://global.jikeyan.cn/en/mesh/",
            "https://jikeyan.cn/download/",
        ]:
            self.assertIn(link, text)

    def test_readme_related_repos(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        for repo in [
            "jikeyan-research-mcp",
            "clinical-longitudinal-lmm-cli",
            "clinical-regression-models-cli",
        ]:
            self.assertIn(repo, text)

    def test_r_crosscheck_doc(self):
        text = (ROOT / "docs" / "r-crosscheck.md").read_text(encoding="utf-8")
        self.assertIn("R 4.6.1", text)
        self.assertIn("nlme", text)

    def test_r_script_uses_nlme(self):
        text = (ROOT / "examples" / "r_cross_check.R").read_text(encoding="utf-8")
        self.assertIn("library(nlme)", text)
        self.assertIn("corAR1", text)

    def test_gallery_has_svgs(self):
        files = sorted((ROOT / "gallery").glob("*.svg"))
        self.assertEqual(len(files), 4)
        for path in files:
            root = ET.parse(path).getroot()
            self.assertTrue(root.tag.endswith("svg"))

    def test_gallery_is_deterministic_on_disk(self):
        digest = {}
        for path in sorted((ROOT / "gallery").glob("*.svg")):
            digest[path.name] = path.read_bytes()
        self.assertEqual(len(set(digest.values())), len(digest))

    def test_workflow_matrix(self):
        text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        for version in ("3.10", "3.11", "3.12"):
            self.assertIn(f'"{version}"', text)
        self.assertIn("git diff --exit-code -- gallery", text)
        self.assertIn("r-version: \"4.6.1\"", text)


if __name__ == "__main__":
    unittest.main()
