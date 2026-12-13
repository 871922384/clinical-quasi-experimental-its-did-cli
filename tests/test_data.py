"""Tests for CSV/JSON input handling."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from clinical_its_did_cli._data import (
    DataError,
    Table,
    read_csv,
    read_json,
    read_table,
    require_balanced_panel,
)


class DataTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name: str, text: str) -> str:
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return str(path)


class TestCsv(DataTestCase):
    def test_reads_basic_csv(self):
        path = self.write("a.csv", "time,outcome\n1,2.5\n2,3.5\n")
        table = read_csv(path)
        self.assertEqual(table.n_rows, 2)
        self.assertEqual(table.float_column("time"), [1.0, 2.0])
        self.assertEqual(table.float_column("outcome"), [2.5, 3.5])

    def test_bom_header(self):
        path = self.write("bom.csv", "\ufefftime,outcome\n1,2\n")
        table = read_csv(path)
        self.assertTrue(table.has("time"))

    def test_blank_rows_skipped(self):
        path = self.write("blank.csv", "time,outcome\n1,2\n\n , \n2,4\n")
        self.assertEqual(read_csv(path).n_rows, 2)

    def test_ragged_row_raises(self):
        path = self.write("ragged.csv", "time,outcome\n1,2\n2\n")
        with self.assertRaises(DataError):
            read_csv(path)

    def test_duplicate_columns_raise(self):
        path = self.write("dup.csv", "time,time\n1,2\n")
        with self.assertRaises(DataError):
            read_csv(path)

    def test_empty_file_raises(self):
        path = self.write("empty.csv", "")
        with self.assertRaises(DataError):
            read_csv(path)

    def test_header_only_raises(self):
        path = self.write("head.csv", "time,outcome\n")
        with self.assertRaises(DataError):
            read_csv(path)

    def test_missing_file_raises(self):
        with self.assertRaises(DataError):
            read_csv(str(self.dir / "nope.csv"))

    def test_nonnumeric_column_raises(self):
        path = self.write("text.csv", "time,outcome\n1,abc\n")
        table = read_csv(path)
        with self.assertRaises(DataError):
            table.float_column("outcome")

    def test_binary_column_accepts_zero_one(self):
        path = self.write("bin.csv", "post\n0\n1\n")
        self.assertEqual(read_csv(path).binary_column("post"), [0, 1])

    def test_binary_column_rejects_two(self):
        path = self.write("bin2.csv", "post\n0\n2\n")
        with self.assertRaises(DataError):
            read_csv(path).binary_column("post")

    def test_missing_column_message(self):
        path = self.write("miss.csv", "time\n1\n")
        with self.assertRaises(DataError) as ctx:
            read_csv(path).float_column("outcome")
        self.assertIn("missing required column", str(ctx.exception))


class TestJson(DataTestCase):
    def test_list_of_objects(self):
        path = self.write(
            "a.json", json.dumps([{"time": 1, "outcome": 2.5}, {"time": 2, "outcome": 3.0}])
        )
        table = read_json(path)
        self.assertEqual(table.n_rows, 2)
        self.assertEqual(table.float_column("time"), [1.0, 2.0])

    def test_data_wrapper(self):
        path = self.write("b.json", json.dumps({"data": [{"time": 1, "outcome": 2}]}))
        self.assertEqual(read_json(path).n_rows, 1)

    def test_rows_wrapper(self):
        path = self.write("c.json", json.dumps({"rows": [{"x": 1}, {"x": 2}]}))
        self.assertEqual(read_json(path).n_rows, 2)

    def test_bool_becomes_numeric(self):
        path = self.write("d.json", json.dumps([{"post": True}, {"post": False}]))
        self.assertEqual(read_json(path).float_column("post"), [1.0, 0.0])

    def test_missing_key_becomes_none_and_errors(self):
        path = self.write("e.json", json.dumps([{"time": 1}, {"time": 2, "outcome": 3}]))
        table = read_json(path)
        with self.assertRaises(DataError):
            table.float_column("outcome")

    def test_invalid_json_raises(self):
        path = self.write("f.json", "{not json")
        with self.assertRaises(DataError):
            read_json(path)

    def test_non_list_payload_raises(self):
        path = self.write("g.json", json.dumps({"foo": 1}))
        with self.assertRaises(DataError):
            read_json(path)

    def test_empty_records_raise(self):
        path = self.write("h.json", "[]")
        with self.assertRaises(DataError):
            read_json(path)

    def test_records_must_be_objects(self):
        path = self.write("i.json", json.dumps([1, 2]))
        with self.assertRaises(DataError):
            read_json(path)

    def test_missing_file(self):
        with self.assertRaises(DataError):
            read_json(str(self.dir / "absent.json"))


class TestAutoDetect(DataTestCase):
    def test_csv_extension(self):
        path = self.write("x.csv", "time,outcome\n1,2\n")
        self.assertEqual(read_table(path).n_rows, 1)

    def test_json_extension(self):
        path = self.write("x.json", json.dumps([{"time": 1, "outcome": 2}]))
        self.assertEqual(read_table(path).n_rows, 1)

    def test_content_sniff_json(self):
        path = self.write("x.dat", json.dumps([{"time": 1, "outcome": 2}]))
        self.assertEqual(read_table(path).n_rows, 1)

    def test_content_sniff_csv(self):
        path = self.write("y.dat", "time,outcome\n1,2\n")
        self.assertEqual(read_table(path).n_rows, 1)

    def test_explicit_format(self):
        path = self.write("z.txt", "time,outcome\n1,2\n")
        self.assertEqual(read_table(path, "csv").n_rows, 1)

    def test_unknown_format_raises(self):
        with self.assertRaises(DataError):
            read_table("whatever", "xml")


class TestTableAndPanel(unittest.TestCase):
    def test_subset(self):
        table = Table({"time": [1, 2, 3], "outcome": [4, 5, 6]}, 3)
        sub = table.subset([0, 2])
        self.assertEqual(sub.n_rows, 2)
        self.assertEqual(sub.float_column("time"), [1.0, 3.0])

    def test_string_column(self):
        table = Table({"unit": ["SYN-A", "SYN-B"]}, 2)
        self.assertEqual(table.string_column("unit"), ["SYN-A", "SYN-B"])

    def test_balanced_panel_ok(self):
        require_balanced_panel(["a", "a", "b", "b"], [1, 2, 1, 2])

    def test_balanced_panel_duplicate_raises(self):
        with self.assertRaises(DataError):
            require_balanced_panel(["a", "a"], [1, 1])

    def test_balanced_panel_missing_period_raises(self):
        with self.assertRaises(DataError):
            require_balanced_panel(["a", "a", "b"], [1, 2, 1])

    def test_balanced_panel_mismatched_periods_raises(self):
        with self.assertRaises(DataError):
            require_balanced_panel(["a", "a", "b", "b"], [1, 2, 2, 3])

    def test_balanced_panel_empty_raises(self):
        with self.assertRaises(DataError):
            require_balanced_panel([], [])


if __name__ == "__main__":
    unittest.main()
