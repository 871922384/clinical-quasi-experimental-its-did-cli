"""Tabular input handling for CSV and JSON sources.

Only the Python standard library is used.  The reader is deliberately strict:
explicit errors are preferable to silently coercing malformed clinical data.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Dict, Iterable, List, Optional


class DataError(ValueError):
    """Raised for malformed or clinically invalid input data."""


class Table:
    """A column-oriented table with float columns and string identifiers."""

    def __init__(self, columns: Dict[str, List[object]], n_rows: int):
        self.columns = columns
        self.n_rows = n_rows

    def has(self, name: str) -> bool:
        return name in self.columns

    def require(self, name: str) -> None:
        if name not in self.columns:
            raise DataError(
                f"missing required column {name!r}; available columns: "
                + ", ".join(sorted(self.columns))
            )

    def float_column(self, name: str) -> List[float]:
        self.require(name)
        out: List[float] = []
        for i, value in enumerate(self.columns[name]):
            try:
                out.append(float(value))
            except (TypeError, ValueError) as exc:
                raise DataError(
                    f"column {name!r} row {i + 2} is not numeric: {value!r}"
                ) from exc
        return out

    def string_column(self, name: str) -> List[str]:
        self.require(name)
        return [str(value) for value in self.columns[name]]

    def binary_column(self, name: str) -> List[int]:
        values = self.float_column(name)
        out: List[int] = []
        for i, value in enumerate(values):
            if value not in (0.0, 1.0):
                raise DataError(
                    f"column {name!r} row {i + 2} must be 0/1, got {value!r}"
                )
            out.append(int(value))
        return out

    def subset(self, indices: Iterable[int]) -> "Table":
        idx = list(indices)
        return Table(
            {name: [values[i] for i in idx] for name, values in self.columns.items()},
            len(idx),
        )


def _parse_scalar(value: str) -> object:
    text = value.strip()
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return text


def read_csv(path: str) -> Table:
    if not os.path.exists(path):
        raise DataError(f"input file not found: {path}")
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            raise DataError("empty CSV file") from None
        header = [h.strip() for h in header]
        if len(set(header)) != len(header):
            raise DataError("duplicate column names in CSV header")
        columns: Dict[str, List[object]] = {name: [] for name in header}
        n_rows = 0
        for row_no, row in enumerate(reader, start=2):
            if not row or all(cell.strip() == "" for cell in row):
                continue
            if len(row) != len(header):
                raise DataError(
                    f"row {row_no} has {len(row)} fields but header has {len(header)}"
                )
            for name, cell in zip(header, row):
                columns[name].append(_parse_scalar(cell))
            n_rows += 1
    if n_rows == 0:
        raise DataError("CSV contains no data rows")
    return Table(columns, n_rows)


def read_json(path: str) -> Table:
    if not os.path.exists(path):
        raise DataError(f"input file not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        try:
            payload = json.load(handle)
        except json.JSONDecodeError as exc:
            raise DataError(f"invalid JSON in {path}: {exc}") from exc
    rows: Optional[List[dict]] = None
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        for key in ("data", "rows", "records", "observations"):
            if isinstance(payload.get(key), list):
                rows = payload[key]
                break
    if rows is None:
        raise DataError(
            "JSON must be a list of objects or an object with a 'data' array"
        )
    if not rows:
        raise DataError("JSON contains no records")
    if not all(isinstance(row, dict) for row in rows):
        raise DataError("every JSON record must be an object")
    header: List[str] = []
    for row in rows:
        for key in row:
            if key not in header:
                header.append(key)
    columns: Dict[str, List[object]] = {name: [] for name in header}
    for row in rows:
        for name in header:
            value = row.get(name)
            if value is None:
                columns[name].append(None)
            elif isinstance(value, bool):
                columns[name].append(1.0 if value else 0.0)
            elif isinstance(value, (int, float)):
                columns[name].append(float(value))
            else:
                columns[name].append(str(value))
    return Table(columns, len(rows))


def read_table(path: str, fmt: str = "auto") -> Table:
    if fmt == "auto":
        lower = path.lower()
        if lower.endswith(".json"):
            fmt = "json"
        elif lower.endswith(".csv") or lower.endswith(".tsv"):
            fmt = "csv"
        else:
            with open(path, "rb") as handle:
                head = handle.read(256).lstrip()
            fmt = "json" if head.startswith((b"[", b"{")) else "csv"
    if fmt == "json":
        return read_json(path)
    if fmt == "csv":
        return read_csv(path)
    raise DataError(f"unknown input format: {fmt!r}")


def require_balanced_panel(
    units: List[str], times: List[float]
) -> None:
    """Ensure each unit appears in every period exactly once."""
    by_unit: Dict[str, List[float]] = {}
    for unit, time in zip(units, times):
        by_unit.setdefault(unit, []).append(time)
    if not by_unit:
        raise DataError("panel is empty")
    reference = sorted(by_unit[next(iter(by_unit))])
    if len(reference) != len(set(reference)):
        raise DataError("duplicate (unit, time) observations detected")
    for unit, values in by_unit.items():
        if len(values) != len(reference):
            raise DataError(
                f"unbalanced panel: unit {unit!r} has {len(values)} rows, "
                f"expected {len(reference)}"
            )
        if sorted(values) != reference:
            raise DataError(
                f"unbalanced panel: unit {unit!r} does not cover the same periods"
            )
