"""Shared helpers for the analytical engines."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from .._data import DataError, Table


def ordered_index(
    table: Table, time_col: str, unique: bool = True
) -> Tuple[List[float], List[int]]:
    values = table.float_column(time_col)
    if len(values) < 3:
        raise DataError("at least three observations are required")
    order = sorted(range(len(values)), key=lambda i: values[i])
    times = [values[i] for i in order]
    if unique:
        for i in range(1, len(times)):
            if times[i] == times[i - 1]:
                raise DataError(f"duplicate time value {times[i]!r}; time must be unique")
    for t in times:
        if not math.isfinite(t):
            raise DataError("time values must be finite")
    return times, order


def take(values: Sequence[float], order: Sequence[int]) -> List[float]:
    return [values[i] for i in order]


def derive_post(
    table: Table,
    times: Sequence[float],
    order: Sequence[int],
    post_col: Optional[str],
    intervention_time: Optional[float],
) -> Tuple[List[int], float]:
    if post_col is not None:
        raw = table.binary_column(post_col)
        post = [raw[i] for i in order]
    else:
        if intervention_time is None:
            raise DataError("provide --post or --intervention-time")
        post = [1 if t >= intervention_time else 0 for t in times]
    if all(p == 0 for p in post):
        raise DataError("no post-intervention observations found")
    if all(p == 1 for p in post):
        raise DataError("no pre-intervention observations found")
    for i in range(1, len(post)):
        if post[i] < post[i - 1]:
            raise DataError("post indicator must be monotone (0 then 1)")
    t0 = times[post.index(1)]
    if intervention_time is not None and abs(t0 - intervention_time) > 1e-12:
        raise DataError(
            "post column is inconsistent with --intervention-time "
            f"(first post period is {t0!r})"
        )
    return post, t0


def season_design(
    times: Sequence[float], period: Optional[float], harmonics: int
) -> Tuple[List[List[float]], List[str]]:
    if period is None:
        return [], []
    if period <= 1.0:
        raise DataError("season period must be greater than 1")
    if harmonics < 1:
        raise DataError("season harmonics must be at least 1")
    columns: List[List[float]] = []
    names: List[str] = []
    for k in range(1, harmonics + 1):
        angle = [2.0 * math.pi * k * t / period for t in times]
        columns.append([math.sin(a) for a in angle])
        names.append(f"season_sin_{k}")
        columns.append([math.cos(a) for a in angle])
        names.append(f"season_cos_{k}")
    return columns, names


def covariate_columns(
    table: Table, names: Sequence[str], order: Sequence[int]
) -> Tuple[List[List[float]], List[str]]:
    columns: List[List[float]] = []
    for name in names:
        values = table.float_column(name)
        columns.append(take(values, order))
    return columns, list(names)


def r_squared(rss: float, y: Sequence[float]) -> float:
    mean = sum(y) / len(y)
    tss = sum((v - mean) ** 2 for v in y)
    return 1.0 - rss / tss if tss > 0 else float("nan")


def adjusted_r_squared(r2: float, n: int, k: int) -> float:
    if n - k <= 0:
        return float("nan")
    return 1.0 - (1.0 - r2) * (n - 1) / (n - k)


def horizon_list(value: str) -> List[int]:
    out: List[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            horizon = int(part)
        except ValueError:
            raise DataError(f"invalid horizon {part!r}") from None
        if horizon < 1:
            raise DataError("horizons must be positive integers")
        out.append(horizon)
    if not out:
        raise DataError("at least one horizon is required")
    return out
