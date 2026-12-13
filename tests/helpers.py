"""Deterministic synthetic fixtures shared by the test suite."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

from clinical_its_did_cli._data import Table


def make_table(columns: Dict[str, Sequence[object]]) -> Table:
    lengths = {len(list(values)) for values in columns.values()}
    if len(lengths) != 1:
        raise ValueError("columns must have equal length")
    n = lengths.pop()
    return Table({name: list(values) for name, values in columns.items()}, n)


def its_frame(
    n: int = 30,
    t0: int = 16,
    beta: Sequence[float] = (10.0, 0.5, 2.0, -0.1),
    wiggle: float = 0.0,
    season_period: float = 0.0,
    season_amplitude: float = 0.0,
) -> Table:
    b0, b1, b2, b3 = beta
    time: List[int] = []
    post: List[int] = []
    outcome: List[float] = []
    for t in range(1, n + 1):
        p = 1 if t >= t0 else 0
        after = (t - t0) if p else 0
        y = b0 + b1 * t + b2 * p + b3 * after
        if season_period:
            y += season_amplitude * math.sin(2.0 * math.pi * t / season_period)
        if wiggle:
            y += wiggle * math.sin(1.7 * t) + 0.3 * wiggle * math.cos(0.9 * t)
        time.append(t)
        post.append(p)
        outcome.append(round(y, 10))
    return make_table({"time": time, "post": post, "outcome": outcome})


def cits_frame(
    n: int = 24,
    t0: int = 13,
    beta: Sequence[float] = (10.0, 0.4, 1.0, 1.5, 0.1, 2.0, -0.05, -0.3),
    wiggle: float = 0.0,
) -> Table:
    b0, b1, b2, b3, b4, b5, b6, b7 = beta
    time: List[int] = []
    group: List[int] = []
    post: List[int] = []
    outcome: List[float] = []
    for g in (0, 1):
        for t in range(1, n + 1):
            p = 1 if t >= t0 else 0
            after = (t - t0) if p else 0
            y = (
                b0
                + b1 * t
                + b2 * g
                + b3 * p
                + b4 * t * g
                + b5 * p * g
                + b6 * after
                + b7 * after * g
            )
            if wiggle:
                y += wiggle * math.sin(1.3 * t + g * 0.7)
            time.append(t)
            group.append(g)
            post.append(p)
            outcome.append(round(y, 10))
    return make_table({"time": time, "group": group, "post": post, "outcome": outcome})


def did_frame(
    units: int = 8,
    periods: int = 8,
    t0: int = 5,
    att: float = -1.5,
    dynamic: float = 0.0,
    wiggle: float = 0.0,
    covariates: bool = False,
) -> Table:
    unit_col: List[str] = []
    time_col: List[int] = []
    treated_col: List[int] = []
    post_col: List[int] = []
    outcome: List[float] = []
    cov: List[float] = []
    for u in range(units):
        unit = f"SYN-U{u:02d}"
        is_treated = 1 if u < units // 2 else 0
        unit_fe = 3.0 * u
        for t in range(1, periods + 1):
            post = 1 if t >= t0 else 0
            tau = t - t0
            effect = 0.0
            if is_treated and post:
                effect = att + dynamic * tau
            y = 20.0 + unit_fe + 0.4 * t + effect
            if covariates:
                c = math.sin(0.9 * t + 1.7 * u)
                y += 0.25 * c
                cov.append(c)
            if wiggle:
                y += wiggle * (
                    math.sin(1.7 * t + 0.7 * u) + 0.5 * math.cos(0.31 * t * u)
                )
            unit_col.append(unit)
            time_col.append(t)
            treated_col.append(is_treated)
            post_col.append(post)
            outcome.append(round(y, 10))
    columns: Dict[str, List[object]] = {
        "unit": unit_col,
        "time": time_col,
        "treated": treated_col,
        "post": post_col,
        "outcome": outcome,
    }
    if covariates:
        columns["covariate"] = cov
    return make_table(columns)
