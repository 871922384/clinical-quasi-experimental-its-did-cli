"""Command-line interface for clinical-its-did."""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import List, Optional, Sequence

from . import __version__
from ._data import DataError, read_table
from ._linalg import LinearAlgebraError
from .engines import run_cits, run_did, run_its
from .engines._common import horizon_list
from .rcode import cits_r_code, did_r_code, its_r_code
from .report import format_cits, format_did, format_engines, format_its
from .svg import render_event_study_svg, render_its_svg

ENGINES = [
    {
        "name": "its",
        "description": "single-group interrupted time series (segmented regression)",
        "se_methods": ["ols", "newey-west", "ar1-gls"],
    },
    {
        "name": "cits",
        "description": "controlled ITS with two groups and differential changes",
        "se_methods": ["ols", "newey-west", "cluster"],
    },
    {
        "name": "did",
        "description": "two-way fixed effects DiD, CR1 clustered SEs, event study",
        "se_methods": ["cluster (CR1 by unit)"],
    },
    {
        "name": "plot-its",
        "description": "deterministic SVG plot of an ITS fit",
        "se_methods": ["ols", "newey-west", "ar1-gls"],
    },
    {
        "name": "plot-event-study",
        "description": "deterministic SVG event-study plot with pre-trend badge",
        "se_methods": ["cluster (CR1 by unit)"],
    },
]


def _add_input(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", "-i", required=True, help="CSV or JSON data file")
    parser.add_argument(
        "--format",
        choices=("auto", "csv", "json"),
        default="auto",
        help="input format (default: infer from extension/content)",
    )


def _add_its_options(parser: argparse.ArgumentParser, for_plot: bool = False) -> None:
    _add_input(parser)
    parser.add_argument("--time", default="time", help="time column (default: time)")
    parser.add_argument("--outcome", default="outcome", help="outcome column")
    parser.add_argument("--post", default=None, help="0/1 post-intervention column")
    parser.add_argument(
        "--intervention-time",
        type=float,
        default=None,
        help="first post-intervention period (used when --post is absent)",
    )
    parser.add_argument(
        "--covariate",
        action="append",
        default=[],
        help="additional numeric covariate column (repeatable)",
    )
    parser.add_argument("--season-period", type=float, default=None)
    parser.add_argument("--season-harmonics", type=int, default=1)
    parser.add_argument("--se", choices=("ols", "newey-west", "ar1-gls"), default="ols")
    parser.add_argument("--max-lag", type=int, default=None, help="Newey-West bandwidth")
    parser.add_argument("--gls-method", choices=("ml", "reml"), default="ml")
    parser.add_argument("--horizons", default="3,6,12", help="comma-separated horizons")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument(
        "--r-code", action="store_true", help="print a reproducible R script instead"
    )
    if for_plot:
        parser.add_argument("--output", "-o", required=True, help="SVG output path")
        parser.add_argument("--title", default="Interrupted time series")
        parser.add_argument("--width", type=int, default=960)
        parser.add_argument("--height", type=int, default=560)


def _add_cits_options(parser: argparse.ArgumentParser) -> None:
    _add_input(parser)
    parser.add_argument("--time", default="time")
    parser.add_argument("--outcome", default="outcome")
    parser.add_argument("--group", default="group", help="0/1 group column")
    parser.add_argument("--post", default=None)
    parser.add_argument("--intervention-time", type=float, default=None)
    parser.add_argument("--covariate", action="append", default=[])
    parser.add_argument("--se", choices=("ols", "newey-west", "cluster"), default="ols")
    parser.add_argument("--max-lag", type=int, default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--r-code", action="store_true")


def _add_did_options(parser: argparse.ArgumentParser, for_plot: bool = False) -> None:
    _add_input(parser)
    parser.add_argument("--unit", default="unit")
    parser.add_argument("--time", default="time")
    parser.add_argument("--outcome", default="outcome")
    parser.add_argument("--treated", default="treated")
    parser.add_argument("--post", default="post")
    parser.add_argument("--covariate", action="append", default=[])
    parser.add_argument("--event-study", action="store_true")
    parser.add_argument("--reference-period", type=int, default=-1)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--r-code", action="store_true")
    if for_plot:
        parser.add_argument("--output", "-o", required=True)
        parser.add_argument("--title", default="Event study")
        parser.add_argument("--width", type=int, default=960)
        parser.add_argument("--height", type=int, default=560)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinical-its-did",
        description=(
            "Clinical quasi-experimental evaluation: interrupted time series, "
            "controlled ITS, difference-in-differences and event studies."
        ),
    )
    parser.add_argument("--version", action="version", version=f"clinical-its-did {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_its = sub.add_parser("its", help="single-group interrupted time series")
    _add_its_options(p_its)

    p_cits = sub.add_parser("cits", help="controlled interrupted time series")
    _add_cits_options(p_cits)

    p_did = sub.add_parser("did", help="difference-in-differences / event study")
    _add_did_options(p_did)

    p_plot = sub.add_parser("plot-its", help="render an ITS SVG")
    _add_its_options(p_plot, for_plot=True)

    p_event = sub.add_parser("plot-event-study", help="render an event-study SVG")
    _add_did_options(p_event, for_plot=True)

    p_eng = sub.add_parser("engines", help="list analytical engines")
    p_eng.add_argument("--json", action="store_true")

    return parser


def _json_safe(value):
    """Replace non-finite floats with null so the output is valid JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _emit(payload: dict, as_json: bool, human: str) -> None:
    if as_json:
        print(json.dumps(_json_safe(payload), indent=2, allow_nan=False))
    else:
        print(human)


def _write_svg(path: str, content: str, payload: dict, as_json: bool) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"wrote {path} ({len(content.encode('utf-8'))} bytes)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "engines":
            if args.json:
                print(json.dumps({"version": __version__, "engines": ENGINES}, indent=2))
            else:
                print(format_engines(ENGINES))
            return 0

        if args.command in ("its", "plot-its"):
            table = read_table(args.input, args.format)
            horizons = horizon_list(args.horizons)
            if args.r_code:
                print(
                    its_r_code(
                        args.input,
                        args.time,
                        args.outcome,
                        args.post,
                        args.intervention_time,
                        args.covariate,
                        args.season_period,
                        args.season_harmonics,
                        args.se,
                        args.max_lag,
                        args.gls_method,
                        horizons,
                    )
                )
                return 0
            result = run_its(
                table,
                time_col=args.time,
                outcome_col=args.outcome,
                post_col=args.post,
                intervention_time=args.intervention_time,
                covariates=args.covariate,
                season_period=args.season_period,
                season_harmonics=args.season_harmonics,
                se=args.se,
                max_lag=args.max_lag,
                gls_method=args.gls_method,
                horizons=horizons,
            )
            if args.command == "plot-its":
                svg = render_its_svg(result, args.title, args.width, args.height)
                _write_svg(
                    args.output,
                    svg,
                    {"output": args.output, "engine": "plot-its", "bytes": len(svg)},
                    args.json,
                )
            else:
                _emit(result, args.json, format_its(result))
            return 0

        if args.command == "cits":
            table = read_table(args.input, args.format)
            if args.r_code:
                print(
                    cits_r_code(
                        args.input,
                        args.time,
                        args.outcome,
                        args.group,
                        args.post,
                        args.intervention_time,
                        args.covariate,
                        args.se,
                        args.max_lag,
                    )
                )
                return 0
            result = run_cits(
                table,
                time_col=args.time,
                outcome_col=args.outcome,
                group_col=args.group,
                post_col=args.post,
                intervention_time=args.intervention_time,
                covariates=args.covariate,
                se=args.se,
                max_lag=args.max_lag,
            )
            _emit(result, args.json, format_cits(result))
            return 0

        if args.command in ("did", "plot-event-study"):
            table = read_table(args.input, args.format)
            if args.r_code and args.command == "did":
                print(
                    did_r_code(
                        args.input,
                        args.unit,
                        args.time,
                        args.outcome,
                        args.treated,
                        args.post,
                        args.covariate,
                        args.event_study,
                        args.reference_period,
                    )
                )
                return 0
            result = run_did(
                table,
                unit_col=args.unit,
                time_col=args.time,
                outcome_col=args.outcome,
                treated_col=args.treated,
                post_col=args.post,
                covariates=args.covariate,
                event_study=args.event_study or args.command == "plot-event-study",
                reference_period=args.reference_period,
            )
            if args.command == "plot-event-study":
                if result.get("event_study") is None:
                    raise DataError("plot-event-study requires an event-study model")
                svg = render_event_study_svg(result, args.title, args.width, args.height)
                _write_svg(
                    args.output,
                    svg,
                    {"output": args.output, "engine": "plot-event-study", "bytes": len(svg)},
                    args.json,
                )
            else:
                _emit(result, args.json, format_did(result))
            return 0

        parser.error("unknown command")
        return 2
    except (DataError, LinearAlgebraError, ValueError, OSError) as exc:
        print(f"clinical-its-did: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
