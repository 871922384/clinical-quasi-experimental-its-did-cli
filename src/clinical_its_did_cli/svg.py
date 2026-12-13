"""Deterministic, dependency-free SVG renderers for ITS and event-study plots."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple
from xml.sax.saxutils import escape

WIDTH = 960
HEIGHT = 560
FONT = "Helvetica, Arial, sans-serif"


def _snap(value: float) -> str:
    """Round to six decimals before formatting to two.

    Snapping first removes last-bit differences between platforms so the
    rendered SVG is byte-identical on macOS ARM64 and Linux x86_64.
    """
    rounded = round(value + 0.0, 6)
    if abs(rounded) < 5e-7:
        rounded = 0.0
    return f"{rounded:.2f}"


def _nice_step(span: float, target: int = 6) -> float:
    if span <= 0 or not math.isfinite(span):
        return 1.0
    raw = span / max(target, 1)
    power = 10.0 ** math.floor(math.log10(raw))
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        if raw <= mult * power:
            return mult * power
    return 10.0 * power


def _ticks(lo: float, hi: float, target: int = 6) -> List[float]:
    step = _nice_step(hi - lo, target)
    start = math.floor(lo / step) * step
    ticks: List[float] = []
    value = start
    while value <= hi + step * 0.5:
        if value >= lo - step * 0.5:
            ticks.append(value)
        value += step
    return ticks


def _fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def _fmt_p(p: float) -> str:
    if not math.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


class _Canvas:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.parts: List[str] = []

    def add(self, text: str) -> None:
        self.parts.append(text)

    def rect(self, x, y, w, h, fill="none", stroke="none", extra="") -> None:
        self.add(
            f'<rect x="{_snap(x)}" y="{_snap(y)}" width="{_snap(w)}" '
            f'height="{_snap(h)}" fill="{fill}" stroke="{stroke}" {extra}/>'
        )

    def line(self, x1, y1, x2, y2, stroke="#333", width=1.0, dash=None) -> None:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<line x1="{_snap(x1)}" y1="{_snap(y1)}" x2="{_snap(x2)}" '
            f'y2="{_snap(y2)}" stroke="{stroke}" stroke-width="{width}"{dash_attr}/>'
        )

    def circle(self, cx, cy, r, fill, stroke="none") -> None:
        self.add(
            f'<circle cx="{_snap(cx)}" cy="{_snap(cy)}" r="{_snap(r)}" '
            f'fill="{fill}" stroke="{stroke}"/>'
        )

    def text(self, x, y, value, size=13, anchor="start", fill="#111", weight="normal") -> None:
        self.add(
            f'<text x="{_snap(x)}" y="{_snap(y)}" font-family="{FONT}" '
            f'font-size="{size}" text-anchor="{anchor}" fill="{fill}" '
            f'font-weight="{weight}">{escape(value)}</text>'
        )

    def polyline(self, points, stroke, width=2.0, dash=None, fill="none") -> None:
        if len(points) < 2:
            return
        path = " ".join(f"{_snap(x)},{_snap(y)}" for x, y in points)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<polyline points="{path}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{width}"{dash_attr}/>'
        )

    def polygon(self, points, fill, opacity="0.18") -> None:
        if len(points) < 3:
            return
        path = " ".join(f"{_snap(x)},{_snap(y)}" for x, y in points)
        self.add(f'<polygon points="{path}" fill="{fill}" fill-opacity="{opacity}"/>')

    def render(self) -> str:
        header = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
            f'height="{self.height}" viewBox="0 0 {self.width} {self.height}">'
        )
        return "\n".join([header] + self.parts + ["</svg>"]) + "\n"


def _axes(
    canvas: _Canvas,
    left: float,
    top: float,
    right: float,
    bottom: float,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    x_label: str,
    y_label: str,
    x_ticks: Sequence[float] | None = None,
    x_digits: int = 1,
) -> Tuple[float, float]:
    canvas.rect(left, top, right - left, bottom - top, fill="#ffffff", stroke="#333333")
    for tick in _ticks(y_lo, y_hi):
        y = bottom - (tick - y_lo) / (y_hi - y_lo) * (bottom - top)
        if top - 1 <= y <= bottom + 1:
            canvas.line(left, y, right, y, stroke="#e5e7eb", width=1.0)
            canvas.text(left - 8, y + 4, _fmt(tick, 1), size=11, anchor="end", fill="#444")
    x_values = list(x_ticks) if x_ticks is not None else _ticks(x_lo, x_hi)
    for tick in x_values:
        x = left + (tick - x_lo) / (x_hi - x_lo) * (right - left)
        if left - 1 <= x <= right + 1:
            canvas.line(x, top, x, bottom, stroke="#f0f0f0", width=1.0)
            canvas.text(x, bottom + 18, _fmt(tick, x_digits), size=11, anchor="middle", fill="#444")
    canvas.text((left + right) / 2.0, bottom + 42, x_label, size=13, anchor="middle")
    canvas.add(
        f'<text x="{_snap(left - 56)}" y="{_snap((top + bottom) / 2.0)}" '
        f'font-family="{FONT}" font-size="13" text-anchor="middle" fill="#111" '
        f'transform="rotate(-90 {_snap(left - 56)} {_snap((top + bottom) / 2.0)})">'
        f"{escape(y_label)}</text>"
    )
    return left, top


def render_its_svg(result: dict, title: str = "Interrupted time series", width: int = WIDTH, height: int = HEIGHT) -> str:
    canvas = _Canvas(width, height)
    left, top, right, bottom = 90.0, 88.0, width - 48.0, height - 96.0
    series = result["series"]
    times = series["time"]
    observed = series["observed"]
    fitted = series["fitted"]
    counterfactual = series["counterfactual"]
    ci_low = series["ci_low"]
    ci_high = series["ci_high"]
    post = series["post"]
    t0 = result["intervention_time"]

    xs = list(times)
    ys = list(observed) + list(ci_low) + list(ci_high)
    x_lo, x_hi = min(xs), max(xs)
    if x_hi == x_lo:
        x_hi = x_lo + 1.0
    y_lo, y_hi = min(ys), max(ys)
    pad = (y_hi - y_lo) * 0.08 if y_hi > y_lo else 1.0
    y_lo -= pad
    y_hi += pad

    def sx(t: float) -> float:
        return left + (t - x_lo) / (x_hi - x_lo) * (right - left)

    def sy(v: float) -> float:
        return bottom - (v - y_lo) / (y_hi - y_lo) * (bottom - top)

    canvas.rect(0, 0, width, height, fill="#ffffff")
    canvas.text(width / 2.0, 36, title, size=20, anchor="middle", weight="bold")
    _axes(canvas, left, top, right, bottom, x_lo, x_hi, y_lo, y_hi, "Period", "Outcome")

    first_post = post.index(1)
    shade_x = (sx(times[first_post]) + sx(times[first_post - 1])) / 2.0 if first_post > 0 else sx(times[0])
    canvas.rect(shade_x, top, right - shade_x, bottom - top, fill="#fde68a", extra='fill-opacity="0.22"')
    canvas.line(shade_x, top, shade_x, bottom, stroke="#b45309", width=1.5, dash="6 4")
    canvas.text(shade_x + 6, top + 16, "intervention", size=11, fill="#92400e")

    band = [(sx(times[i]), sy(ci_high[i])) for i in range(len(times)) if post[i] == 1]
    band += [(sx(times[i]), sy(ci_low[i])) for i in range(len(times) - 1, -1, -1) if post[i] == 1]
    canvas.polygon(band, fill="#2563eb", opacity="0.16")

    pre_points = [(sx(times[i]), sy(fitted[i])) for i in range(len(times)) if post[i] == 0]
    post_points = [(sx(times[i]), sy(fitted[i])) for i in range(len(times)) if post[i] == 1]
    canvas.polyline(pre_points, stroke="#1d4ed8", width=2.4)
    canvas.polyline(post_points, stroke="#b91c1c", width=2.4)
    cf_points = [(sx(times[i]), sy(counterfactual[i])) for i in range(len(times))]
    canvas.polyline(cf_points, stroke="#6b7280", width=2.0, dash="8 5")
    for i, t in enumerate(times):
        canvas.circle(sx(t), sy(observed[i]), 3.2, "#111827")
    canvas.circle(sx(times[0]), sy(observed[0]), 4.4, "#111827")

    legend_y = top - 14
    items = [
        ("#111827", "observed"),
        ("#1d4ed8", "pre fit"),
        ("#b91c1c", "post fit"),
        ("#6b7280", "counterfactual"),
    ]
    spacing = 132
    lx = left + 4
    for color, label in items:
        canvas.line(lx, legend_y, lx + 22, legend_y, stroke=color, width=3.0)
        canvas.text(lx + 28, legend_y + 4, label, size=11, fill="#333")
        lx += spacing

    level = result["effects"]["immediate_level_change"]
    slope = result["effects"]["slope_change"]
    horizons = result["effects"]["horizons"]
    horizon = horizons[0] if horizons else None
    dw = result["autocorrelation"]["durbin_watson"]
    if result.get("ar1"):
        extra = f"rho = {_fmt(result['ar1']['rho'], 3)}"
    else:
        extra = f"DW = {_fmt(dw, 3)}"
    lines = [
        ("Level change", f"{_fmt(level['estimate'], 3)} ({_fmt(level['ci_low'], 2)}, {_fmt(level['ci_high'], 2)})"),
        ("Slope change", f"{_fmt(slope['estimate'], 3)} ({_fmt(slope['ci_low'], 2)}, {_fmt(slope['ci_high'], 2)})"),
        (
            f"Effect at h={horizon['horizon']}" if horizon else "Effect",
            f"{_fmt(horizon['absolute_effect']['estimate'], 3)} ({_fmt(horizon['relative_percent']['estimate'], 2)}%)"
            if horizon else "NA",
        ),
        ("Autocorrelation", extra),
    ]
    box_w, box_h = 300.0, 104.0
    bx, by = right - box_w - 6, bottom - box_h - 8
    canvas.rect(bx, by, box_w, box_h, fill="#ffffff", stroke="#9ca3af", extra='fill-opacity="0.94"')
    canvas.text(bx + 10, by + 18, "Model summary", size=12, weight="bold", fill="#111")
    for i, (k, v) in enumerate(lines):
        canvas.text(bx + 10, by + 38 + i * 18, k, size=11, fill="#444")
        canvas.text(bx + box_w - 10, by + 38 + i * 18, v, size=11, anchor="end", fill="#111")
    return canvas.render()


def render_event_study_svg(result: dict, title: str = "Event study", width: int = WIDTH, height: int = HEIGHT) -> str:
    canvas = _Canvas(width, height)
    left, top, right, bottom = 90.0, 88.0, width - 48.0, height - 96.0
    event = result["event_study"]
    rows = sorted(event["coefficients"], key=lambda r: r["tau"])
    taus = [r["tau"] for r in rows]
    est = [r["estimate"] for r in rows]
    lo = [r["ci_low"] for r in rows]
    hi = [r["ci_high"] for r in rows]
    ref = event["reference_period"]

    x_lo = min(taus + [ref]) - 0.5
    x_hi = max(taus + [ref]) + 0.5
    y_lo = min(lo + [0.0])
    y_hi = max(hi + [0.0])
    pad = (y_hi - y_lo) * 0.12 if y_hi > y_lo else 1.0
    y_lo -= pad
    y_hi += pad

    def sx(tau: float) -> float:
        return left + (tau - x_lo) / (x_hi - x_lo) * (right - left)

    def sy(v: float) -> float:
        return bottom - (v - y_lo) / (y_hi - y_lo) * (bottom - top)

    canvas.rect(0, 0, width, height, fill="#ffffff")
    canvas.text(width / 2.0, 36, title, size=20, anchor="middle", weight="bold")
    _axes(
        canvas, left, top, right, bottom, x_lo, x_hi, y_lo, y_hi,
        "Relative period (tau)", "Coefficient",
        x_ticks=sorted(set(taus + [ref])), x_digits=0,
    )

    canvas.line(left, sy(0.0), right, sy(0.0), stroke="#374151", width=1.4)
    canvas.line(sx(ref), top, sx(ref), bottom, stroke="#b45309", width=1.5, dash="6 4")
    canvas.text(sx(ref) + 6, top + 16, "reference tau = -1", size=11, fill="#92400e")

    for tau, e, l, h in zip(taus, est, lo, hi):
        x = sx(tau)
        canvas.line(x, sy(l), x, sy(h), stroke="#1d4ed8", width=1.8)
        canvas.line(x - 4, sy(l), x + 4, sy(l), stroke="#1d4ed8", width=1.8)
        canvas.line(x - 4, sy(h), x + 4, sy(h), stroke="#1d4ed8", width=1.8)
        canvas.circle(x, sy(e), 4.0, "#1d4ed8" if tau < 0 else "#b91c1c")

    pretrend = event["pre_trend_test"]
    badge = (
        f"Pre-trend F({pretrend['df_num']}, {pretrend['df_den']}) = "
        f"{_fmt(pretrend['statistic'], 3)}, p = {_fmt_p(pretrend['p_value'])}"
    )
    bw = 330.0
    canvas.rect(left + 8, top + 8, bw, 30, fill="#eef2ff", stroke="#6366f1", extra='fill-opacity="0.9"')
    canvas.text(left + 20, top + 28, badge, size=12, fill="#312e81")
    return canvas.render()
