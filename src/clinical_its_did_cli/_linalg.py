"""Small, dependency-free dense linear algebra used by the estimators.

Everything here works on plain Python lists of floats.  Design matrices in
clinical quasi-experimental work are small (tens to a few thousand rows) so a
straightforward Householder QR is both fast enough and numerically stable.

The least-squares solver mirrors the QR path used by R's ``lm()``: the
coefficient vector is obtained from ``R b = Q' y`` and the unscaled covariance
``(X'X)^-1`` from ``R^-1 R^-T``.  That keeps agreement with R in the
1e-12 range for well-conditioned designs instead of the 1e-8 losses that
normal equations introduce.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple


class LinearAlgebraError(ValueError):
    """Raised when a design matrix is rank deficient or malformed."""


Matrix = List[List[float]]
Vector = List[float]


def mat_transpose(a: Sequence[Sequence[float]]) -> Matrix:
    if not a:
        return []
    return [list(col) for col in zip(*a)]


def mat_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    if not a or not b:
        return []
    bt = mat_transpose(b)
    return [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]


def mat_vec(a: Sequence[Sequence[float]], v: Sequence[float]) -> Vector:
    return [sum(x * y for x, y in zip(row, v)) for row in a]


def quadratic_form(a: Sequence[Sequence[float]], v: Sequence[float]) -> float:
    """Return v' A v for a symmetric matrix A."""
    av = mat_vec(a, v)
    return sum(x * y for x, y in zip(v, av))


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def qr_householder(x: Sequence[Sequence[float]]) -> Tuple[Matrix, Matrix, List[float]]:
    """Return ``(R, reflectors, diag)`` for the QR factorisation of *x*.

    ``reflectors`` is a list of Householder vectors (unit norm) length
    min(n, p); applying them in order to a vector reproduces Q' v.
    """
    n = len(x)
    p = len(x[0]) if n else 0
    work = [list(row) for row in x]
    reflectors: List[Vector] = []
    for k in range(min(n, p)):
        tail = [work[i][k] for i in range(k, n)]
        norm = _norm(tail)
        if norm == 0.0:
            reflectors.append([])
            continue
        alpha = -norm if tail[0] >= 0 else norm
        v = list(tail)
        v[0] -= alpha
        vnorm = _norm(v)
        if vnorm == 0.0:
            reflectors.append([])
            continue
        v = [c / vnorm for c in v]
        for j in range(k, p):
            dot = sum(v[i] * work[k + i][j] for i in range(len(v)))
            if dot:
                for i in range(len(v)):
                    work[k + i][j] -= 2.0 * v[i] * dot
        reflectors.append(v)
    r = [[work[i][j] for j in range(p)] for i in range(min(n, p))]
    diag = [r[i][i] if i < len(r) else 0.0 for i in range(p)]
    return r, reflectors, diag


def _apply_qt(reflectors: Sequence[Vector], y: Sequence[float], p: int) -> Vector:
    out = list(y)
    for k, v in enumerate(reflectors):
        if not v:
            continue
        dot = sum(v[i] * out[k + i] for i in range(len(v)))
        if dot:
            for i in range(len(v)):
                out[k + i] -= 2.0 * v[i] * dot
    return out[:p]


def _upper_inverse(r: Sequence[Sequence[float]]) -> Matrix:
    p = len(r)
    inv = [[0.0] * p for _ in range(p)]
    for i in range(p - 1, -1, -1):
        if r[i][i] == 0.0:
            raise LinearAlgebraError("singular matrix")
        inv[i][i] = 1.0 / r[i][i]
        for j in range(i + 1, p):
            s = 0.0
            for k in range(i + 1, j + 1):
                s += r[i][k] * inv[k][j]
            inv[i][j] = -s / r[i][i]
    return inv


def lstsq(x: Sequence[Sequence[float]], y: Sequence[float]) -> Tuple[Vector, Matrix, float]:
    """Least squares fit.

    Returns ``(beta, xtx_inverse, rss)`` where ``rss`` is the residual sum of
    squares.  Raises :class:`LinearAlgebraError` for rank-deficient input.
    """
    n = len(x)
    if n == 0:
        raise LinearAlgebraError("empty design matrix")
    p = len(x[0])
    if any(len(row) != p for row in x):
        raise LinearAlgebraError("ragged design matrix")
    if len(y) != n:
        raise LinearAlgebraError("response length does not match design matrix")
    r, reflectors, diag = qr_householder(x)
    scale = max((abs(v) for v in diag), default=0.0)
    if scale == 0.0:
        raise LinearAlgebraError("design matrix has no variation")
    for d in diag:
        if abs(d) <= 1e-12 * scale:
            raise LinearAlgebraError(
                "design matrix is rank deficient (collinear predictors); "
                "remove redundant columns or choose a reference category"
            )
    qty = _apply_qt(reflectors, y, p)
    beta = [0.0] * p
    for i in range(p - 1, -1, -1):
        s = qty[i]
        for j in range(i + 1, p):
            s -= r[i][j] * beta[j]
        beta[i] = s / r[i][i]
    fitted = [sum(a * b for a, b in zip(row, beta)) for row in x]
    resid = [yy - ff for yy, ff in zip(y, fitted)]
    rss = sum(e * e for e in resid)
    rinv = _upper_inverse(r)
    xtx_inv = mat_mul(rinv, mat_transpose(rinv))
    return beta, xtx_inv, rss


def chol_factor(a: Sequence[Sequence[float]]) -> Matrix:
    """Lower Cholesky factor L with a = L L'."""
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j]
            for k in range(j):
                s -= low[i][k] * low[j][k]
            if i == j:
                if s <= 0.0:
                    raise LinearAlgebraError("matrix is not positive definite")
                low[i][i] = math.sqrt(s)
            else:
                low[i][j] = s / low[j][j]
    return low


def chol_solve_factor(low: Sequence[Sequence[float]], b: Sequence[float]) -> Vector:
    n = len(low)
    z = [0.0] * n
    for i in range(n):
        s = b[i]
        for k in range(i):
            s -= low[i][k] * z[k]
        z[i] = s / low[i][i]
    out = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = z[i]
        for k in range(i + 1, n):
            s -= low[k][i] * out[k]
        out[i] = s / low[i][i]
    return out


def chol_logdet_factor(low: Sequence[Sequence[float]]) -> float:
    return 2.0 * sum(math.log(low[i][i]) for i in range(len(low)))


def chol_solve(a: Sequence[Sequence[float]], b: Sequence[float]) -> Vector:
    """Solve a symmetric positive-definite system via Cholesky."""
    return chol_solve_factor(chol_factor(a), b)


def chol_logdet(a: Sequence[Sequence[float]]) -> float:
    return chol_logdet_factor(chol_factor(a))
