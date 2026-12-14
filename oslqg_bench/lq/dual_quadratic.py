"""Global binary pricing test on a piecewise biquadratic lower envelope.

Input H(v,m) has already eliminated the current P1 response. Each cell
stores coefficients [i,j] of v**i * m**j on a rectangular grid.
Only return a column if the supporting line matches a global upper bound.
"""

import numpy as np
from numpy.polynomial.polynomial import polyval

from .dual_exchange import Column


def _candidates(f, g, left, right):
    """Maximize the lower of two quadratics on one closed interval."""
    points = [x for x in (left, right) if np.isfinite(x)]
    if left <= 0 <= right:
        points.append(0.0)
    for p in (f, g):
        if p[2]:
            points.append(-p[1] / (2 * p[2]))
    for x in np.roots((f - g)[::-1]):
        if x.imag == 0:
            points.append(x.real)
    for direction, end in ((-1, left), (1, right)):
        if np.isfinite(end):
            continue
        a, b, _c = min((p[2], direction * p[1], p[0]) for p in (f, g))
        if a > 0 or (a == 0 and b > 0):
            raise ArithmeticError("Unbounded pricing relaxation")
    for x in points:
        if left <= x <= right:
            yield float(min(polyval(x, f), polyval(x, g))), float(x)


def _min(p, l, r):
    xs = [l, r]
    if p[2] > 0:
        xs.append(np.clip(-p[1] / (2 * p[2]), l, r))
    return min(polyval(x, p) for x in xs)


class BinaryPricing:
    def __init__(self, coeff, *, actions=(), means=()):
        self.v = np.r_[-np.inf, actions, np.inf]
        self.m = np.r_[-1.0, means, 1.0]
        self.C = np.asarray(coeff, float)
        if (
            self.C.shape != (len(self.v) - 1, len(self.m) - 1, 3, 3)
            or not np.isfinite(self.C).all()
            or not (np.diff(self.v) > 0).all()
            or not (np.diff(self.m) > 0).all()
        ):
            raise ValueError("Invalid piecewise quadratic grid")
        for i, x in enumerate(self.v[1:-1]):
            if (
                np.max(abs(np.array([1, x, x * x]) @ (self.C[i] - self.C[i + 1])))
                > 1.0e-11
            ):
                raise ValueError("Action pieces disagree")
        for i, x in enumerate(self.m[1:-1]):
            if (
                np.max(abs((self.C[:, i] - self.C[:, i + 1]) @ np.array([1, x, x * x])))
                > 1.0e-11
            ):
                raise ValueError("Mean pieces disagree")

    def __call__(self, p):
        if p.shape != (2,) or min(p) < 0 or abs(p.sum() - 1) > 1e-12:
            raise ValueError("Expected binary prior")
        m = p[1] - p[0]
        j = min(len(self.m) - 2, np.searchsorted(self.m, m, side="right") - 1)
        proposals = []
        for i, blocks in enumerate(self.C):
            f = blocks[j] @ np.array([1.0, m, m * m])
            # The chord on the cell containing m also bounds every
            # feasible line. This handles a kink at an interior knot.
            l, r = self.m[j : j + 2]
            g = blocks[j] @ np.array([1.0, m, m * (l + r) - l * r])
            for h, v in _candidates(f, g, self.v[i], self.v[i + 1]):
                proposals.append((h, v, i))
        upper = max(h for h, v, i in proposals)
        if not np.isfinite(upper):
            raise ArithmeticError("Nonfinite bound")
        for h, v, i in sorted(proposals, reverse=True):
            if h < upper - 1e-10:
                break
            parts = np.array([1.0, v, v * v]) @ self.C[i]
            slopes = [(polyval(1.0, parts[-1]) - polyval(-1.0, parts[0])) / 2]
            slopes.extend(
                a[1] + (l + r) * a[2]
                for a, l, r in zip(parts, self.m[:-1], self.m[1:], strict=True)
                if l <= m <= r
            )
            slopes.extend(
                a[1] + 2 * m * a[2]
                for a, l, r in zip(parts, self.m[:-1], self.m[1:], strict=True)
                if l <= m <= r
            )
            for slope in slopes:
                line = np.array([h - slope * m, slope, 0.0])
                slack = min(
                    _min(a - line, l, r)
                    for a, l, r in zip(parts, self.m[:-1], self.m[1:], strict=True)
                )
                if slack >= -1e-10:
                    b = line[0] + min(slack, 0.0) + slope * np.array([-1.0, 1.0])
                    return Column(np.array([v]), b, upper)
        raise ArithmeticError("No supporting line attains the pricing bound")
