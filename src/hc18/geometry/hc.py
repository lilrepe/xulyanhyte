"""Head circumference from ellipse axes, and gestational age / trimester helpers."""

from __future__ import annotations

import math


def ramanujan_perimeter(a: float, b: float) -> float:
    """Ramanujan's approximation of an ellipse perimeter from its semi-axes a, b.

    pi * [3(a+b) - sqrt((3a+b)(a+3b))]; exact for circles, error < 1e-4 relative for
    the eccentricities seen in fetal heads.
    """
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def hadlock_ga_weeks(hc_mm: float) -> float:
    """Gestational age (weeks) from HC with Hadlock et al. (1982).

    GA = 8.96 + 0.540*HC + 0.0003*HC^3, with HC in centimetres. Used only to stratify
    folds and to report errors per trimester, never as a model input.
    """
    hc_cm = hc_mm / 10.0
    return 8.96 + 0.540 * hc_cm + 0.0003 * hc_cm**3


def trimester_from_ga(ga_weeks: float) -> int:
    """1: < 14 weeks, 2: 14 to < 28 weeks, 3: >= 28 weeks."""
    if ga_weeks < 14:
        return 1
    if ga_weeks < 28:
        return 2
    return 3
