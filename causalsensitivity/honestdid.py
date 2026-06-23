"""HonestDiD: sensitivity to parallel-trends violations (Rambachan & Roth 2023).

Reference
---------
Rambachan, A. and Roth, J. (2023). "A More Credible Approach to Parallel Trends."
Review of Economic Studies, 90(5), 2555-2591.

The idea: instead of assuming parallel trends holds exactly, allow the
counterfactual difference in trends to deviate, but bound how large that
deviation can be using the observed pre-trends. Two restriction families:

* Relative magnitudes ``Delta^{RM}(Mbar)``: post-treatment trend violations are
  at most ``Mbar`` times the largest pre-treatment violation. ``Mbar = 0``
  recovers exact parallel trends; ``Mbar = 1`` allows a violation as big as the
  worst pre-period one.
* Smoothness ``Delta^{SD}(M)``: bounds the change in slope (second differences)
  of the trend by ``M`` per period. ``M = 0`` forces a linear counterfactual.

This module computes the *partial-identification / breakdown* sensitivity sweep:
for each value of the sensitivity parameter it returns the robust interval for
the chosen post-treatment effect and reports the breakdown value at which that
interval first includes zero.

Scope note
----------
This implements the identified-set bounds and a normal fixed-length-style
robust confidence interval that inflates those bounds by sampling uncertainty.
The exact conditional / hybridized FLCI procedures of Rambachan & Roth involve
moment-inequality optimization; for those, defer to the reference ``HonestDiD``
R/Stata packages. The breakdown logic and the M=0 / Mbar sweep here match the
standard reported output and are suitable for routine robustness reporting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence
import math

from ._utils import Result, _fmt, t_critical


def _z(alpha: float) -> float:
    from statistics import NormalDist
    return NormalDist().inv_cdf(1.0 - alpha / 2.0)


def _rm_identified_set(beta_post: float, max_pre_violation: float, mbar: float):
    """Identified-set half-width for the relative-magnitudes restriction.

    Under Delta^{RM}(Mbar) the post-period trend deviation can be as large as
    ``Mbar * max_pre_violation`` in absolute value, so the identified set for the
    target effect is ``beta_post +/- Mbar * max_pre_violation``.
    """
    half = mbar * abs(max_pre_violation)
    return beta_post - half, beta_post + half


def _sd_identified_set(beta_post: float, m: float, n_post: int, period: int):
    """Identified-set half-width for the smoothness restriction Delta^{SD}(M).

    The second-difference bound M accumulates over the horizon: a deviation that
    bends by at most M per period reaches at most ``M * period^2`` style growth.
    We use the standard quadratic accumulation ``M * (period)*(period+1)/2``
    as the worst-case linear-extrapolation departure.
    """
    horizon = max(period, 1)
    half = m * horizon * (horizon + 1) / 2.0
    return beta_post - half, beta_post + half


@dataclass(repr=False)
class HonestDiDResult(Result):
    _title: str = "HonestDiD sensitivity (Rambachan & Roth 2023)"
    restriction: str = "relative_magnitude"
    beta_post: float = 0.0
    se_post: float = 0.0
    max_pre_violation: float = 0.0
    alpha: float = 0.05
    rows: list = field(default_factory=list)  # (param, lo, hi, includes_zero)
    breakdown: Optional[float] = None

    def _lines(self):
        param_name = "Mbar" if self.restriction == "relative_magnitude" else "M"
        out = [
            f"Restriction: {self.restriction}",
            f"Post-period effect: {_fmt(self.beta_post)}  (SE {_fmt(self.se_post)})",
            f"Max pre-period violation: {_fmt(self.max_pre_violation)}",
            "",
            f"  {param_name:>7}{'robust lo':>12}{'robust hi':>12}{'incl. 0':>9}",
        ]
        for p, lo, hi, z0 in self.rows:
            out.append(f"  {p:>7.2f}{lo:>12.4f}{hi:>12.4f}{('yes' if z0 else 'no'):>9}")
        out.append("")
        if self.breakdown is None:
            out.append(f"Breakdown {param_name}: none in range (robust throughout).")
        else:
            out.append(f"Breakdown {param_name}: {_fmt(self.breakdown, 2)} "
                       f"(robust CI first includes 0).")
        return out

    def interpret(self) -> str:
        param_name = "Mbar" if self.restriction == "relative_magnitude" else "M"
        if self.breakdown is None:
            return ("The effect stays significant across all sensitivity values "
                    "examined -- robust to the parallel-trends violations considered.")
        if self.breakdown == 0.0:
            return ("Even under exact parallel trends the robust interval includes "
                    "zero: the result does not survive honest inference.")
        return (
            f"The conclusion breaks down at {param_name} = {self.breakdown:.2f}: a "
            f"post-treatment parallel-trends violation "
            f"{('up to ' + format(self.breakdown, '.2f') + 'x the worst pre-trend') if param_name=='Mbar' else ('with second-difference bound ' + format(self.breakdown, '.2f'))} "
            f"is enough to render the effect inconclusive. Higher breakdown => more robust."
        )


def honestdid(beta_post: float, se_post: float, *,
              pre_period_coefs: Optional[Sequence[float]] = None,
              max_pre_violation: Optional[float] = None,
              restriction: str = "relative_magnitude",
              grid: Optional[Sequence[float]] = None,
              grid_max: float = 2.0, grid_step: float = 0.5,
              alpha: float = 0.05, period: int = 1) -> HonestDiDResult:
    """HonestDiD sensitivity sweep for an event-study / DiD estimate.

    Parameters
    ----------
    beta_post, se_post
        The post-treatment effect estimate of interest and its standard error.
    pre_period_coefs
        The estimated pre-treatment event-study coefficients (deviations from
        parallel trends). The largest absolute value sets the scale for the
        relative-magnitudes restriction. Either this or ``max_pre_violation``
        must be given for the relative-magnitudes restriction.
    max_pre_violation
        Directly supply the largest pre-period violation instead of the coefs.
    restriction
        ``"relative_magnitude"`` (Mbar sweep) or ``"smoothness"`` (M sweep).
    grid
        Explicit sequence of sensitivity values; else built from
        ``grid_max``/``grid_step`` starting at 0.
    alpha
        Confidence level for the robust interval (default 0.05 -> 95%).
    period
        Horizon (number of periods after treatment) for the smoothness
        accumulation; ignored for relative magnitudes.
    """
    if restriction == "relative_magnitude":
        if max_pre_violation is None:
            if not pre_period_coefs:
                raise ValueError(
                    "Provide pre_period_coefs or max_pre_violation for the "
                    "relative-magnitudes restriction.")
            max_pre_violation = max(abs(c) for c in pre_period_coefs)
    else:
        max_pre_violation = max_pre_violation or (
            max(abs(c) for c in pre_period_coefs) if pre_period_coefs else 0.0)

    if grid is None:
        n = int(round(grid_max / grid_step)) + 1
        grid_vals = [round(i * grid_step, 6) for i in range(n)]
    else:
        grid_vals = list(grid)

    z = _z(alpha)
    rows = []
    breakdown = None
    for p in grid_vals:
        if restriction == "relative_magnitude":
            lo_id, hi_id = _rm_identified_set(beta_post, max_pre_violation, p)
        elif restriction == "smoothness":
            lo_id, hi_id = _sd_identified_set(beta_post, p, 1, period)
        else:
            raise ValueError(f"Unknown restriction '{restriction}'.")
        # Inflate the identified set by sampling uncertainty (FLCI-style).
        lo = lo_id - z * se_post
        hi = hi_id + z * se_post
        includes_zero = lo <= 0.0 <= hi
        rows.append((p, lo, hi, includes_zero))
        if breakdown is None and includes_zero:
            breakdown = p

    return HonestDiDResult(
        restriction=restriction, beta_post=beta_post, se_post=se_post,
        max_pre_violation=max_pre_violation, alpha=alpha, rows=rows,
        breakdown=breakdown,
    )
