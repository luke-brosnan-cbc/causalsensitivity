"""VanderWeele & Ding (2017) E-values for unmeasured confounding.

Reference
---------
VanderWeele, T.J. and Ding, P. (2017). "Sensitivity Analysis in Observational
Research: Introducing the E-Value." Annals of Internal Medicine, 167(4), 268-274.

The E-value is the minimum strength of association, on the risk-ratio scale,
that an unmeasured confounder would need with *both* the treatment and the
outcome (above and beyond measured covariates) to fully explain away an observed
association. A second E-value is reported for the confidence-interval limit
closer to the null.

Supports the common effect measures and the conversions used by the R/Stata
``EValue`` package: risk/rate ratio (RR), odds ratio (OR), hazard ratio (HR),
standardized mean difference (SMD / OLS), via approximate RR conversions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import math

from ._utils import Result, _fmt


def _evalue_rr(rr: float) -> float:
    """Core E-value transform for a risk ratio (assumes rr >= 1)."""
    if rr < 1.0:
        rr = 1.0 / rr
    if rr == 1.0:
        return 1.0
    return rr + math.sqrt(rr * (rr - 1.0))


def _to_rr(est: float, measure: str, rare: bool = False) -> float:
    """Convert a point estimate to an approximate risk ratio."""
    measure = measure.lower()
    if measure in ("rr", "irr", "rate_ratio", "risk_ratio"):
        return est
    if measure in ("or", "odds_ratio"):
        return est if rare else math.sqrt(est)        # VanderWeele sqrt approx
    if measure in ("hr", "hazard_ratio"):
        return est if rare else (1 - 0.5 ** math.sqrt(est)) / (1 - 0.5 ** math.sqrt(1 / est))
    raise ValueError(f"Unknown measure '{measure}'. Use RR, OR, HR, or SMD.")


def _smd_to_rr(d: float) -> float:
    """Approximate RR from a standardized mean difference (Chinn/VanderWeele)."""
    return math.exp(0.91 * d)


@dataclass(repr=False)
class EValueResult(Result):
    _title: str = "VanderWeele & Ding (2017) E-value"
    measure: str = "RR"
    rr_point: float = 0.0
    evalue_point: float = 0.0
    rr_ci_limit: Optional[float] = None
    evalue_ci: Optional[float] = None

    def _lines(self):
        out = [
            f"Effect measure: {self.measure} (converted RR = {_fmt(self.rr_point)})",
            f"E-value for point estimate: {_fmt(self.evalue_point)}",
        ]
        if self.evalue_ci is not None:
            out.append(
                f"E-value for CI limit closest to null "
                f"(RR={_fmt(self.rr_ci_limit)}): {_fmt(self.evalue_ci)}"
            )
        else:
            out.append("E-value for CI: NA (no confidence limits supplied)")
        return out

    def interpret(self) -> str:
        e = self.evalue_point
        s = (f"An unmeasured confounder associated with both treatment and "
             f"outcome by a risk ratio of at least {e:.2f} (each) could explain "
             f"away the point estimate; weaker confounding could not.")
        if self.evalue_ci is not None:
            s += (f" To shift the confidence interval to include the null, "
                  f"confounding of at least {self.evalue_ci:.2f} would be needed.")
        return s


def evalue(estimate: float, *, lo: Optional[float] = None,
           hi: Optional[float] = None, measure: str = "RR",
           rare: bool = False, true: float = 1.0) -> EValueResult:
    """Compute E-values for an observed association.

    Parameters
    ----------
    estimate
        The observed point estimate on the scale given by ``measure``.
    lo, hi
        Optional confidence-interval limits (same scale as ``estimate``).
    measure
        One of ``"RR"``, ``"OR"``, ``"HR"``, ``"SMD"`` (case-insensitive).
        ``OR``/``HR`` use VanderWeele's approximate RR conversions; pass
        ``rare=True`` for the rare-outcome case where OR/HR ~ RR directly.
    rare
        Whether the outcome is rare (affects OR/HR conversion).
    true
        Risk-ratio value to which to shift the estimate (default 1, the null).
    """
    measure_u = measure.upper()
    if measure_u == "SMD":
        rr_point = _smd_to_rr(estimate)
        rr_lo = _smd_to_rr(lo) if lo is not None else None
        rr_hi = _smd_to_rr(hi) if hi is not None else None
    else:
        rr_point = _to_rr(estimate, measure, rare=rare)
        rr_lo = _to_rr(lo, measure, rare=rare) if lo is not None else None
        rr_hi = _to_rr(hi, measure, rare=rare) if hi is not None else None

    # Shift toward a (possibly non-null) true value on the RR scale.
    true_rr = true
    def _shift(x):
        if x is None:
            return None
        return x / true_rr if x >= true_rr else true_rr / x

    ev_point = _evalue_rr(_shift(rr_point))

    # E-value for the CI limit closer to the (shifted) null.
    ev_ci = None
    rr_ci_limit = None
    if rr_lo is not None or rr_hi is not None:
        if rr_point >= true_rr:
            rr_ci_limit = rr_lo            # lower limit is closer to null
        else:
            rr_ci_limit = rr_hi            # upper limit is closer to null
        if rr_ci_limit is not None:
            shifted = _shift(rr_ci_limit)
            # If the interval already crosses the null, no confounding is needed.
            crosses = (rr_lo is not None and rr_hi is not None and
                       rr_lo <= true_rr <= rr_hi)
            ev_ci = 1.0 if crosses else _evalue_rr(shifted)

    return EValueResult(measure=measure_u, rr_point=rr_point,
                        evalue_point=ev_point, rr_ci_limit=rr_ci_limit,
                        evalue_ci=ev_ci)
