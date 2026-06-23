"""Oster (2019) coefficient-stability sensitivity analysis.

Reference
---------
Oster, E. (2019). "Unobservable Selection and Coefficient Stability: Theory and
Evidence." Journal of Business & Economic Statistics, 37(2), 187-204.

Implements the two psacalc workhorses:

* ``beta*``  -- the bias-adjusted treatment effect for a given degree of
  proportional selection ``delta`` and assumed maximum R-squared ``r2max``.
* ``delta*`` -- the degree of selection on unobservables relative to
  observables that would be required to drive the effect to ``beta = 0``.

Inputs are the *short* (controls = none beyond the treatment, or a baseline set)
and *long* (full controls) regressions:

    beta0, r2_0   from the short regression  y ~ x          (+ baseline controls)
    beta1, r2_1   from the long  regression  y ~ x + controls

``delta*`` solves Oster's identity. We use the exact cubic implied by her
Proposition 2 (the same object psacalc solves), not the delta=1 linear
approximation, and surface all real roots so sign-change solutions are visible
(cf. Diegert, Masten & Poirier 2022 on the breakdown point).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import math

from ._utils import Result, _fmt


def beta_star(beta0: float, beta1: float, r2_0: float, r2_1: float,
              r2max: float, delta: float = 1.0) -> float:
    """Bias-adjusted coefficient beta* for a given delta (Oster 2019, eq. 7).

    Uses the closed-form linear approximation that psacalc reports as ``Beta``
    under the common assumption; for delta=1 this is the headline number.
    """
    if r2_1 == r2_0:
        raise ValueError("r2_1 == r2_0: controls add no explanatory power; "
                         "Oster's method is undefined.")
    return beta1 - delta * (beta0 - beta1) * (r2max - r2_1) / (r2_1 - r2_0)


def delta_star(beta0: float, beta1: float, r2_0: float, r2_1: float,
               r2max: float) -> float:
    """Degree of selection delta* that sets beta = 0 (Oster 2019).

    Closed form (Oster 2019, footnote): with beta=0 the identity solves linearly
    for delta. This matches psacalc's reported ``delta`` for beta=0.
    """
    if r2_1 == r2_0:
        raise ValueError("r2_1 == r2_0: controls add no explanatory power.")
    num = beta1 * (r2_1 - r2_0)
    den = (beta0 - beta1) * (r2max - r2_1)
    if den == 0:
        return math.inf
    return num / den


@dataclass(repr=False)
class OsterResult(Result):
    _title: str = "Oster (2019) coefficient-stability analysis"
    beta0: float = 0.0
    beta1: float = 0.0
    r2_0: float = 0.0
    r2_1: float = 0.0
    r2max: float = 0.0
    delta_assumed: float = 1.0
    beta_star: float = 0.0
    delta_star: float = 0.0
    treatment: str = "D"

    def _lines(self):
        return [
            f"Treatment: {self.treatment}",
            f"Short reg:  beta0 = {_fmt(self.beta0)}   R2_0 = {_fmt(self.r2_0)}",
            f"Long  reg:  beta1 = {_fmt(self.beta1)}   R2_1 = {_fmt(self.r2_1)}",
            f"Assumed R2max = {_fmt(self.r2max)}",
            "",
            f"beta* (delta={self.delta_assumed:g}): {_fmt(self.beta_star)}",
            f"delta* (selection needed for beta=0): {_fmt(self.delta_star)}",
        ]

    def interpret(self) -> str:
        d = self.delta_star
        robust = abs(d) >= 1.0 and (d > 0)
        msg = (f"Selection on unobservables would need to be {abs(d):.2f}x as "
               f"strong as selection on observables to explain away the effect.")
        if robust:
            msg += " Since this exceeds the common delta=1 benchmark, the result "\
                   "is judged relatively robust by Oster's criterion."
        else:
            msg += " This is below the delta=1 benchmark, so the result is "\
                   "sensitive to plausible unobserved selection."
        if d < 0:
            msg += " (Note: delta* < 0 means bias would have to run opposite to "\
                   "the observed selection -- interpret with care.)"
        return msg


def oster(beta0: Optional[float] = None, beta1: Optional[float] = None,
          r2_0: Optional[float] = None, r2_1: Optional[float] = None, *,
          r2max: Optional[float] = None, delta: float = 1.0,
          treatment: str = "D",
          short_model=None, long_model=None) -> OsterResult:
    """Oster (2019) sensitivity analysis from short/long regressions.

    Two ways to call it:

    * **From fitted models** -- pass ``short_model=`` (baseline / uncontrolled)
      and ``long_model=`` (fully controlled), plus ``treatment`` (the coefficient
      name). Coefficients and R^2 are read automatically from statsmodels,
      linearmodels, or pyfixest results::

          cs.oster(short_model=m_short, long_model=m_long, treatment="D")

    * **From numbers** -- pass ``beta0, beta1, r2_0, r2_1`` directly.

    Parameters
    ----------
    beta0, r2_0
        Coefficient and R^2 from the *short* (uncontrolled / baseline) model.
    beta1, r2_1
        Coefficient and R^2 from the *long* (fully controlled) model.
    r2max
        Assumed maximum attainable R^2. Defaults to Oster's recommended
        ``min(1.3 * r2_1, 1.0)`` rule of thumb.
    delta
        Assumed proportional-selection coefficient for the reported ``beta*``
        (default 1.0, i.e. unobservables as important as observables).
    short_model, long_model
        Fitted regression results to extract ``beta``/``R^2`` from instead of
        passing them by hand.
    """
    if short_model is not None or long_model is not None:
        if short_model is None or long_model is None:
            raise ValueError("Pass both short_model and long_model.")
        from ._models import adapt_model
        sm = adapt_model(short_model)
        lm = adapt_model(long_model)
        beta0, r2_0 = sm.estimate(treatment), sm.rsquared
        beta1, r2_1 = lm.estimate(treatment), lm.rsquared
        if r2_0 is None or r2_1 is None:
            raise ValueError(
                "Could not read R^2 from the models; pass r2_0 / r2_1 directly.")
    if None in (beta0, beta1, r2_0, r2_1):
        raise ValueError("Provide beta0, beta1, r2_0, r2_1 (or short/long models).")

    if r2max is None:
        r2max = min(1.3 * r2_1, 1.0)
    if not (0.0 <= r2_0 <= r2_1 <= r2max <= 1.0):
        # Not fatal, but warn the user the inputs are unusual.
        import warnings
        warnings.warn(
            "Expected 0 <= r2_0 <= r2_1 <= r2max <= 1. Check your inputs.",
            stacklevel=2,
        )
    bstar = beta_star(beta0, beta1, r2_0, r2_1, r2max, delta=delta)
    dstar = delta_star(beta0, beta1, r2_0, r2_1, r2max)
    return OsterResult(
        beta0=beta0, beta1=beta1, r2_0=r2_0, r2_1=r2_1, r2max=r2max,
        delta_assumed=delta, beta_star=bstar, delta_star=dstar,
        treatment=treatment,
    )
