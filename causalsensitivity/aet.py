"""Altonji, Elder & Taber (2005) selection-ratio sensitivity analysis.

Reference
---------
Altonji, J., Elder, T., and Taber, C. (2005). "Selection on Observed and
Unobserved Variables: Assessing the Effectiveness of Catholic Schools."
Journal of Political Economy, 113(1), 151-184.

The AET intuition: use the amount of selection on *observed* controls (revealed
by how the treatment coefficient moves when controls are added) to gauge how
much selection on *unobservables* would be needed to explain the whole effect.
Oster (2019) later generalized this by also scaling for R-squared movements;
AET is the special case that treats coefficient movement directly.

The classic AET ratio for "how much stronger would selection on unobservables
have to be than selection on observables to explain away the estimate" is

    ratio = beta_full / (beta_restricted - beta_full)

A large ratio means the estimate is robust: unobservable selection would have to
dwarf observable selection to null the effect.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from ._utils import Result, _fmt


@dataclass(repr=False)
class AETResult(Result):
    _title: str = "Altonji-Elder-Taber selection ratio"
    beta_restricted: float = 0.0
    beta_full: float = 0.0
    ratio: float = 0.0
    treatment: str = "D"

    def _lines(self):
        return [
            f"Treatment: {self.treatment}",
            f"Restricted-model coef (few/no controls): {_fmt(self.beta_restricted)}",
            f"Full-model coef (all controls):          {_fmt(self.beta_full)}",
            f"AET selection ratio: {_fmt(self.ratio)}",
        ]

    def interpret(self) -> str:
        r = self.ratio
        if not math.isfinite(r):
            return ("Coefficient did not move when controls were added; the AET "
                    "ratio is undefined (infinite robustness under this measure).")
        return (
            f"Selection on unobservables would need to be about {abs(r):.2f}x the "
            f"selection on observables to fully account for the estimate. "
            f"{'Values at or above 1 are commonly read as reassuring.' if abs(r) >= 1 else 'A value below 1 suggests the result is fragile to unobserved selection.'}"
        )


def aet(beta_restricted: float, beta_full: float, *,
        treatment: str = "D") -> AETResult:
    """Altonji-Elder-Taber selection ratio from restricted/full coefficients.

    Parameters
    ----------
    beta_restricted
        Treatment coefficient from the restricted model (no / baseline controls).
    beta_full
        Treatment coefficient from the full model (with all observed controls).
    """
    move = beta_restricted - beta_full
    ratio = math.inf if move == 0 else beta_full / move
    return AETResult(beta_restricted=beta_restricted, beta_full=beta_full,
                     ratio=ratio, treatment=treatment)
