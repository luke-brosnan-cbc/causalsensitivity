"""Cinelli & Hazlett (2020) omitted-variable-bias sensitivity analysis.

Reference
---------
Cinelli, C. and Hazlett, C. (2020). "Making Sense of Sensitivity: Extending
Omitted Variable Bias." Journal of the Royal Statistical Society, Series B.

This implements the same statistics as the R/Stata package ``sensemakr``:
the partial R-squared of the treatment with the outcome, the robustness value
``RV_q`` (and its significance-aware variant ``RV_{q, alpha}``), and the
bias-adjusted estimate / t-value under a hypothesized confounder strength.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import math

from ._utils import Result, _extract_from_model, _fmt, t_critical


def partial_r2_from_t(t_stat: float, dof: float) -> float:
    """Partial R^2 of a coefficient implied by its t-statistic and dof."""
    return (t_stat ** 2) / (t_stat ** 2 + dof)


def robustness_value(t_stat: float, dof: float, q: float = 1.0,
                     alpha: float = 1.0) -> float:
    """Robustness value RV_{q, alpha} (Cinelli & Hazlett 2020, eq. for RV).

    With ``alpha = 1`` this is the point-estimate robustness value RV_q: the
    minimum partial R^2 a confounder must share with *both* treatment and
    outcome to move the estimate by a proportion ``q`` of itself (q=1 -> to 0).
    With ``alpha < 1`` it additionally accounts for sampling uncertainty.
    """
    fq = q * abs(t_stat) / math.sqrt(dof)
    if alpha < 1.0:
        f_crit = t_critical(dof - 1.0, alpha) / math.sqrt(dof - 1.0)
    else:
        f_crit = 0.0
    fqa = fq - f_crit
    if fqa <= 0:
        return 0.0
    return 0.5 * (math.sqrt(fqa ** 4 + 4.0 * fqa ** 2) - fqa ** 2)


@dataclass(repr=False)
class CinelliResult(Result):
    _title: str = "Cinelli & Hazlett (2020) sensitivity analysis"
    estimate: float = 0.0
    se: float = 0.0
    t_value: float = 0.0
    dof: float = 0.0
    q: float = 1.0
    alpha: float = 0.05
    partial_r2: float = 0.0
    rv_q: float = 0.0
    rv_q_alpha: float = 0.0
    treatment: str = "D"

    def _lines(self):
        return [
            f"Treatment: {self.treatment}",
            f"Coef. estimate: {_fmt(self.estimate)}   SE: {_fmt(self.se)}   "
            f"t-value: {_fmt(self.t_value)}",
            f"Partial R2 of treatment with outcome: {_fmt(self.partial_r2)}",
            f"Robustness Value (q={self.q}): {_fmt(self.rv_q)}",
            f"Robustness Value (q={self.q}, alpha={self.alpha}): {_fmt(self.rv_q_alpha)}",
        ]

    def interpret(self) -> str:
        return (
            f"An unobserved confounder explaining {self.rv_q*100:.1f}% of the residual "
            f"variance of both treatment and outcome is enough to bring the point "
            f"estimate to a {self.q*100:.0f}% reduction. Confounders explaining less "
            f"than {self.rv_q_alpha*100:.1f}% of each cannot render the estimate "
            f"statistically insignificant at the {self.alpha} level."
        )


def cinelli(model=None, treatment: Optional[str] = None, *,
            estimate: Optional[float] = None, se: Optional[float] = None,
            dof: Optional[float] = None, q: float = 1.0,
            alpha: float = 0.05) -> CinelliResult:
    """Cinelli & Hazlett robustness values and partial R^2.

    Parameters
    ----------
    model, treatment
        A fitted statsmodels result and the treatment coefficient name.
    estimate, se, dof
        Alternatively, supply the numbers directly (no model needed).
    q
        Proportion of the estimate to reduce (q=1 means down to zero).
    alpha
        Significance level for the uncertainty-aware robustness value.
    """
    if model is not None:
        if treatment is None:
            raise ValueError("Provide `treatment` when passing a model.")
        from ._models import adapt_model
        fm = adapt_model(model)
        estimate, se = fm.estimate(treatment), fm.se(treatment)
        if dof is None:
            dof = fm.dof
        if dof is None:
            raise ValueError(
                "Could not read residual dof from the model; pass dof=.")
    else:
        if None in (estimate, se, dof):
            raise ValueError("Provide either `model` or estimate/se/dof.")
        treatment = treatment or "D"

    t_value = estimate / se
    r2 = partial_r2_from_t(t_value, dof)
    rv_q = robustness_value(t_value, dof, q=q, alpha=1.0)
    rv_qa = robustness_value(t_value, dof, q=q, alpha=alpha)
    return CinelliResult(
        estimate=estimate, se=se, t_value=t_value, dof=dof, q=q, alpha=alpha,
        partial_r2=r2, rv_q=rv_q, rv_q_alpha=rv_qa, treatment=treatment,
    )
