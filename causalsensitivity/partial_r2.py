"""Partial R-squared sensitivity analysis (Cinelli & Hazlett 2020).

Given hypothesized confounder strengths -- how much residual variance of the
treatment (``r2dz_x``) and of the outcome (``r2yz_dx``) an unobserved confounder
``Z`` explains -- this computes the bias-adjusted estimate and t-value, and can
calibrate those strengths against observed covariates ("benchmarking").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence
import math

from ._utils import Result, _extract_from_model, _fmt
from .cinelli import partial_r2_from_t


def bias(r2dz_x: float, r2yz_dx: float, se: float, dof: float) -> float:
    """Omitted-variable bias on the coefficient scale (Cinelli & Hazlett 2020)."""
    bf = math.sqrt(r2yz_dx * r2dz_x / (1.0 - r2dz_x))
    return bf * se * math.sqrt(dof)


def adjusted_estimate(estimate: float, r2dz_x: float, r2yz_dx: float,
                      se: float, dof: float, reduce: bool = True) -> float:
    b = bias(r2dz_x, r2yz_dx, se, dof)
    if reduce:
        return math.copysign(1.0, estimate) * (abs(estimate) - b)
    return math.copysign(1.0, estimate) * (abs(estimate) + b)


def adjusted_se(r2dz_x: float, r2yz_dx: float, se: float, dof: float) -> float:
    return math.sqrt((1.0 - r2yz_dx) / (1.0 - r2dz_x)) * se * math.sqrt(dof / (dof - 1.0))


def adjusted_t(estimate: float, r2dz_x: float, r2yz_dx: float, se: float,
               dof: float, reduce: bool = True) -> float:
    est_adj = adjusted_estimate(estimate, r2dz_x, r2yz_dx, se, dof, reduce)
    se_adj = adjusted_se(r2dz_x, r2yz_dx, se, dof)
    if se_adj == 0:
        # Confounder explains 100% of the outcome residual variance: the
        # adjusted t-statistic is undefined (infinite information). Report inf
        # with the sign of the adjusted estimate, or 0 if the estimate is nulled.
        if est_adj == 0:
            return 0.0
        return math.copysign(math.inf, est_adj)
    return est_adj / se_adj


def benchmark_bounds(r2dxj_x: float, r2yxj_dx: float, kd: float = 1.0,
                     ky: Optional[float] = None):
    """Bound confounder strength relative to an observed covariate Xj.

    Following sensemakr's ``ovb_partial_r2_bound``: given the partial R^2 of an
    observed covariate with treatment (``r2dxj_x``) and outcome (``r2yxj_dx``),
    a confounder ``kd`` times as strongly associated with the treatment (and
    ``ky`` times with the outcome) implies the bounds below.
    """
    if ky is None:
        ky = kd
    # sensemakr exact bound:
    r2dz_x = kd * (r2dxj_x / (1.0 - r2dxj_x))
    if r2dz_x >= 1:
        raise ValueError("Implied r2dz_x >= 1; reduce kd or pick a weaker benchmark.")
    r2zxj_xd = kd * (r2dxj_x ** 2) / ((1.0 - kd * r2dxj_x) * (1.0 - r2dxj_x))
    r2yz_dx = ((math.sqrt(ky) + math.sqrt(r2zxj_xd)) /
               math.sqrt(1.0 - r2zxj_xd)) ** 2 * (r2yxj_dx / (1.0 - r2yxj_dx))
    r2yz_dx = min(r2yz_dx, 1.0)
    return r2dz_x, r2yz_dx


@dataclass(repr=False)
class PartialR2Result(Result):
    _title: str = "Partial R-squared sensitivity analysis"
    estimate: float = 0.0
    se: float = 0.0
    dof: float = 0.0
    treatment: str = "D"
    partial_r2: float = 0.0
    scenarios: list = field(default_factory=list)

    def _lines(self):
        out = [
            f"Treatment: {self.treatment}",
            f"Unadjusted estimate: {_fmt(self.estimate)}  (SE {_fmt(self.se)})",
            f"Partial R2 of treatment with outcome: {_fmt(self.partial_r2)}",
            "",
            "Bias-adjusted scenarios:",
            f"  {'label':<18}{'r2dz.x':>9}{'r2yz.dx':>9}{'adj.est':>10}{'adj.t':>9}",
        ]
        for s in self.scenarios:
            out.append(
                f"  {s['label']:<18}{s['r2dz_x']:>9.4f}{s['r2yz_dx']:>9.4f}"
                f"{s['adjusted_estimate']:>10.4f}{s['adjusted_t']:>9.4f}"
            )
        return out


def partial_r2(model=None, treatment: Optional[str] = None, *,
               estimate: Optional[float] = None, se: Optional[float] = None,
               dof: Optional[float] = None,
               r2dz_x: Optional[Sequence[float] | float] = None,
               r2yz_dx: Optional[Sequence[float] | float] = None,
               reduce: bool = True) -> PartialR2Result:
    """Partial R^2 sensitivity: bias-adjusted estimate(s) for given confounders.

    Supply one or more hypothesized ``(r2dz_x, r2yz_dx)`` pairs. With none given,
    an "extreme scenario" row (r2yz_dx = 1) plus the partial R^2 itself is shown.
    """
    if model is not None:
        if treatment is None:
            raise ValueError("Provide `treatment` when passing a model.")
        estimate, se, dof, treatment = _extract_from_model(model, treatment)
    else:
        if None in (estimate, se, dof):
            raise ValueError("Provide either `model` or estimate/se/dof.")
        treatment = treatment or "D"

    t_value = estimate / se
    r2 = partial_r2_from_t(t_value, dof)

    scenarios = []
    if r2dz_x is None:
        pairs = [("extreme (r2yz.dx=1)", r2, 1.0)]
    else:
        dz = [r2dz_x] if isinstance(r2dz_x, (int, float)) else list(r2dz_x)
        yz = r2yz_dx if r2yz_dx is not None else dz
        yz = [yz] if isinstance(yz, (int, float)) else list(yz)
        if len(yz) == 1 and len(dz) > 1:
            yz = yz * len(dz)
        pairs = [(f"scenario {i+1}", d, y) for i, (d, y) in enumerate(zip(dz, yz))]

    for label, d, y in pairs:
        scenarios.append({
            "label": label, "r2dz_x": d, "r2yz_dx": y,
            "adjusted_estimate": adjusted_estimate(estimate, d, y, se, dof, reduce),
            "adjusted_t": adjusted_t(estimate, d, y, se, dof, reduce),
        })

    return PartialR2Result(estimate=estimate, se=se, dof=dof, treatment=treatment,
                           partial_r2=r2, scenarios=scenarios)
