"""Rosenbaum bounds for matched observational studies.

Reference
---------
Rosenbaum, P.R. (2002). "Observational Studies." 2nd ed. Springer.
Also the Stata ``rbounds`` / ``mhbounds`` packages (DiPrete & Gangl 2004) which
this mirrors for the binary-outcome / signed-rank cases.

Rosenbaum's sensitivity parameter ``Gamma`` measures departure from random
assignment: two matched units with identical observed covariates may differ in
their odds of treatment by up to a factor of ``Gamma``. ``Gamma = 1`` is the
no-hidden-bias (randomized) benchmark. The analysis asks: how large must
``Gamma`` grow before the treatment-effect inference becomes inconclusive?

Two designs are supported:

* ``method="signed_rank"`` -- Wilcoxon signed-rank test for matched pairs with
  continuous outcomes (Rosenbaum's classic bounds on the p-value).
* ``method="mh"`` -- Mantel-Haenszel bounds for binary outcomes in matched sets,
  following ``mhbounds``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence
import math

from ._utils import Result, _fmt


def _normal_sf(z: float) -> float:
    """Upper-tail standard normal probability."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _signed_rank_bounds(differences: Sequence[float], gamma: float):
    """Lower/upper bound p-values for the Wilcoxon signed-rank statistic.

    Drops zero differences, ranks |differences|, and computes the large-sample
    normal-approximation bounds at the given ``Gamma`` (Rosenbaum 2002, ch. 4).
    """
    diffs = [d for d in differences if d != 0]
    n = len(diffs)
    if n == 0:
        raise ValueError("All paired differences are zero.")
    # Rank absolute differences (average ranks for ties).
    order = sorted(range(n), key=lambda i: abs(diffs[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(diffs[order[j + 1]]) == abs(diffs[order[i]]):
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1

    # Signed-rank statistic: sum of ranks where difference > 0.
    w = sum(r for d, r in zip(diffs, ranks) if d > 0)

    p_plus = gamma / (1.0 + gamma)
    e_max = p_plus * sum(ranks)
    e_min = (1.0 - p_plus) * sum(ranks)
    var = p_plus * (1.0 - p_plus) * sum(r * r for r in ranks)
    sd = math.sqrt(var)

    if sd == 0:
        return 1.0, 1.0
    z_upper = (w - e_min) / sd   # uses minimal expectation -> upper p-bound
    z_lower = (w - e_max) / sd   # uses maximal expectation -> lower p-bound
    p_upper = _normal_sf(z_lower)
    p_lower = _normal_sf(z_upper)
    return p_lower, p_upper


def _mh_bounds(table_a: int, n_treated: int, n_total: int, m_outcome: int,
               gamma: float):
    """Mantel-Haenszel one-sided p-value bounds (binary outcome).

    Simplified single-stratum bound following mhbounds' large-sample form.
    ``table_a`` is the count of treated successes; ``n_treated`` treated units;
    ``m_outcome`` total successes; ``n_total`` total units.
    """
    # Expectation/variance bounds via the hypergeometric mean shifted by Gamma.
    # Use the standard mhbounds normal approximation.
    e = n_treated * m_outcome / n_total
    var = (n_treated * (n_total - n_treated) * m_outcome *
           (n_total - m_outcome)) / (n_total ** 2 * (n_total - 1))
    if var <= 0:
        return 1.0, 1.0
    sd = math.sqrt(var)
    # Gamma inflates/deflates the expectation by the bias factor.
    bias = (gamma - 1.0) / (gamma + 1.0) * sd
    z_plus = (table_a - (e + bias)) / sd
    z_minus = (table_a - (e - bias)) / sd
    p_lower = _normal_sf(z_minus)
    p_upper = _normal_sf(z_plus)
    return min(p_lower, p_upper), max(p_lower, p_upper)


@dataclass(repr=False)
class RosenbaumResult(Result):
    _title: str = "Rosenbaum bounds (hidden-bias sensitivity)"
    method: str = "signed_rank"
    gammas: list = field(default_factory=list)
    rows: list = field(default_factory=list)  # list of (gamma, p_lower, p_upper)
    alpha: float = 0.05
    critical_gamma: Optional[float] = None

    def _lines(self):
        out = [
            f"Method: {self.method}",
            f"  {'Gamma':>7}{'p-lower':>12}{'p-upper':>12}",
        ]
        for g, pl, pu in self.rows:
            out.append(f"  {g:>7.2f}{pl:>12.5f}{pu:>12.5f}")
        if self.critical_gamma is not None:
            out += ["",
                    f"Critical Gamma (upper-bound p crosses {self.alpha}): "
                    f"{_fmt(self.critical_gamma, 2)}"]
        return out

    def interpret(self) -> str:
        if self.critical_gamma is None:
            return ("The conclusion remains significant across all Gamma values "
                    "examined -- highly insensitive to hidden bias.")
        return (
            f"The result becomes inconclusive once Gamma reaches "
            f"~{self.critical_gamma:.2f}: a hidden confounder that made matched "
            f"units differ in their odds of treatment by that factor could overturn "
            f"the finding. Larger critical Gamma => more robust."
        )


def rosenbaum(differences: Optional[Sequence[float]] = None, *,
              method: str = "signed_rank",
              gamma: Optional[Sequence[float]] = None,
              gamma_max: float = 3.0, gamma_step: float = 0.1,
              alpha: float = 0.05,
              table_a: Optional[int] = None, n_treated: Optional[int] = None,
              n_total: Optional[int] = None,
              m_outcome: Optional[int] = None) -> RosenbaumResult:
    """Rosenbaum sensitivity bounds over a grid of Gamma values.

    Parameters
    ----------
    differences
        For ``method="signed_rank"``: the matched-pair outcome differences
        (treated minus control). Zeros are dropped.
    method
        ``"signed_rank"`` (continuous, matched pairs) or ``"mh"`` (binary,
        Mantel-Haenszel). For ``"mh"`` supply ``table_a``, ``n_treated``,
        ``n_total`` and ``m_outcome`` instead of ``differences``.
    gamma
        Explicit sequence of Gamma values; otherwise a grid from 1 to
        ``gamma_max`` in steps of ``gamma_step`` is used.
    alpha
        Significance threshold used to report the critical Gamma.
    """
    if gamma is None:
        n_steps = int(round((gamma_max - 1.0) / gamma_step)) + 1
        gammas = [round(1.0 + i * gamma_step, 6) for i in range(n_steps)]
    else:
        gammas = list(gamma)

    rows = []
    critical = None
    for g in gammas:
        if method == "signed_rank":
            if differences is None:
                raise ValueError("`differences` required for signed_rank method.")
            pl, pu = _signed_rank_bounds(differences, g)
        elif method == "mh":
            if None in (table_a, n_treated, n_total, m_outcome):
                raise ValueError(
                    "mh method needs table_a, n_treated, n_total, m_outcome.")
            pl, pu = _mh_bounds(table_a, n_treated, n_total, m_outcome, g)
        else:
            raise ValueError(f"Unknown method '{method}'.")
        rows.append((g, pl, pu))
        if critical is None and g > 1.0 and pu > alpha:
            critical = g

    return RosenbaumResult(method=method, gammas=gammas, rows=rows,
                           alpha=alpha, critical_gamma=critical)
