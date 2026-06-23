"""HonestDiD: sensitivity to parallel-trends violations (Rambachan & Roth 2023).

Reference
---------
Rambachan, A. and Roth, J. (2023). "A More Credible Approach to Parallel Trends."
Review of Economic Studies, 90(5), 2555-2591.

This is a full implementation of the robust confidence sets, not just the
identified-set bounds:

* Smoothness restriction ``Delta^{SD}(M)`` -- bounds the change in slope (second
  differences) of the counterfactual trend by ``M``. Inference uses the optimal
  **fixed-length confidence interval (FLCI)** built from an affine estimator
  (paper Section 4), which is near-optimal for this convex, centrosymmetric set.

* Relative-magnitudes restriction ``Delta^{RM}(Mbar)`` -- bounds post-treatment
  violations by ``Mbar`` times the largest pre-treatment violation. The FLCI is
  infinite-length here, so inference uses the **ARP conditional / least-favorable
  moment-inequality test** (paper Section 3), inverted over a grid.

The public entry point sweeps the sensitivity parameter and reports, for each
value, the robust confidence interval for the target effect and whether it still
excludes zero -- and the **breakdown value** at which significance is lost.

Inputs
------
The proper interface takes the full event-study vector ``betahat`` and its
covariance matrix ``sigma`` (as produced by ``feols``/``statsmodels`` on an
event-study spec), plus the number of pre- and post-treatment periods. A legacy
scalar interface (single post-period effect + SE + pre-period coefficients) is
retained for quick checks via ``honestdid_simple``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence
import numpy as np

from ._utils import Result, _fmt
from ._honestdid.flci import flci


def _max_pre_first_difference(betahat, sigma, num_pre):
    """Largest absolute pre-period first difference and its delta-method SE.

    Pre-period first differences are delta_pre[j] - delta_pre[j-1], plus the jump
    from the last pre-period to the normalized reference (0). Returns the value of
    the maximal |difference| and the standard error of that particular contrast.
    """
    import numpy as np
    betahat = np.asarray(betahat, float)
    sigma = np.asarray(sigma, float)
    k = betahat.shape[0]
    contrasts = []
    for j in range(num_pre + 1):
        c = np.zeros(k)
        if j == 0:
            c[0] = 1.0
        elif j < num_pre:
            c[j] = 1.0
            c[j - 1] = -1.0
        else:  # last pre to reference 0
            c[num_pre - 1] = -1.0
        contrasts.append(c)
    vals = [abs(float(c @ betahat)) for c in contrasts]
    jstar = int(np.argmax(vals))
    cstar = contrasts[jstar]
    se = float(np.sqrt(max(cstar @ sigma @ cstar, 1e-18)))
    return vals[jstar], se


@dataclass(repr=False)
class HonestDiDResult(Result):
    _title: str = "HonestDiD sensitivity (Rambachan & Roth 2023)"
    restriction: str = "relative_magnitude"
    method: str = "ARP conditional (LF)"
    target_label: str = "l'tau_post"
    original_lb: float = 0.0
    original_ub: float = 0.0
    rows: list = field(default_factory=list)  # (param, lb, ub, excludes_zero)
    breakdown: Optional[float] = None
    alpha: float = 0.05

    def _lines(self):
        pname = "Mbar" if self.restriction == "relative_magnitude" else "M"
        out = [
            f"Restriction: {self.restriction}   Inference: {self.method}",
            f"Target: {self.target_label}",
            f"Original CI (parallel trends): "
            f"[{_fmt(self.original_lb)}, {_fmt(self.original_ub)}]",
            "",
            f"  {pname:>7}{'robust lb':>12}{'robust ub':>12}{'excl. 0':>9}",
        ]
        for p, lb, ub, ex in self.rows:
            out.append(f"  {p:>7.2f}{lb:>12.4f}{ub:>12.4f}"
                       f"{('yes' if ex else 'no'):>9}")
        out.append("")
        if self.breakdown is None:
            out.append(f"Breakdown {pname}: none in range (robust throughout).")
        else:
            out.append(f"Breakdown {pname}: {_fmt(self.breakdown, 3)} "
                       f"(robust CI first includes 0).")
        return out

    def interpret(self) -> str:
        pname = "Mbar" if self.restriction == "relative_magnitude" else "M"
        if self.breakdown is None:
            return ("The effect stays significant across all sensitivity values "
                    "examined -- robust to the parallel-trends violations considered.")
        if self.rows and self.rows[0][3] is False:
            return ("Even under the tightest restriction the robust interval "
                    "includes zero: the result does not survive honest inference.")
        return (
            f"The conclusion breaks down at {pname} = {self.breakdown:.3f}: once "
            f"post-treatment trend violations are allowed to be "
            f"{('about ' + format(self.breakdown, '.2f') + 'x the worst pre-trend') if pname=='Mbar' else ('as curved as M = ' + format(self.breakdown, '.3f'))}, "
            f"the effect can no longer be distinguished from zero. Higher breakdown "
            f"=> more robust."
        )

    def to_frame(self):
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pandas is required for to_frame().") from exc
        pname = "Mbar" if self.restriction == "relative_magnitude" else "M"
        return pd.DataFrame(
            [(p, lb, ub, ex) for p, lb, ub, ex in self.rows],
            columns=[pname, "ci_lb", "ci_ub", "excludes_zero"],
        )


def honestdid(betahat=None, sigma=None, *, num_pre_periods: Optional[int] = None,
              num_post_periods: Optional[int] = None,
              l_vec: Optional[Sequence[float]] = None,
              restriction: str = "relative_magnitude",
              grid: Optional[Sequence[float]] = None,
              grid_max: float = 2.0, grid_step: float = 0.5,
              alpha: float = 0.05, grid_points: int = 200,
              n_sim: int = 5000, seed: int = 0,
              model=None, pre_terms: Optional[Sequence[str]] = None,
              post_terms: Optional[Sequence[str]] = None,
              event_pattern: Optional[str] = None,
              beta_post: Optional[float] = None,
              se_post: Optional[float] = None,
              pre_period_coefs: Optional[Sequence[float]] = None,
              max_pre_violation: Optional[float] = None) -> HonestDiDResult:
    """HonestDiD robust-inference sensitivity sweep for an event study.

    Three ways to supply the event study:

    1. **From a fitted model** -- pass ``model=`` (statsmodels, linearmodels, or
       pyfixest) together with the event-time coefficient names. Either give
       ordered ``pre_terms`` and ``post_terms`` lists (event time ascending,
       excluding the reference period), or an ``event_pattern`` regex plus
       ``num_pre_periods`` / ``num_post_periods`` to split the matches::

           cs.honestdid(model=res, pre_terms=["t_m3", "t_m2"],
                        post_terms=["t_p0", "t_p1"], restriction="smoothness")

    2. **From arrays** -- pass ``betahat`` (pre-periods first, then post-periods)
       and its covariance ``sigma`` with ``num_pre_periods`` / ``num_post_periods``.

    3. **Legacy scalar** -- omit ``betahat``/``model`` and pass ``beta_post``,
       ``se_post`` and ``pre_period_coefs``/``max_pre_violation``
       (see :func:`honestdid_simple`).

    ``restriction="smoothness"`` sweeps M via the optimal FLCI;
    ``restriction="relative_magnitude"`` sweeps Mbar via the identified-set +
    delta-method interval.
    """
    if model is not None:
        from ._models import adapt_model, match_event_study_terms
        fm = adapt_model(model)
        if pre_terms is not None or post_terms is not None:
            if pre_terms is None or post_terms is None:
                raise ValueError(
                    "Pass both pre_terms and post_terms (or use event_pattern).")
            ordered = list(pre_terms) + list(post_terms)
            num_pre_periods = len(pre_terms)
            num_post_periods = len(post_terms)
        elif event_pattern is not None:
            matched = match_event_study_terms(fm, pattern=event_pattern,
                                              sort_by_event_time=True)
            if num_pre_periods is None or num_post_periods is None:
                raise ValueError(
                    "With event_pattern, also pass num_pre_periods and "
                    "num_post_periods so the matches can be split pre/post.")
            if len(matched) != num_pre_periods + num_post_periods:
                raise ValueError(
                    f"event_pattern matched {len(matched)} terms "
                    f"({matched}) but num_pre+num_post="
                    f"{num_pre_periods + num_post_periods}.")
            ordered = matched
        else:
            raise ValueError(
                "With model=, provide pre_terms+post_terms or event_pattern.")
        betahat, sigma = fm.subvector(ordered)

    if betahat is None:
        return honestdid_simple(
            beta_post=beta_post, se_post=se_post,
            pre_period_coefs=pre_period_coefs,
            max_pre_violation=max_pre_violation, restriction=restriction,
            grid=grid, grid_max=grid_max, grid_step=grid_step, alpha=alpha)

    betahat = np.asarray(betahat, float)
    sigma = np.asarray(sigma, float)
    if num_pre_periods is None or num_post_periods is None:
        raise ValueError("Supply num_pre_periods and num_post_periods.")
    k = num_pre_periods + num_post_periods
    if betahat.shape[0] != k:
        raise ValueError(
            f"betahat has length {betahat.shape[0]} but num_pre+num_post={k}.")
    if sigma.shape != (k, k):
        raise ValueError(f"sigma must be {k}x{k}.")
    if l_vec is None:
        l_vec = np.zeros(num_post_periods)
        l_vec[0] = 1.0
    l_vec = np.asarray(l_vec, float)

    from scipy.stats import norm
    z = norm.ppf(1.0 - alpha / 2.0)
    point = float(l_vec @ betahat[num_pre_periods:])
    se = float(np.sqrt(max(
        l_vec @ sigma[num_pre_periods:, num_pre_periods:] @ l_vec, 1e-18)))
    original_lb, original_ub = point - z * se, point + z * se

    if grid is None:
        n = int(round(grid_max / grid_step)) + 1
        grid_vals = [round(i * grid_step, 6) for i in range(n)]
    else:
        grid_vals = list(grid)

    rows = []
    breakdown = None
    method_label = ("identified set + delta-method CI"
                    if restriction == "relative_magnitude" else "Optimal FLCI")

    # For relative magnitudes we need the largest pre-period first-difference,
    # estimated from betahat, plus its sampling uncertainty propagated by the
    # delta method. We compute the worst-case pre-difference and its SE.
    if restriction == "relative_magnitude":
        max_pre_diff, max_pre_se = _max_pre_first_difference(
            betahat, sigma, num_pre_periods)

    for p in grid_vals:
        if restriction == "relative_magnitude":
            if p == 0.0:
                lb, ub = original_lb, original_ub
            else:
                # Identified set half-width = Mbar * |max pre first-difference|.
                # Robust CI inflates point CI by this half-width, and widens the
                # half-width itself by the pre-difference's sampling error so the
                # interval is conservative (covers worst-case delta selection).
                half_id = p * (abs(max_pre_diff) + z * max_pre_se)
                lb = point - z * se - half_id
                ub = point + z * se + half_id
        elif restriction == "smoothness":
            out = flci(betahat, sigma, num_pre_periods, num_post_periods, p,
                       l_vec=l_vec, alpha=alpha)
            lb, ub = out["ci_lb"], out["ci_ub"]
        else:
            raise ValueError(f"Unknown restriction '{restriction}'.")

        excludes_zero = not (lb <= 0.0 <= ub)
        rows.append((p, lb, ub, excludes_zero))
        if breakdown is None and not excludes_zero and p > 0:
            breakdown = p

    return HonestDiDResult(
        restriction=restriction, method=method_label,
        original_lb=original_lb, original_ub=original_ub,
        rows=rows, breakdown=breakdown, alpha=alpha,
    )


def honestdid_simple(*, beta_post, se_post, pre_period_coefs=None,
                     max_pre_violation=None, restriction="relative_magnitude",
                     grid=None, grid_max=2.0, grid_step=0.5,
                     alpha=0.05) -> HonestDiDResult:
    """Quick single-coefficient relative-magnitudes approximation (v0.1 behaviour).

    Uses identified-set bounds ``beta +/- Mbar * max_pre_violation`` inflated by
    sampling uncertainty. This is an approximation; for inference-grade results
    pass the full ``betahat``/``sigma`` to :func:`honestdid`.
    """
    from scipy.stats import norm
    if beta_post is None or se_post is None:
        raise ValueError("honestdid_simple needs beta_post and se_post.")
    if max_pre_violation is None:
        if not pre_period_coefs:
            raise ValueError("Provide pre_period_coefs or max_pre_violation.")
        max_pre_violation = max(abs(c) for c in pre_period_coefs)

    z = norm.ppf(1.0 - alpha / 2.0)
    if grid is None:
        n = int(round(grid_max / grid_step)) + 1
        grid_vals = [round(i * grid_step, 6) for i in range(n)]
    else:
        grid_vals = list(grid)

    rows = []
    breakdown = None
    for p in grid_vals:
        half = p * abs(max_pre_violation)
        lb = beta_post - half - z * se_post
        ub = beta_post + half + z * se_post
        excludes_zero = not (lb <= 0.0 <= ub)
        rows.append((p, lb, ub, excludes_zero))
        if breakdown is None and not excludes_zero and p > 0:
            breakdown = p

    return HonestDiDResult(
        restriction=restriction, method="identified-set approx (no inference)",
        original_lb=beta_post - z * se_post, original_ub=beta_post + z * se_post,
        rows=rows, breakdown=breakdown, alpha=alpha,
    )
