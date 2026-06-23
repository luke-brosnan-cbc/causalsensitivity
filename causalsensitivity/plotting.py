"""Plotting helpers for causalsensitivity results.

All functions require ``matplotlib`` (an optional dependency). Each returns the
``matplotlib.axes.Axes`` it drew on, so callers can further customise or save:

    ax = cs.plotting.plot_honestdid(result)
    ax.figure.savefig("sensitivity.png", dpi=200, bbox_inches="tight")

The plots mirror the conventions of the reference packages:

* ``plot_honestdid`` -- robust confidence intervals across the sensitivity
  parameter (M or Mbar), with the original parallel-trends CI highlighted, in the
  style of ``HonestDiD::createSensitivityPlot``.
* ``plot_cinelli_contour`` -- contours of the bias-adjusted estimate (or t-value)
  over the (r2dz.x, r2yz.dx) plane, in the style of ``sensemakr``'s
  ``ovb_contour_plot``.
* ``plot_oster`` -- bias-adjusted beta* across a range of R2max values.
* ``plot_rosenbaum`` -- p-value bounds across Gamma, with the alpha threshold.
* ``plot_evalue`` -- the bias-factor curve a confounder must clear.
"""

from __future__ import annotations

from typing import Optional
import numpy as np


def _require_mpl():
    try:
        import matplotlib.pyplot as plt  # noqa: F401
        return plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Plotting requires matplotlib. Install with "
            "`pip install causalsensitivity[plot]` or `pip install matplotlib`."
        ) from exc


# --------------------------------------------------------------------- HonestDiD
def plot_honestdid(result, ax=None, color="#c0392b", original_color="#2c3e50"):
    """Plot robust CIs across the sensitivity parameter for a HonestDiD result."""
    plt = _require_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))

    pname = "M̄" if result.restriction == "relative_magnitude" else "M"
    params = [r[0] for r in result.rows]
    lbs = [r[1] for r in result.rows]
    ubs = [r[2] for r in result.rows]
    mids = [(lo + hi) / 2 for lo, hi in zip(lbs, ubs)]

    # Original parallel-trends CI as the leftmost (anchor) interval.
    ax.errorbar([-_spacing(params)], [(result.original_lb + result.original_ub) / 2],
                yerr=[[(result.original_ub - result.original_lb) / 2],
                      [(result.original_ub - result.original_lb) / 2]],
                fmt="s", color=original_color, capsize=4, lw=2,
                label="Original (parallel trends)")

    ax.errorbar(params, mids,
                yerr=[[m - lo for m, lo in zip(mids, lbs)],
                      [hi - m for m, hi in zip(mids, ubs)]],
                fmt="o", color=color, capsize=4, lw=2, label="Robust CI")

    ax.axhline(0.0, color="grey", lw=1, ls="--", zorder=0)
    if result.breakdown is not None:
        ax.axvline(result.breakdown, color="grey", lw=1, ls=":",
                   label=f"Breakdown {pname}={result.breakdown:.3g}")

    ax.set_xlabel(f"Sensitivity parameter {pname}")
    ax.set_ylabel("Effect (robust 95% CI)")
    ax.set_title("HonestDiD sensitivity (Rambachan & Roth 2023)")
    ax.legend(frameon=False, fontsize=9)
    return ax


def _spacing(params):
    if len(params) >= 2:
        return (max(params) - min(params)) / (len(params) + 1) or 0.5
    return 0.5


# ----------------------------------------------------------------- Cinelli contour
def plot_cinelli_contour(result, kind="estimate", ax=None, grid=40,
                         r2_max=0.4, benchmarks=None):
    """Contour plot of bias-adjusted estimate/t over confounder strengths.

    Parameters
    ----------
    result : CinelliResult
        From ``cs.cinelli(...)`` (needs estimate, se, dof).
    kind : {"estimate", "t"}
        Whether contours show the bias-adjusted point estimate or t-value.
    r2_max : float
        Upper limit of both partial-R^2 axes.
    benchmarks : list of (label, r2dz_x, r2yz_dx), optional
        Points to mark (e.g. observed-covariate benchmarks).
    """
    plt = _require_mpl()
    from .partial_r2 import adjusted_estimate, adjusted_t

    if ax is None:
        _, ax = plt.subplots(figsize=(6.2, 5.4))

    est, se, dof = result.estimate, result.se, result.dof
    xs = np.linspace(0, r2_max, grid)
    ys = np.linspace(0, r2_max, grid)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)
    for i in range(grid):
        for j in range(grid):
            if kind == "t":
                Z[i, j] = adjusted_t(est, X[i, j], Y[i, j], se, dof)
            else:
                Z[i, j] = adjusted_estimate(est, X[i, j], Y[i, j], se, dof)

    cs_ = ax.contour(X, Y, Z, colors="#34495e", linewidths=1)
    ax.clabel(cs_, inline=True, fontsize=8, fmt="%.2g")
    # Highlight the critical contour (0 for estimate, +/-1.96 for t).
    crit = 0.0 if kind == "estimate" else 1.96
    ax.contour(X, Y, Z, levels=[crit], colors="#c0392b", linewidths=2)

    ax.scatter([0], [0], color="black", zorder=5)
    ax.annotate("unadjusted", (0, 0), textcoords="offset points",
                xytext=(8, 8), fontsize=9)
    if benchmarks:
        for label, rx, ry in benchmarks:
            ax.scatter([rx], [ry], color="#2980b9", marker="D", zorder=5)
            ax.annotate(label, (rx, ry), textcoords="offset points",
                        xytext=(6, 6), fontsize=9, color="#2980b9")

    ax.set_xlabel(r"Partial $R^2$ of confounder with treatment ($r^2_{D\sim Z|X}$)")
    ax.set_ylabel(r"Partial $R^2$ of confounder with outcome ($r^2_{Y\sim Z|D,X}$)")
    label = "bias-adjusted estimate" if kind == "estimate" else "bias-adjusted t"
    ax.set_title(f"Sensitivity contours: {label}")
    return ax


# --------------------------------------------------------------------- Oster
def plot_oster(beta0, beta1, r2_0, r2_1, ax=None, r2max_grid=None, delta=1.0):
    """Plot bias-adjusted beta* across a range of assumed R2max values."""
    plt = _require_mpl()
    from .oster import beta_star

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    if r2max_grid is None:
        r2max_grid = np.linspace(r2_1, min(1.0, 3 * r2_1), 50)

    betas = [beta_star(beta0, beta1, r2_0, r2_1, rm, delta=delta)
             for rm in r2max_grid]
    ax.plot(r2max_grid, betas, color="#2c3e50", lw=2)
    ax.axhline(0.0, color="#c0392b", lw=1.5, ls="--", label=r"$\beta^*=0$")
    ax.axvline(min(1.3 * r2_1, 1.0), color="grey", lw=1, ls=":",
               label=r"Oster $R^2_{max}=1.3\tilde{R}$")
    ax.scatter([r2_1], [beta1], color="#2980b9", zorder=5, label="controlled estimate")
    ax.set_xlabel(r"Assumed $R^2_{max}$")
    ax.set_ylabel(r"Bias-adjusted $\beta^*$ (Oster 2019)")
    ax.set_title(rf"Oster coefficient stability ($\delta={delta:g}$)")
    ax.legend(frameon=False, fontsize=9)
    return ax


# ------------------------------------------------------------------- Rosenbaum
def plot_rosenbaum(result, ax=None):
    """Plot Rosenbaum p-value bounds across Gamma."""
    plt = _require_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    gammas = [r[0] for r in result.rows]
    p_lo = [r[1] for r in result.rows]
    p_hi = [r[2] for r in result.rows]
    ax.plot(gammas, p_hi, color="#c0392b", lw=2, label="upper-bound p-value")
    ax.plot(gammas, p_lo, color="#2980b9", lw=2, ls="--", label="lower-bound p-value")
    ax.fill_between(gammas, p_lo, p_hi, color="#c0392b", alpha=0.08)
    ax.axhline(result.alpha, color="grey", lw=1, ls=":",
               label=f"alpha = {result.alpha}")
    if result.critical_gamma is not None:
        ax.axvline(result.critical_gamma, color="grey", lw=1, ls="-.",
                   label=f"critical Γ = {result.critical_gamma:.2g}")
    ax.set_xlabel(r"$\Gamma$ (hidden-bias odds multiplier)")
    ax.set_ylabel("p-value bounds")
    ax.set_title("Rosenbaum sensitivity bounds")
    ax.legend(frameon=False, fontsize=9)
    return ax


# --------------------------------------------------------------------- E-value
def plot_evalue(result, ax=None, rr_max=None):
    """Visualise the E-value as the confounding strength needed to explain away."""
    plt = _require_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.5))

    e = result.evalue_point
    rr_max = rr_max or (e * 1.8)
    rrs = np.linspace(1.0, rr_max, 200)
    # The bias factor a confounder of strength RR_UD = RR_UY = g can produce is
    # g^2 / (2g - 1) (VanderWeele & Ding). The E-value is where this equals the
    # observed RR. Plot the curve and mark the E-value.
    bias_factor = rrs ** 2 / (2 * rrs - 1)
    ax.plot(rrs, bias_factor, color="#2c3e50", lw=2,
            label="max bias factor achievable")
    ax.axhline(result.rr_point if result.rr_point >= 1 else 1 / result.rr_point,
               color="#c0392b", lw=1.5, ls="--", label="observed association (RR)")
    ax.axvline(e, color="#2980b9", lw=1.5, ls=":",
               label=f"E-value = {e:.2f}")
    ax.scatter([e], [result.rr_point if result.rr_point >= 1
                     else 1 / result.rr_point], color="#2980b9", zorder=5)
    ax.set_xlabel("Confounder–treatment = confounder–outcome RR")
    ax.set_ylabel("Bias factor")
    ax.set_title("E-value (VanderWeele & Ding 2017)")
    ax.legend(frameon=False, fontsize=9)
    return ax
