"""End-to-end example: running the full sensitivity battery on one estimate.

This mirrors the workflow the package is designed to remove friction from:
estimate a causal effect once, then sweep it through every standard robustness
check without juggling five different packages and conventions.

We use the Cinelli & Hazlett (2020) Darfur numbers as the running example for the
OVB-based methods, and illustrative inputs for the design-based ones.

Run with:  python examples/darfur_walkthrough.py
"""

import causalsensitivity as cs


def main():
    # The headline estimate: effect of `directlyharmed` on attitudes toward peace.
    estimate, se, dof = 0.09732, 0.02326, 783

    print("\n# 1. Cinelli & Hazlett robustness values --------------------------")
    c = cs.cinelli(estimate=estimate, se=se, dof=dof,
                   treatment="directlyharmed", q=1.0, alpha=0.05)
    print(c)
    print("\n" + c.interpret())

    print("\n# 2. Partial R-squared bias adjustment ----------------------------")
    # A confounder once as strong as observed covariates, say r2dz.x=0.01,
    # r2yz.dx=0.05; plus the extreme scenario.
    p = cs.partial_r2(estimate=estimate, se=se, dof=dof,
                      r2dz_x=[0.01, 0.05], r2yz_dx=[0.05, 0.10])
    print(p)

    print("\n# 3. E-value (converting the standardized effect) -----------------")
    # Treat the standardized effect as an SMD for illustration.
    d = estimate / 0.5  # pretend outcome SD ~ 0.5 for a rough standardized effect
    e = cs.evalue(d, lo=(estimate - 1.96 * se) / 0.5,
                  hi=(estimate + 1.96 * se) / 0.5, measure="SMD")
    print(e)
    print("\n" + e.interpret())

    print("\n# 4. Oster coefficient stability ----------------------------------")
    # Short vs long regression coefficients and R-squareds (illustrative).
    o = cs.oster(beta0=0.13, beta1=0.0973, r2_0=0.10, r2_1=0.22,
                 treatment="directlyharmed")
    print(o)
    print("\n" + o.interpret())

    print("\n# 5. Altonji-Elder-Taber selection ratio --------------------------")
    a = cs.aet(beta_restricted=0.13, beta_full=0.0973,
               treatment="directlyharmed")
    print(a)
    print("\n" + a.interpret())

    print("\n# 6. Rosenbaum bounds (matched-pair design) -----------------------")
    import random
    random.seed(42)
    paired_diffs = [random.gauss(0.4, 1.0) for _ in range(120)]
    rb = cs.rosenbaum(paired_diffs, gamma_max=2.5, gamma_step=0.25)
    print(rb)
    print("\n" + rb.interpret())

    print("\n# 7. HonestDiD (parallel-trends sensitivity) ----------------------")
    import numpy as np
    # Event study: 5 pre-periods (near zero -> clean pre-trends), 2 post-periods.
    betahat = np.array([0.005, -0.01, 0.012, -0.008, 0.02, 0.30, 0.35])
    k = 7
    base = np.full((k, k), 0.25)
    np.fill_diagonal(base, 1.0)
    sigma = 0.02 ** 2 * base

    h_sd = cs.honestdid(betahat, sigma, num_pre_periods=5, num_post_periods=2,
                        restriction="smoothness", grid=[0, 0.01, 0.02, 0.03, 0.05])
    print(h_sd)
    print("\n" + h_sd.interpret())

    h_rm = cs.honestdid(betahat, sigma, num_pre_periods=5, num_post_periods=2,
                        restriction="relative_magnitude", grid=[0, 0.5, 1.0, 1.5, 2.0])
    print("\n" + str(h_rm))

    # Optionally render plots (requires matplotlib).
    try:
        import matplotlib
        matplotlib.use("Agg")
        cs.plotting.plot_honestdid(h_sd).figure.savefig(
            "honestdid_smoothness.png", dpi=150, bbox_inches="tight")
        cs.plotting.plot_cinelli_contour(c).figure.savefig(
            "cinelli_contour.png", dpi=150, bbox_inches="tight")
        print("\n(Saved honestdid_smoothness.png and cinelli_contour.png)")
    except ImportError:
        print("\n(Install matplotlib to render the sensitivity plots.)")


if __name__ == "__main__":
    main()
