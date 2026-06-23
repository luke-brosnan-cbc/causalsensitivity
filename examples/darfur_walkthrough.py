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
    h = cs.honestdid(beta_post=0.0423, se_post=0.0083,
                     pre_period_coefs=[-0.0063, 0.0041, -0.0028],
                     grid_max=2.0, grid_step=0.5)
    print(h)
    print("\n" + h.interpret())


if __name__ == "__main__":
    main()
