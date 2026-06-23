"""Working directly from fitted models (statsmodels / pyfixest / linearmodels).

Run with:  python examples/from_fitted_models.py

Shows how every regression-based sensitivity method can read coefficients (and
the right covariance) straight off a fitted model, including an event study for
HonestDiD.
"""

import numpy as np
import pandas as pd
import causalsensitivity as cs


def main():
    rng = np.random.default_rng(2)
    n = 600
    x1, x2 = rng.standard_normal(n), rng.standard_normal(n)
    D = (0.4 * x1 + rng.standard_normal(n) > 0).astype(float)
    y = 0.25 * D + 0.6 * x1 - 0.3 * x2 + rng.standard_normal(n)
    df = pd.DataFrame(dict(y=y, D=D, x1=x1, x2=x2))

    import statsmodels.formula.api as smf
    short = smf.ols("y ~ D", df).fit()
    long = smf.ols("y ~ D + x1 + x2", df).fit()
    long_robust = smf.ols("y ~ D + x1 + x2", df).fit(cov_type="HC1")

    print("# Oster, from fitted short/long models -----------------------------")
    print(cs.oster(short_model=short, long_model=long, treatment="D"))
    print("\n# AET, from fitted models ------------------------------------------")
    print(cs.aet(restricted_model=short, full_model=long, treatment="D"))
    print("\n# Cinelli, reading the HC1 robust SE off the model -----------------")
    print(cs.cinelli(model=long_robust, treatment="D"))

    # ---- Event study for HonestDiD ------------------------------------------
    units, times = 200, [-3, -2, -1, 0, 1, 2]
    rows = []
    for u in range(units):
        ui = rng.standard_normal()
        treated = u < units // 2
        for t in times:
            eff = (0.30 if t >= 0 else 0.0) * treated
            rows.append(dict(unit=u, evt=t, treated=int(treated),
                             y=ui + 0.1 * t + eff + rng.standard_normal() * 0.5))
    ev = pd.DataFrame(rows)
    names = {t: ("gm" + str(-t) if t < 0 else "gp" + str(t)) for t in times}
    for t in times:
        if t == -1:
            continue
        ev[names[t]] = ((ev.evt == t) & (ev.treated == 1)).astype(float)
    terms = [names[t] for t in times if t != -1]
    res = smf.ols("y ~ " + " + ".join(terms) + " + C(evt) + C(unit)", ev).fit()

    print("\n# HonestDiD, straight from the fitted event study ------------------")
    h = cs.honestdid(model=res, pre_terms=["gm3", "gm2"],
                     post_terms=["gp0", "gp1", "gp2"],
                     restriction="smoothness", grid=[0, 0.05, 0.1, 0.2])
    print(h)
    print("\n" + h.interpret())


if __name__ == "__main__":
    main()
