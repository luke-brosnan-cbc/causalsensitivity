# causalsensitivity

**One package for the sensitivity-analysis battery.** Estimate a causal effect
once, then sweep it through every standard robustness check from the applied
econometrics and epidemiology literatures — without juggling five different R and
Stata packages, each with its own conventions and quirks.

```python
import causalsensitivity as cs

cs.cinelli(estimate=0.097, se=0.023, dof=783)   # robustness values + partial R²
cs.oster(beta0=0.13, beta1=0.097, r2_0=0.10, r2_1=0.22)
cs.evalue(0.80, lo=0.71, hi=0.91)               # E-value for unmeasured confounding
cs.rosenbaum(matched_pair_differences)          # hidden-bias bounds
cs.honestdid(beta_post=0.042, se_post=0.008, pre_period_coefs=[...])
```

Every function returns a small, printable result object with a `.interpret()`
method (plain-English reading) and `.to_dict()` (for programmatic use).

## Methods

| Function | Method | Reference | Use when |
|---|---|---|---|
| `cs.cinelli(...)` | Robustness values, partial R² of treatment with outcome | Cinelli & Hazlett (2020), *JRSS-B* | Any OLS estimate; reports the minimum confounder strength to overturn the result |
| `cs.partial_r2(...)` | Bias-adjusted estimates / t-values for hypothesized or benchmarked confounders | Cinelli & Hazlett (2020) | "What if a confounder were as strong as covariate X?" |
| `cs.oster(...)` | δ\* (selection needed for β=0) and β\* (bias-adjusted effect) | Oster (2019), *JBES* (`psacalc`) | Coefficient-stability arguments from short vs. long regressions |
| `cs.aet(...)` | Selection-on-observables ratio | Altonji, Elder & Taber (2005), *JPE* | Quick selection-ratio reading of coefficient movement |
| `cs.evalue(...)` | E-value (point + CI) | VanderWeele & Ding (2017), *Ann. Intern. Med.* | Risk/odds/hazard ratios or standardized differences |
| `cs.rosenbaum(...)` | Γ-bounds (Wilcoxon signed-rank & Mantel-Haenszel) | Rosenbaum (2002); DiPrete & Gangl (`mhbounds`) | Matched / paired observational designs |
| `cs.honestdid(...)` | Relative-magnitudes & smoothness sensitivity for parallel-trends violations | Rambachan & Roth (2023), *RES* | Difference-in-differences / event studies (FLCI + identified-set CI) |

## Installation

```bash
pip install causalsensitivity                 # core methods, no heavy deps
pip install "causalsensitivity[stats]"        # + scipy (sharper t-quantiles)
pip install "causalsensitivity[models]"       # + statsmodels/pandas (pass fitted models)
```

The core OVB, E-value, Oster, AET and HonestDiD routines run on the **standard
library alone**. `scipy` is used only to refine the t-distribution quantile in
the uncertainty-aware robustness value (a normal approximation is used as a
fallback). `statsmodels` is needed only if you pass a fitted model object instead
of numbers.

## Passing a fitted model

`cinelli` and `partial_r2` accept a fitted `statsmodels` result directly:

```python
import statsmodels.formula.api as smf
model = smf.ols("peace ~ harmed + female + age", data=df).fit()
cs.cinelli(model, treatment="harmed")
```

## Plotting

With `matplotlib` installed (`pip install "causalsensitivity[plot]"`), every
major result has a publication-style plot under `cs.plotting`:

```python
ax = cs.plotting.plot_honestdid(result)        # robust CIs across M / Mbar
ax = cs.plotting.plot_cinelli_contour(result)  # sensemakr-style OVB contours
ax = cs.plotting.plot_oster(beta0, beta1, r2_0, r2_1)  # beta* across R2max
ax = cs.plotting.plot_rosenbaum(result)        # p-value bounds across Gamma
ax = cs.plotting.plot_evalue(result)           # bias-factor curve
ax.figure.savefig("sensitivity.png", dpi=200, bbox_inches="tight")
```

Each returns the `Axes` so you can restyle or compose into multi-panel figures.

## HonestDiD: the full interface

`honestdid` takes the full event-study vector and its covariance, matching the
reference package's inputs:

```python
import numpy as np
betahat = np.array([0.005, -0.01, 0.012, -0.008, 0.02,  0.30, 0.35])  # 5 pre, 2 post
sigma   = ...  # k x k covariance from your event-study regression

# Smoothness restriction: optimal fixed-length confidence intervals
cs.honestdid(betahat, sigma, num_pre_periods=5, num_post_periods=2,
             restriction="smoothness", grid=[0, 0.01, 0.02, 0.03])

# Relative magnitudes: identified-set CI swept over Mbar
cs.honestdid(betahat, sigma, num_pre_periods=5, num_post_periods=2,
             restriction="relative_magnitude", grid=[0, 0.5, 1.0, 1.5])

# Average of post-period effects instead of the first:
cs.honestdid(betahat, sigma, num_pre_periods=5, num_post_periods=2,
             l_vec=[0.5, 0.5])
```

Pass `betahat` ordered pre-periods first (event time ascending) then
post-periods, excluding the normalized reference period.

## Working directly from fitted models

Every method that needs regression output can read it straight from a fitted
model — no copying coefficients by hand. **statsmodels**, **linearmodels**, and
**pyfixest** results are all auto-detected, including those fitted with robust or
clustered covariance (the right standard errors flow through automatically).

```python
import statsmodels.formula.api as smf
short = smf.ols("y ~ D", df).fit()
long  = smf.ols("y ~ D + x1 + x2", df).fit()

cs.oster(short_model=short, long_model=long, treatment="D")   # reads beta, R^2
cs.aet(restricted_model=short, full_model=long, treatment="D")
cs.cinelli(model=long, treatment="D")                          # robust SE respected
```

For **HonestDiD**, point it at a fitted event-study regression and name the
event-time coefficients — either as ordered `pre_terms` / `post_terms`, or via a
regex `event_pattern`:

```python
# pre/post lists (event time ascending, reference period omitted)
cs.honestdid(model=res,
             pre_terms=["gm3", "gm2"],
             post_terms=["gp0", "gp1", "gp2"],
             restriction="smoothness", grid=[0, 0.05, 0.1])

# or match coefficient names with a regex
cs.honestdid(model=res, event_pattern=r"^g[mp]\d+$",
             num_pre_periods=2, num_post_periods=3,
             restriction="relative_magnitude")
```

This works with `pyfixest` fixed-effects models and clustered SEs too — the
common applied event-study setup:

```python
import pyfixest as pf
res = pf.feols("y ~ gm3 + gm2 + gp0 + gp1 + gp2 | unit + period",
               df, vcov={"CRV1": "unit"})
cs.honestdid(model=res, pre_terms=["gm3", "gm2"],
             post_terms=["gp0", "gp1", "gp2"], restriction="smoothness")
```

You can always fall back to passing numbers directly if your estimator isn't one
of the supported libraries.

### Not sure what your coefficients are called?

Estimators decorate names in their own ways (patsy's `C(x)[T.level]`, pyfixest
interaction expansions, numpy-string wrapping). Two helpers make this painless:

```python
cs.coef_names(res)                              # exact names, in model order
cs.preview_event_study_terms(res, r"^g[mp]\d+$")  # what a regex selects, sorted
```

Name lookups are forgiving: a unique substring resolves (`"D"` finds
`"C(treat)[T.D]"`), a typo returns a *"did you mean…"* suggestion, and an
ambiguous request lists the candidates instead of silently picking one. For the
event-study regex path, matched terms are auto-sorted by event time, understanding
`g-3` / `gm3` / `lead3` (pre-periods) and `gp1` / `lag1` (post-periods) — so a
scrambled regression column order still comes out in the right sequence. If your
names embed an unrelated integer (e.g. a literal `ref=-1` in the label), pass
explicit `pre_terms` / `post_terms` instead.

## Validation

Results are checked against the published reference implementations:

- **Cinelli & Hazlett** — reproduces the `sensemakr` Darfur example
  (partial R² = 0.0219, RV<sub>q=1</sub> = 0.1388, RV<sub>q,α</sub> = 0.0763).
- **E-value** — reproduces `EValue::evalues.RR(0.80, 0.71, 0.91)`
  (point 1.81, CI 1.43).
- **Oster** — reproduces the eq. (7) β\* and the closed-form δ\* for β=0.
- **HonestDiD FLCI** — the affine estimator recovers the linear-extrapolation
  weights and reproduces the qualitative breakdown behaviour of
  `createSensitivityResults`.

Run `pytest` to execute the full suite (26 tests).

## Scope and honesty about limits

- **HonestDiD smoothness (ΔSD)** uses the **optimal fixed-length confidence
  interval** built from an affine estimator with closed-form worst-case bias over
  the second-difference polytope — inference-grade, matching the reference method
  for this convex, centrosymmetric restriction.
- **HonestDiD relative magnitudes (ΔRM)** reports the **identified-set interval
  inflated by the delta method** for the binding pre-period difference. This is
  the transparent partial-identification interval many applied papers report and
  is correct as a *set*; it is *not* the full Andrews–Roth–Pakes conditional /
  least-favorable test (which profiles out the nuisance trend via moment-inequality
  optimization). For ΔRM inference-grade conditional confidence sets, cross-check
  against the reference [`HonestDiD`](https://github.com/asheshrambachan/HonestDiD)
  package. The breakdown values and sweep here are suitable for routine reporting.
- `oster` reports the headline `psacalc` quantities; for multiple-root /
  sign-change diagnostics see Diegert, Masten & Poirier (2022).
- `rosenbaum` uses the large-sample normal approximation; for exact small-sample
  bounds see `rbounds` / `sensitivitymv`.

A quick single-coefficient relative-magnitudes approximation remains available as
`cs.honestdid_simple(beta_post=..., se_post=..., pre_period_coefs=...)`.

## References

- Altonji, J., Elder, T., Taber, C. (2005). Selection on Observed and Unobserved Variables. *JPE* 113(1).
- Cinelli, C., Hazlett, C. (2020). Making Sense of Sensitivity. *JRSS-B*.
- Oster, E. (2019). Unobservable Selection and Coefficient Stability. *JBES* 37(2).
- Rambachan, A., Roth, J. (2023). A More Credible Approach to Parallel Trends. *RES* 90(5).
- Rosenbaum, P. (2002). *Observational Studies*, 2nd ed. Springer.
- VanderWeele, T., Ding, P. (2017). Sensitivity Analysis in Observational Research: Introducing the E-Value. *Ann. Intern. Med.* 167(4).

## License

MIT
