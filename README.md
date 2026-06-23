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
| `cs.honestdid(...)` | Relative-magnitudes & smoothness sensitivity for parallel-trends violations | Rambachan & Roth (2023), *RES* | Difference-in-differences / event studies |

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

## Validation

Results are checked against the published reference implementations:

- **Cinelli & Hazlett** — reproduces the `sensemakr` Darfur example
  (partial R² = 0.0219, RV<sub>q=1</sub> = 0.1388, RV<sub>q,α</sub> = 0.0763).
- **E-value** — reproduces `EValue::evalues.RR(0.80, 0.71, 0.91)`
  (point 1.81, CI 1.43).
- **Oster** — reproduces the eq. (7) β\* and the closed-form δ\* for β=0.

Run `pytest` to execute the full suite.

## Scope and honesty about limits

This is a v0.1 focused on the **routinely reported statistics** from each method
— the numbers researchers put in robustness tables and appendices.

- `honestdid` implements the identified-set bounds plus a fixed-length-style
  robust interval and the **breakdown value** sweep. The exact conditional /
  hybridized FLCI procedures of Rambachan & Roth (moment-inequality
  optimization) are out of scope here; for those, use the reference
  [`HonestDiD`](https://github.com/asheshrambachan/HonestDiD) package.
- `oster` reports the headline `psacalc` quantities (β\* under a chosen δ, and
  δ\* for β=0). For multiple-root / sign-change diagnostics, see Diegert, Masten
  & Poirier (2022).
- `rosenbaum` uses the large-sample normal approximation to the signed-rank and
  Mantel-Haenszel bounds; for exact small-sample bounds, see `rbounds`/`sensitivitymv`.

Contributions extending any of these toward the full reference behaviour are
welcome.

## References

- Altonji, J., Elder, T., Taber, C. (2005). Selection on Observed and Unobserved Variables. *JPE* 113(1).
- Cinelli, C., Hazlett, C. (2020). Making Sense of Sensitivity. *JRSS-B*.
- Oster, E. (2019). Unobservable Selection and Coefficient Stability. *JBES* 37(2).
- Rambachan, A., Roth, J. (2023). A More Credible Approach to Parallel Trends. *RES* 90(5).
- Rosenbaum, P. (2002). *Observational Studies*, 2nd ed. Springer.
- VanderWeele, T., Ding, P. (2017). Sensitivity Analysis in Observational Research: Introducing the E-Value. *Ann. Intern. Med.* 167(4).

## License

MIT
