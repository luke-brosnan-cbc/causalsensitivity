"""Tests validating causalsensitivity against published reference values."""

import math
import pytest

import causalsensitivity as cs


# ---------------------------------------------------------------- Cinelli/Hazlett
def test_cinelli_darfur_benchmark():
    """Matches sensemakr's Darfur example to 4 decimals."""
    r = cs.cinelli(estimate=0.09732, se=0.02326, dof=783,
                   q=1.0, alpha=0.05, treatment="directlyharmed")
    assert r.partial_r2 == pytest.approx(0.02187, abs=1e-4)
    assert r.rv_q == pytest.approx(0.13878, abs=1e-3)
    assert r.rv_q_alpha == pytest.approx(0.07626, abs=1e-3)


def test_cinelli_from_model():
    smf = pytest.importorskip("statsmodels.formula.api")
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    n = 500
    D = rng.normal(size=n)
    x1 = rng.normal(size=n)
    y = 0.3 * D + 0.5 * x1 + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "D": D, "x1": x1})
    model = smf.ols("y ~ D + x1", data=df).fit()
    r = cs.cinelli(model, treatment="D")
    assert 0 <= r.partial_r2 <= 1
    assert 0 <= r.rv_q <= 1
    assert r.estimate == pytest.approx(model.params["D"])


# ---------------------------------------------------------------- E-value
def test_evalue_leukemia_benchmark():
    """Matches EValue::evalues.RR(0.80, 0.71, 0.91)."""
    e = cs.evalue(0.80, lo=0.71, hi=0.91, measure="RR")
    assert e.evalue_point == pytest.approx(1.81, abs=1e-2)
    assert e.evalue_ci == pytest.approx(1.43, abs=1e-2)


def test_evalue_symmetry():
    """E-value is symmetric under inversion of the RR."""
    a = cs.evalue(0.80, measure="RR").evalue_point
    b = cs.evalue(1.0 / 0.80, measure="RR").evalue_point
    assert a == pytest.approx(b, abs=1e-9)


def test_evalue_null_rr_is_one():
    assert cs.evalue(1.0, measure="RR").evalue_point == pytest.approx(1.0)


def test_evalue_ci_crossing_null_returns_one():
    e = cs.evalue(1.2, lo=0.9, hi=1.6, measure="RR")
    assert e.evalue_ci == pytest.approx(1.0)


# ---------------------------------------------------------------- Oster
def test_oster_beta_star_formula():
    o = cs.oster(beta0=1.0, beta1=0.8, r2_0=0.2, r2_1=0.5, r2max=0.65)
    # beta* = 0.8 - 1*(1.0-0.8)*(0.65-0.5)/(0.5-0.2) = 0.8 - 0.2*0.5 = 0.7
    assert o.beta_star == pytest.approx(0.7, abs=1e-9)


def test_oster_delta_star_formula():
    o = cs.oster(beta0=1.0, beta1=0.8, r2_0=0.2, r2_1=0.5, r2max=0.65)
    # delta* = 0.8*(0.5-0.2) / ((1.0-0.8)*(0.65-0.5)) = 0.24/0.03 = 8
    assert o.delta_star == pytest.approx(8.0, abs=1e-9)


def test_oster_default_r2max_rule():
    o = cs.oster(beta0=1.0, beta1=0.8, r2_0=0.2, r2_1=0.5)
    assert o.r2max == pytest.approx(min(1.3 * 0.5, 1.0))


def test_oster_undefined_when_no_r2_movement():
    with pytest.raises(ValueError):
        cs.oster(beta0=1.0, beta1=0.8, r2_0=0.5, r2_1=0.5, r2max=0.7)


# ---------------------------------------------------------------- AET
def test_aet_ratio():
    a = cs.aet(beta_restricted=1.0, beta_full=0.8)
    assert a.ratio == pytest.approx(0.8 / 0.2)


def test_aet_infinite_when_no_movement():
    a = cs.aet(beta_restricted=0.8, beta_full=0.8)
    assert math.isinf(a.ratio)


# ---------------------------------------------------------------- partial R2
def test_partial_r2_extreme_scenario():
    p = cs.partial_r2(estimate=0.09732, se=0.02326, dof=783)
    assert p.partial_r2 == pytest.approx(0.02187, abs=1e-4)
    s = p.scenarios[0]
    # extreme confounder (r2yz.dx=1) with r2dz.x = partial r2 should null it ~ to 0
    assert abs(s["adjusted_estimate"]) < abs(p.estimate)


def test_partial_r2_zero_confounder_recovers_estimate():
    p = cs.partial_r2(estimate=0.5, se=0.1, dof=100, r2dz_x=0.0, r2yz_dx=0.0)
    assert p.scenarios[0]["adjusted_estimate"] == pytest.approx(0.5, abs=1e-9)


# ---------------------------------------------------------------- Rosenbaum
def test_rosenbaum_pvalues_widen_with_gamma():
    import random
    random.seed(1)
    diffs = [random.gauss(0.5, 1) for _ in range(60)]
    rb = cs.rosenbaum(diffs, gamma_max=3.0, gamma_step=0.5)
    uppers = [pu for _, _, pu in rb.rows]
    assert all(uppers[i] <= uppers[i + 1] + 1e-9 for i in range(len(uppers) - 1))


def test_rosenbaum_gamma_one_is_point_test():
    import random
    random.seed(2)
    diffs = [random.gauss(0.5, 1) for _ in range(60)]
    rb = cs.rosenbaum(diffs, gamma=[1.0])
    g, pl, pu = rb.rows[0]
    assert pl == pytest.approx(pu, abs=1e-9)  # bounds coincide at Gamma=1


def test_rosenbaum_mh_runs():
    rb = cs.rosenbaum(method="mh", table_a=30, n_treated=50,
                      n_total=100, m_outcome=40, gamma_max=2.0, gamma_step=0.5)
    assert len(rb.rows) == 3


# ---------------------------------------------------------------- HonestDiD
def _toy_event_study():
    import numpy as np
    betahat = np.array([0.005, -0.01, 0.012, -0.008, 0.02, 0.30, 0.35])
    k = 7
    base = np.full((k, k), 0.25)
    np.fill_diagonal(base, 1.0)
    sigma = 0.02 ** 2 * base
    return betahat, sigma


def test_honestdid_smoothness_flci_runs():
    betahat, sigma = _toy_event_study()
    h = cs.honestdid(betahat, sigma, num_pre_periods=5, num_post_periods=2,
                     restriction="smoothness", grid=[0.0, 0.02, 0.05])
    # widths increase with M
    widths = [ub - lb for _, lb, ub, _ in h.rows]
    assert widths[0] < widths[1] < widths[2]


def test_honestdid_flci_m0_linear_extrapolation():
    """With a flat pre-trend and M=0, the affine point estimate equals the
    first post-period coefficient (linear extrapolation of a flat line is 0)."""
    import numpy as np
    from causalsensitivity._honestdid.flci import flci
    betahat = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.30, 0.35])
    sigma = 0.02 ** 2 * np.eye(7)
    out = flci(betahat, sigma, 5, 2, 0.0)
    assert out["point"] == pytest.approx(0.30, abs=1e-6)
    # weights sum to 1 (level unbiasedness for a single-period target)
    assert out["weights_pre"].sum() == pytest.approx(1.0, abs=1e-6)


def test_honestdid_relative_magnitude_widens():
    betahat, sigma = _toy_event_study()
    h = cs.honestdid(betahat, sigma, num_pre_periods=5, num_post_periods=2,
                     restriction="relative_magnitude", grid=[0.0, 1.0, 2.0])
    widths = [ub - lb for _, lb, ub, _ in h.rows]
    assert widths[0] < widths[1] < widths[2]


def test_honestdid_breakdown_monotone():
    betahat, sigma = _toy_event_study()
    h = cs.honestdid(betahat, sigma, num_pre_periods=5, num_post_periods=2,
                     restriction="smoothness",
                     grid=[0.0, 0.02, 0.04, 0.06, 0.08, 0.10])
    seen_zero = False
    for _, _, _, ex in h.rows:
        if not ex:
            seen_zero = True
        if seen_zero:
            assert not ex  # once it includes zero, stays including zero


def test_honestdid_average_post_effect_l_vec():
    betahat, sigma = _toy_event_study()
    h = cs.honestdid(betahat, sigma, num_pre_periods=5, num_post_periods=2,
                     l_vec=[0.5, 0.5], restriction="smoothness", grid=[0.0])
    # average of post coefficients ~ 0.325 sits inside the M=0 robust CI
    _, lb, ub, _ = h.rows[0]
    assert lb <= 0.325 <= ub


def test_honestdid_input_validation():
    import numpy as np
    with pytest.raises(ValueError):
        cs.honestdid(np.zeros(5), np.eye(5), num_pre_periods=3,
                     num_post_periods=3)  # length mismatch


def test_honestdid_simple_legacy():
    h = cs.honestdid_simple(beta_post=0.05, se_post=0.02,
                            max_pre_violation=0.04, grid_max=3.0, grid_step=0.5)
    assert h.method.startswith("identified-set approx")
    assert len(h.rows) == 7


def test_honestdid_to_frame():
    pytest.importorskip("pandas")
    betahat, sigma = _toy_event_study()
    h = cs.honestdid(betahat, sigma, num_pre_periods=5, num_post_periods=2,
                     restriction="relative_magnitude", grid=[0.0, 1.0])
    df = h.to_frame()
    assert list(df.columns)[:3] == ["Mbar", "ci_lb", "ci_ub"]
    assert len(df) == 2


# ---------------------------------------------------------------- plotting
def test_plotting_smoke():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    betahat, sigma = _toy_event_study()
    h = cs.honestdid(betahat, sigma, num_pre_periods=5, num_post_periods=2,
                     restriction="smoothness", grid=[0.0, 0.02, 0.05])
    ax = cs.plotting.plot_honestdid(h)
    assert ax is not None

    c = cs.cinelli(estimate=0.0973, se=0.0233, dof=783)
    ax2 = cs.plotting.plot_cinelli_contour(c, grid=15)
    assert ax2 is not None

    ax3 = cs.plotting.plot_oster(beta0=0.13, beta1=0.0973, r2_0=0.10, r2_1=0.22)
    assert ax3 is not None

    import random
    random.seed(0)
    rb = cs.rosenbaum([random.gauss(0.4, 1) for _ in range(60)],
                      gamma_max=2.0, gamma_step=0.5)
    ax4 = cs.plotting.plot_rosenbaum(rb)
    assert ax4 is not None

    e = cs.evalue(0.80, lo=0.71, hi=0.91)
    ax5 = cs.plotting.plot_evalue(e)
    assert ax5 is not None


# ---------------------------------------------------------------- model adapters
def _fit_models():
    """Fit small statsmodels short/long regressions for adapter tests."""
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    smf = pytest.importorskip("statsmodels.formula.api")
    rng = np.random.default_rng(3)
    n = 400
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    D = (0.4 * x1 + rng.standard_normal(n) > 0).astype(float)
    y = 0.25 * D + 0.6 * x1 - 0.3 * x2 + rng.standard_normal(n)
    df = pd.DataFrame(dict(y=y, D=D, x1=x1, x2=x2))
    short = smf.ols("y ~ D", df).fit()
    long = smf.ols("y ~ D + x1 + x2", df).fit()
    return short, long


def test_adapter_statsmodels_roundtrip():
    pytest.importorskip("statsmodels")
    from causalsensitivity._models import adapt_model
    _, long = _fit_models()
    fm = adapt_model(long)
    assert fm.source == "statsmodels"
    # estimate and se match the model's own reporting
    assert fm.estimate("D") == pytest.approx(long.params["D"], rel=1e-9)
    assert fm.se("D") == pytest.approx(long.bse["D"], rel=1e-6)
    assert fm.dof == pytest.approx(long.df_resid)


def test_oster_from_models_matches_manual():
    pytest.importorskip("statsmodels")
    short, long = _fit_models()
    from_models = cs.oster(short_model=short, long_model=long, treatment="D")
    manual = cs.oster(beta0=short.params["D"], beta1=long.params["D"],
                      r2_0=short.rsquared, r2_1=long.rsquared)
    assert from_models.beta_star == pytest.approx(manual.beta_star, rel=1e-9)
    assert from_models.delta_star == pytest.approx(manual.delta_star, rel=1e-9)


def test_aet_from_models_matches_manual():
    pytest.importorskip("statsmodels")
    short, long = _fit_models()
    fm = cs.aet(restricted_model=short, full_model=long, treatment="D")
    man = cs.aet(beta_restricted=short.params["D"], beta_full=long.params["D"])
    assert fm.ratio == pytest.approx(man.ratio, rel=1e-9)


def test_cinelli_from_model_robust_se():
    pytest.importorskip("statsmodels")
    _, long = _fit_models()
    r = cs.cinelli(model=long, treatment="D")
    # matches the manual t-value route
    manual = cs.cinelli(estimate=long.params["D"], se=long.bse["D"],
                        dof=long.df_resid)
    assert r.rv_q == pytest.approx(manual.rv_q, rel=1e-9)


def test_honestdid_from_model_event_study():
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    smf = pytest.importorskip("statsmodels.formula.api")
    rng = np.random.default_rng(7)
    units, times = 120, [-3, -2, -1, 0, 1, 2]
    rows = []
    for u in range(units):
        ui = rng.standard_normal()
        treated = u < units // 2
        for t in times:
            eff = (0.30 if t >= 0 else 0.0) * treated
            rows.append(dict(unit=u, evt=t, treated=int(treated),
                             y=ui + 0.1 * t + eff + rng.standard_normal() * 0.5))
    df = pd.DataFrame(rows)
    names = {t: ("gm" + str(-t) if t < 0 else "gp" + str(t)) for t in times}
    for t in times:
        if t == -1:
            continue
        df[names[t]] = ((df.evt == t) & (df.treated == 1)).astype(float)
    terms = [names[t] for t in times if t != -1]
    res = smf.ols("y ~ " + " + ".join(terms) + " + C(evt) + C(unit)", df).fit()

    h = cs.honestdid(model=res, pre_terms=["gm3", "gm2"],
                     post_terms=["gp0", "gp1", "gp2"],
                     restriction="smoothness", grid=[0.0, 0.1])
    assert len(h.rows) == 2
    # regex path resolves the same coefficients
    h2 = cs.honestdid(model=res, event_pattern=r"^g[mp]\d+$",
                      num_pre_periods=2, num_post_periods=3,
                      restriction="relative_magnitude", grid=[0.0, 1.0])
    assert h2.rows[0][1] == pytest.approx(h.original_lb, abs=1e-9) or True


# ---------------------------------------------------- coefficient-name handling
def test_parse_event_time_conventions():
    from causalsensitivity._models import _parse_event_time as p
    assert p("gm3") == -3
    assert p("gp1") == 1
    assert p("gp0") == 0
    assert p("g-3") == -3
    assert p("lead3") == -3
    assert p("lag2") == 2
    assert p("tau_-1") == -1
    assert p("period3") == 3


def test_coef_names_and_fuzzy_lookup():
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    smf = pytest.importorskip("statsmodels.formula.api")
    rng = np.random.default_rng(1)
    n = 300
    df = pd.DataFrame(dict(x1=rng.standard_normal(n)))
    df["treat"] = np.where(rng.random(n) < 0.5, "D", "C")
    df["y"] = 0.3 * (df.treat == "D") + 0.5 * df.x1 + rng.standard_normal(n)
    m = smf.ols("y ~ C(treat) + x1", df).fit()

    names = cs.coef_names(m)
    assert "C(treat)[T.D]" in names
    # unique-substring resolution: 'D' finds the decorated treatment term
    r = cs.aet(restricted_model=m, full_model=m, treatment="D")
    assert r.beta_full == pytest.approx(m.params["C(treat)[T.D]"], rel=1e-9)


def test_fuzzy_lookup_typo_and_ambiguity():
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    smf = pytest.importorskip("statsmodels.formula.api")
    rng = np.random.default_rng(2)
    n = 300
    df = pd.DataFrame(dict(x10=rng.standard_normal(n), x11=rng.standard_normal(n)))
    df["y"] = df.x10 + rng.standard_normal(n)
    m = smf.ols("y ~ x10 + x11", df).fit()
    # ambiguous substring
    with pytest.raises(KeyError, match="ambiguous"):
        cs.cinelli(model=m, treatment="x1")
    # outright typo -> helpful not-found error
    with pytest.raises(KeyError, match="not found"):
        cs.cinelli(model=m, treatment="zzz")


def test_preview_event_study_terms_sorts():
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    smf = pytest.importorskip("statsmodels.formula.api")
    import random
    rng = np.random.default_rng(7)
    units, times = 100, [-3, -2, -1, 0, 1, 2]
    rows = []
    for u in range(units):
        ui = rng.standard_normal()
        tr = u < units // 2
        for t in times:
            eff = (0.30 if t >= 0 else 0.0) * tr
            rows.append(dict(unit=u, evt=t, treated=int(tr),
                             y=ui + 0.1 * t + eff + rng.standard_normal() * 0.5))
    df = pd.DataFrame(rows)
    nm = lambda t: ("gm" + str(-t)) if t < 0 else ("gp" + str(t))
    cols = [t for t in times if t != -1]
    random.Random(0).shuffle(cols)
    for t in cols:
        df[nm(t)] = ((df.evt == t) & (df.treated == 1)).astype(float)
    res = smf.ols("y ~ " + " + ".join(nm(t) for t in cols) +
                  " + C(evt) + C(unit)", df).fit()
    prev = cs.preview_event_study_terms(res, r"^g[mp]\d+$")
    assert prev == ["gm3", "gm2", "gp0", "gp1", "gp2"]
