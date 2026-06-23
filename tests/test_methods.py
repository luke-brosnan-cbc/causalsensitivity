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
def test_honestdid_mbar_zero_is_baseline():
    h = cs.honestdid(beta_post=0.0423, se_post=0.0083,
                     pre_period_coefs=[-0.0063, 0.002],
                     grid=[0.0])
    p, lo, hi, z0 = h.rows[0]
    # at Mbar=0 the interval is just beta +/- z*se
    assert lo == pytest.approx(0.0423 - 1.959963984540054 * 0.0083, abs=1e-6)


def test_honestdid_breakdown_monotone():
    h = cs.honestdid(beta_post=0.05, se_post=0.02,
                     max_pre_violation=0.04, grid_max=3.0, grid_step=0.5)
    # once it includes zero it should keep including zero
    seen_zero = False
    for _, _, _, z0 in h.rows:
        if z0:
            seen_zero = True
        if seen_zero:
            assert z0


def test_honestdid_requires_pre_info():
    with pytest.raises(ValueError):
        cs.honestdid(beta_post=0.05, se_post=0.02)
