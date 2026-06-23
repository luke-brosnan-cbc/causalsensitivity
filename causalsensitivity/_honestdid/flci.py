"""Fixed-length confidence intervals (FLCI) for the smoothness restriction.

For Delta^{SD}(M) the identified set is convex and centrosymmetric, so an FLCI
built from an affine estimator ``l' betahat_post - w' betahat_pre`` attains
near-optimal length (Rambachan & Roth 2023, Prop. 4.1; Armstrong & Kolesar 2018).

Worst-case bias in closed form
------------------------------
The estimator's bias as a function of the trend deviation delta is ``c' delta``
with ``c = (-w, l)`` over (pre, post). Over Delta^{SD}(M) -- the set where every
second difference is bounded by M in absolute value -- the worst-case
``max_{delta in Delta} |c' delta|`` is linear in M:

    maxbias(w) = M * || z(w) ||_1 ,

where ``z(w)`` expresses ``c`` in the basis dual to the second-difference
operator (i.e. the representation of the linear functional ``c' delta`` in terms
of the free second differences, after pinning down the level and slope that are
*not* constrained by Delta^{SD}). Concretely we solve, for the augmented period
vector including the normalized reference period, the linear system that writes
``c' delta`` as ``sum_j z_j * (second difference)_j`` and read off ``||z||_1``.
If ``c`` has any component along the unconstrained level/slope directions the
worst-case bias is infinite, which the optimizer avoids by construction.

Given ``w``, the half-length is ``sd * cv(maxbias/sd, alpha)`` where ``sd`` is
the estimator's standard deviation and ``cv`` is the 1-alpha quantile of a folded
normal. We minimise over ``w`` (a smooth, low-dimensional problem).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, brentq
from scipy.stats import norm


def _folded_normal_quantile(bias_sd_ratio: float, alpha: float) -> float:
    """1-alpha quantile of |N(mu, 1)| where mu = |bias_sd_ratio|."""
    mu = abs(bias_sd_ratio)

    def cdf(q):
        return norm.cdf(q - mu) - norm.cdf(-q - mu) - (1.0 - alpha)

    hi = mu + 10.0
    while cdf(hi) < 0:
        hi += 10.0
    return brentq(cdf, 0.0, hi, xtol=1e-10)


def _second_difference_basis(num_pre: int, num_post: int):
    """Return the second-difference operator D (rows) on the augmented vector,
    plus the index of the reference period, all on the full (pre, ref, post)
    sequence of length num_pre+num_post+1.
    """
    total = num_pre + num_post + 1
    rows = []
    for t in range(1, total - 1):
        row = np.zeros(total)
        row[t - 1] = 1.0
        row[t] = -2.0
        row[t + 1] = 1.0
        rows.append(row)
    D = np.array(rows) if rows else np.zeros((0, total))
    return D, num_pre, total


def _max_bias_l1(c_full, D, ref_idx, total, m):
    """Worst-case |c' delta| over |D delta|_inf <= M, with delta[ref]=0.

    We express c_full' delta = z' (D delta) for some z whenever c_full lies in
    the row space of D (after pinning the reference level and the overall slope,
    which are the two directions D cannot see). Then the max over the box
    |D delta|_inf <= M of |z' (D delta)| is M * ||z||_1. If c_full is not in the
    row space of D, the bias is unbounded -> return inf.
    """
    # Solve D' z = c_full in least squares; check residual.
    # delta has the reference component fixed at 0, so drop that column.
    keep = [i for i in range(total) if i != ref_idx]
    Dk = D[:, keep]
    ck = c_full  # already length len(keep)
    # We need z such that Dk' z = ck. Solve least squares.
    z, residuals, rank, _ = np.linalg.lstsq(Dk.T, ck, rcond=None)
    resid = Dk.T @ z - ck
    if np.linalg.norm(resid) > 1e-6:
        return np.inf
    return m * np.sum(np.abs(z))


def flci(betahat, sigma, num_pre, num_post, m, l_vec=None, alpha=0.05):
    """Optimal FLCI for ``l' tau_post`` under Delta^{SD}(M).

    Returns dict: ``point``, ``half_length``, ``ci_lb``, ``ci_ub``, ``weights_pre``.
    """
    betahat = np.asarray(betahat, float)
    sigma = np.asarray(sigma, float)
    if l_vec is None:
        l_vec = np.zeros(num_post)
        l_vec[0] = 1.0
    l_vec = np.asarray(l_vec, float)

    D, ref_idx, total = _second_difference_basis(num_pre, num_post)

    # Event-time positions on the augmented (pre, ref, post) axis. The reference
    # period sits at event time -1 (index num_pre). We use integer event times.
    times_full = np.arange(total) - num_pre  # ..., -1(ref)=0-offset handled below
    # Make the reference period event time = -1 explicitly:
    # positions: pre are -num_pre..-1? Standard: pre times -k..-1, ref -1? Simplify
    # by using consecutive integers; only level+slope matter, any affine reparam
    # leaves the constraints' span unchanged.
    keep = [i for i in range(total) if i != ref_idx]
    t_keep = times_full[keep].astype(float)

    # For the estimator c=(-w, l) to have finite worst-case bias under SD(M), the
    # functional c' delta must vanish on the level (all-ones) and slope (times)
    # directions, which the second-difference operator cannot bound. That gives:
    #   sum(c) = 0   and   sum(c * t) = 0.
    # c over kept periods = concat(-w, l). Split times into pre/post halves.
    t_pre = t_keep[:num_pre]
    t_post = t_keep[num_pre:]
    # Constraints on w:  -sum(w) + sum(l) = 0  ->  sum(w) = sum(l)
    #                    -sum(w*t_pre) + sum(l*t_post) = 0 -> w·t_pre = l·t_post
    A_eq = np.vstack([np.ones(num_pre), t_pre]) if num_pre > 0 else np.zeros((2, 0))
    b_eq = np.array([l_vec.sum(), l_vec @ t_post])

    def half_length(w):
        c = np.concatenate([-w, l_vec])
        var = c @ sigma @ c
        sd = np.sqrt(max(var, 1e-18))
        b = _max_bias_l1(c, D, ref_idx, total, m)
        if not np.isfinite(b):
            return np.inf
        q = _folded_normal_quantile(b / sd, alpha)
        return sd * q

    if num_pre >= 2:
        # Parameterize w = w_particular + N @ free, where N spans null(A_eq).
        w_part, *_ = np.linalg.lstsq(A_eq, b_eq, rcond=None)
        # Null space of A_eq (2 x num_pre).
        u, s_, vt = np.linalg.svd(A_eq)
        rank = int((s_ > 1e-10).sum())
        N = vt[rank:].T  # num_pre x (num_pre-rank)
        ndim = N.shape[1]

        def obj(free):
            return half_length(w_part + N @ free)

        if ndim > 0:
            best = None
            for seed_vec in (np.zeros(ndim), np.ones(ndim), -np.ones(ndim)):
                res = minimize(obj, seed_vec, method="Nelder-Mead",
                               options={"xatol": 1e-9, "fatol": 1e-11,
                                        "maxiter": 5000})
                if best is None or res.fun < best.fun:
                    best = res
            w_opt = w_part + N @ best.x
            hl = obj(best.x)
        else:
            w_opt = w_part
            hl = half_length(w_opt)
    elif num_pre == 1:
        # Only the level constraint can be satisfied; slope unconstrained means
        # bias is generally unbounded unless l targets a single adjacent period.
        w_opt = np.array([l_vec.sum()])
        hl = half_length(w_opt)
    else:
        w_opt = np.zeros(0)
        hl = half_length(w_opt)

    point = float(l_vec @ betahat[num_pre:] - w_opt @ betahat[:num_pre])
    return {
        "point": point,
        "half_length": float(hl),
        "ci_lb": float(point - hl),
        "ci_ub": float(point + hl),
        "weights_pre": w_opt,
    }
