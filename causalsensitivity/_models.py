"""Adapters that normalize fitted-model objects from popular libraries.

Supported out of the box:

* **statsmodels** -- ``RegressionResults`` (OLS/GLM/IV/discrete), incl. results
  fitted with robust or clustered covariance (``.cov_params()`` carries it).
* **linearmodels** -- ``IVResults`` / ``PanelEffectsResults`` (``.params``,
  ``.cov``, ``.rsquared``).
* **pyfixest** -- ``Feols`` (``.coef()``, ``.vcov()`` / ``._vcov``, ``._r2``).
* Anything duck-typing ``params`` + (``cov_params()`` or ``cov``) with a
  ``df_resid`` / ``nobs`` is also handled.

The goal is that a user can pass their *fitted regression* straight into a
sensitivity method instead of copying coefficients by hand. Each adapter exposes
a small, uniform surface via :class:`FittedModel`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence
import numpy as np


@dataclass
class FittedModel:
    """Uniform view over a fitted regression result."""

    names: list            # coefficient names, in order
    coef: np.ndarray       # point estimates aligned with ``names``
    vcov: np.ndarray       # full covariance matrix aligned with ``names``
    dof: Optional[float]   # residual degrees of freedom (None if unknown)
    rsquared: Optional[float]
    nobs: Optional[float]
    source: str            # which library it came from (for messages)

    # -- lookups -----------------------------------------------------------
    def _idx(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError:
            return self._resolve(name)

    def _resolve(self, name: str) -> int:
        """Robustly map a user-supplied name to a coefficient index.

        Resolution order, each requiring a *unique* hit:
        1. exact match (handled by caller);
        2. whitespace/None-stripped exact match (tolerates numpy-str, padding);
        3. case-insensitive exact match;
        4. unique substring match (so ``"D"`` finds ``"C(treat)[T.D]"`` only if
           exactly one coefficient contains it);
        5. otherwise raise with the closest suggestions.
        """
        target = str(name).strip()
        stripped = [str(n).strip() for n in self.names]

        # (2) stripped exact
        hits = [i for i, n in enumerate(stripped) if n == target]
        if len(hits) == 1:
            return hits[0]

        # (3) case-insensitive exact
        low = target.lower()
        ci = [i for i, n in enumerate(stripped) if n.lower() == low]
        if len(ci) == 1:
            return ci[0]

        # (4) unique substring (handy for patsy/pyfixest decorated names)
        sub = [i for i, n in enumerate(stripped) if target in n]
        if len(sub) == 1:
            return sub[0]

        # Build a helpful error.
        import difflib
        close = difflib.get_close_matches(target, stripped, n=5, cutoff=0.4)
        if len(hits) > 1 or len(ci) > 1 or len(sub) > 1:
            ambiguous = ([stripped[i] for i in hits] or
                         [stripped[i] for i in ci] or
                         [stripped[i] for i in sub])
            raise KeyError(
                f"Coefficient '{name}' is ambiguous; it matches several terms: "
                f"{ambiguous}. Pass the exact name. All coefficients: "
                f"{self.names}"
            )
        suggestion = f" Did you mean one of {close}?" if close else ""
        raise KeyError(
            f"Coefficient '{name}' not found among {self.names}.{suggestion}"
        )

    def coef_names(self) -> list:
        """Return the exact coefficient names, in model order.

        Use this when you are unsure how your estimator labelled the terms
        (patsy's ``C(x)[T.level]``, pyfixest's ``i(period, ref=-1)`` expansions,
        numpy-string wrapping, etc.) so you can copy names verbatim.
        """
        return list(self.names)

    def estimate(self, name: str) -> float:
        return float(self.coef[self._idx(name)])

    def se(self, name: str) -> float:
        i = self._idx(name)
        return float(np.sqrt(self.vcov[i, i]))

    def subvector(self, names: Sequence[str]):
        """Return (coef_subvector, covariance_submatrix) for ``names`` in order."""
        idx = [self._idx(n) for n in names]
        b = self.coef[idx]
        V = self.vcov[np.ix_(idx, idx)]
        return b, V


def _as_matrix(x) -> np.ndarray:
    arr = np.asarray(getattr(x, "values", x), dtype=float)
    return arr


def _names_from(obj) -> Optional[list]:
    # pandas Series / DataFrame carry an index we can use for names.
    idx = getattr(obj, "index", None)
    if idx is not None:
        return [str(v) for v in list(idx)]
    return None


def adapt_model(model: Any) -> FittedModel:
    """Best-effort conversion of a fitted-model object to :class:`FittedModel`."""
    # ---- pyfixest Feols -------------------------------------------------
    if model.__class__.__module__.startswith("pyfixest") or (
        hasattr(model, "coef") and callable(getattr(model, "coef"))
        and hasattr(model, "_vcov")
    ):
        coef_s = model.coef()
        names = _names_from(coef_s) or [str(i) for i in range(len(coef_s))]
        coef = _as_matrix(coef_s)
        if callable(getattr(model, "vcov", None)):
            try:
                vcov = _as_matrix(model.vcov())
            except Exception:
                vcov = _as_matrix(model._vcov)
        else:
            vcov = _as_matrix(model._vcov)
        r2 = getattr(model, "_r2", None)
        nobs = getattr(model, "_N", None) or getattr(model, "nobs", None)
        k = len(coef)
        dof = (float(nobs) - k) if nobs is not None else None
        return FittedModel([str(n).strip() for n in names], coef, vcov,
                           dof, _safe_float(r2), _safe_float(nobs), "pyfixest")

    # ---- statsmodels ----------------------------------------------------
    if hasattr(model, "cov_params") and callable(getattr(model, "cov_params")):
        params = model.params
        names = _names_from(params) or [str(i) for i in range(len(params))]
        coef = _as_matrix(params)
        vcov = _as_matrix(model.cov_params())
        dof = _safe_float(getattr(model, "df_resid", None))
        r2 = _safe_float(getattr(model, "rsquared", None))
        nobs = _safe_float(getattr(model, "nobs", None))
        return FittedModel([str(n).strip() for n in names], coef, vcov,
                           dof, r2, nobs, "statsmodels")

    # ---- linearmodels ---------------------------------------------------
    if hasattr(model, "params") and hasattr(model, "cov"):
        params = model.params
        names = _names_from(params) or [str(i) for i in range(len(params))]
        coef = _as_matrix(params)
        vcov = _as_matrix(model.cov)
        nobs = _safe_float(getattr(model, "nobs", None))
        dof = _safe_float(getattr(model, "df_resid", None))
        if dof is None and nobs is not None:
            dof = nobs - len(coef)
        r2 = _safe_float(getattr(model, "rsquared", None))
        return FittedModel([str(n).strip() for n in names], coef, vcov,
                           dof, r2, nobs, "linearmodels")

    raise TypeError(
        "Unrecognized model object. Pass a fitted statsmodels, linearmodels, or "
        "pyfixest result -- or supply the numbers directly."
    )


def _safe_float(x) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def match_event_study_terms(model: FittedModel,
                            terms: Optional[Sequence[str]] = None,
                            pattern: Optional[str] = None,
                            sort_by_event_time: bool = True):
    """Resolve the ordered list of event-study coefficient names.

    Either pass explicit ``terms`` (in event-time order, pre then post,
    excluding the reference period) or a regex ``pattern`` matching them.

    With a ``pattern``, matched names are by default reordered by the integer
    event time embedded in each name (so ``g-3, g-2, g0, g1`` sort correctly even
    if the regression listed them in another order). Conventions handled include
    ``g-3`` / ``gm3`` / ``lead3`` (pre, negative) and ``gp1`` / ``lag1`` (post,
    positive); see :func:`_parse_event_time`. If your names embed *another*
    integer (e.g. pyfixest's ``i(period, ref=-1)`` writes the reference level into
    the label), automatic parsing may pick the wrong number -- in that case pass
    explicit ``pre_terms`` / ``post_terms`` to ``honestdid`` instead, or set
    ``sort_by_event_time=False`` and pre-order the matches yourself. Use
    :func:`preview_event_study_terms` to check the resolved order first.
    """
    if terms is not None:
        return list(terms)
    if pattern is not None:
        import re
        rx = re.compile(pattern)
        matched = [n for n in model.names if rx.search(n)]
        if not matched:
            raise ValueError(
                f"Pattern {pattern!r} matched no coefficients. The model's "
                f"coefficients are: {model.names}"
            )
        if sort_by_event_time:
            def event_key(name: str):
                et = _parse_event_time(name)
                if et is not None:
                    return (0, et)
                return (1, model.names.index(name))

            matched = sorted(matched, key=event_key)
        return matched
    raise ValueError("Provide either `terms` or `pattern` to locate the "
                     "event-study coefficients.")


def _parse_event_time(name: str):
    """Best-effort integer event time from a coefficient name.

    Handles the common naming conventions:

    * explicit signs in the number:        ``g-3``, ``lead_-2``, ``tau[2]``
    * ``m``/``p`` (minus/plus) prefixes:    ``gm3`` -> -3, ``gp1`` -> +1
    * ``lead``/``lag`` words:               ``lead3`` -> -3, ``lag2`` -> +2
      (a *lead* of the treatment dummy is a pre-period, hence negative)

    Returns ``None`` if no event time can be parsed (caller falls back to model
    order).
    """
    import re
    s = str(name).strip()

    # lead/lag words take precedence (and define the sign).
    mlead = re.search(r"lead[_\-]?(\d+)", s, re.IGNORECASE)
    if mlead:
        return -int(mlead.group(1))
    mlag = re.search(r"lag[_\-]?(\d+)", s, re.IGNORECASE)
    if mlag:
        return int(mlag.group(1))

    # An explicit signed integer (e.g. 'g-3', 'tau_-1', 'k=+2'). A leading minus
    # or plus directly attached to the digits denotes the sign, even when it
    # follows a letter/underscore as in event-study labels.
    msign = re.search(r"([+-]\d+)", s)
    if msign:
        return int(msign.group(1))

    # m/p sign-prefix immediately before the digits: 'gm3' -> -3, 'gp0' -> 0,
    # 'g_m3' -> -3. The prefix may follow letters/underscore (as in 'gm3').
    mp = re.search(r"([mp])(\d+)\b", s, re.IGNORECASE)
    if mp:
        sign = -1 if mp.group(1).lower() == "m" else 1
        return sign * int(mp.group(2))

    # Plain trailing/標準 integer (unsigned): 'g3', 't3', 'period3' -> 3.
    mnum = re.search(r"(\d+)", s)
    if mnum:
        return int(mnum.group(1))
    return None


def coef_names(model) -> list:
    """Public helper: list the exact coefficient names of a fitted model.

    Works for statsmodels, linearmodels, and pyfixest results::

        import causalsensitivity as cs
        cs.coef_names(res)   # -> ['Intercept', 'gm3', 'gm2', 'gp0', ...]

    Copy names from here verbatim when calling ``oster``, ``aet``, ``cinelli``,
    or ``honestdid`` so decorated names (patsy ``C(x)[T.level]``, pyfixest
    interaction expansions, numpy-string wrapping) never trip you up.
    """
    return adapt_model(model).coef_names()


def preview_event_study_terms(model, pattern: str,
                              sort_by_event_time: bool = True) -> list:
    """Show which coefficients a ``pattern`` would select, in resolved order.

    Lets you sanity-check the regex before passing it to ``honestdid``::

        cs.preview_event_study_terms(res, r"^g[mp]\\d+$")
    """
    fm = adapt_model(model)
    return match_event_study_terms(fm, pattern=pattern,
                                   sort_by_event_time=sort_by_event_time)
