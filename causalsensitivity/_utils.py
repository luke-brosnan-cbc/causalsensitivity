"""Shared helpers used across sensitivity methods."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional
import math


class Result:
    """Base class for printable, dict-convertible result objects.

    Subclasses are dataclasses. ``__repr__`` is overridden to give a clean,
    Stata/R-style printout while keeping full programmatic access to fields.
    """

    _title: str = "Sensitivity result"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def _lines(self) -> list[str]:  # pragma: no cover - overridden
        return [f"{k}: {v}" for k, v in self.to_dict().items()]

    def __repr__(self) -> str:
        body = "\n".join("  " + ln for ln in self._lines())
        bar = "=" * max(len(self._title), 40)
        return f"{self._title}\n{bar}\n{body}"


def _fmt(x: Optional[float], nd: int = 4) -> str:
    if x is None:
        return "NA"
    if isinstance(x, float) and (math.isnan(x)):
        return "NaN"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _extract_from_model(model, treatment: str):
    """Pull (estimate, se, dof, name) for ``treatment`` from a fitted model.

    Supports statsmodels ``RegressionResults`` (the common case) and any object
    exposing ``params``, ``bse`` and ``df_resid`` mappings. Raises a clear error
    otherwise so callers know to pass numbers directly.
    """
    params = getattr(model, "params", None)
    bse = getattr(model, "bse", None)
    dof = getattr(model, "df_resid", None)
    if params is None or bse is None or dof is None:
        raise TypeError(
            "Could not read coefficients from `model`. Pass a fitted statsmodels "
            "result, or supply estimate/se/dof numerically."
        )
    try:
        est = float(params[treatment])
        se = float(bse[treatment])
    except (KeyError, TypeError, IndexError) as exc:
        raise KeyError(
            f"Treatment '{treatment}' not found among model coefficients."
        ) from exc
    return est, se, float(dof), treatment


def t_critical(dof: float, alpha: float) -> float:
    """Two-sided t critical value. Uses scipy if available, else a normal/approx."""
    try:
        from scipy.stats import t as _t

        return float(_t.ppf(1.0 - alpha / 2.0, dof))
    except Exception:
        # Normal approximation with a small-sample correction (Cornish-Fisher-ish).
        from statistics import NormalDist

        z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
        # crude correction toward the t-distribution for small dof
        return z * (1.0 + (z * z + 1.0) / (4.0 * max(dof, 1.0)))
