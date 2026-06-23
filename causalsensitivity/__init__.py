"""causalsensitivity: a unified toolkit for sensitivity analysis in causal inference.

Economists and applied researchers routinely estimate a causal effect and then
re-run a battery of robustness checks drawn from different papers, each with its
own R or Stata package, its own conventions, and its own quirks. ``causalsensitivity``
centralizes the most widely used omitted-variable / unobserved-confounding
sensitivity analyses behind one consistent interface, the ``cs`` namespace::

    import causalsensitivity as cs

    cs.rosenbaum(...)    # Rosenbaum bounds for matched/paired designs
    cs.oster(...)        # Oster (2019) delta* and bias-adjusted beta*
    cs.aet(...)          # Altonji-Elder-Taber selection ratio
    cs.cinelli(...)      # Cinelli & Hazlett (2020) robustness values
    cs.partial_r2(...)   # partial R-squared sensitivity / contour data
    cs.evalue(...)       # VanderWeele & Ding (2017) E-values
    cs.honestdid(...)    # Rambachan & Roth (2023) HonestDiD sensitivity

Every function returns a small, printable result object so that results can be
both read interactively and pulled apart programmatically.

References are listed in each submodule's docstring.
"""

from __future__ import annotations

from ._version import __version__
from .rosenbaum import rosenbaum
from .oster import oster
from .aet import aet
from .cinelli import cinelli
from .partial_r2 import partial_r2
from .evalue import evalue
from .honestdid import honestdid, honestdid_simple
from ._models import coef_names, preview_event_study_terms
from . import plotting

__all__ = [
    "__version__",
    "rosenbaum",
    "oster",
    "aet",
    "cinelli",
    "partial_r2",
    "evalue",
    "honestdid",
    "honestdid_simple",
    "coef_names",
    "preview_event_study_terms",
    "plotting",
]
