"""Columns that look like undeclared protected attributes or proxies (G-10).

The audit tests only the attributes the caller declares. A column that holds a
protected attribute under another name, or a canonical proxy such as a
postcode, is then screened at most as a feature. This module reads every other
column the way :func:`vfairness.evaluation.vfairness_metrics.discovery.
detect_protected_attributes` does (column-name keywords and value patterns),
adds postcode formats recognised from the values, and reports what it finds as
ADVISORY candidates. Nothing here is tested as a protected attribute and
nothing changes any finding; a candidate is a prompt to declare the column, or
to say why it is not one.

What is reported are column names, the kinds of evidence and the names of the
patterns matched, and counts. No cell value is reported, so the result can
leave the engine.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

import pandas as pd

#: Evidence kinds that make a column a candidate. Cardinality, dtype and a
#: naming convention alone describe nearly every low-cardinality text column,
#: so they never make one by themselves.
SUBSTANTIVE_SIGNALS = (
    "name_keyword",
    "proxy_name",
    "binary_value_pattern",
    "value_pattern",
    "postcode_name",
    "postcode_values",
)
_NAME_SIGNALS = ("name_keyword", "proxy_name", "postcode_name")

#: The postcode schemes that are read as a geographic proxy. The generic
#: ``digits`` scheme (a fixed-length code) is not: it could be anything.
_POSTCODE_SCHEMES = ("uk", "ch", "de", "us")

STATEMENT = (
    "These columns look like protected attributes, or like known proxies for one, by "
    "their name or by the pattern of their values, but they were not declared as "
    "protected attributes. They were NOT tested as protected attributes and they change "
    "no finding. Declare a column to have it audited, or record why it is not one. "
    "No cell values are reported."
)


def _undeclared_attribute_candidates(
    df: pd.DataFrame,
    declared: Iterable[Any],
    exclude: Iterable[Any] = (),
    *,
    min_confidence: float = 0.3,
) -> Dict[str, Any]:
    """Advisory candidates among the columns that were not declared.

    Returns ``{"status": "measured", "advisory": True, "statement",
    "method", "columns_read", "candidates": [...]}``. Each candidate is
    ``{"column", "confidence", "category", "signals", "value_patterns",
    "proxy_for", "postcode_scheme", "n_unique", "basis"}``, where ``basis`` is
    ``"name"``, ``"values"`` or ``"name and values"``.
    """
    from vfairness._names import name_token_list
    from vfairness.evaluation.vfairness_metrics.discovery import detect_protected_attributes
    from vfairness.preprocessing.protected_binning import _POSTCODE_NAME_TOKENS, _postcode_scheme

    skip = {str(c) for c in declared} | {str(c) for c in exclude if c is not None}
    columns = [c for c in df.columns if str(c) not in skip]
    frame = df[columns]
    found = {
        c.column: c
        for c in detect_protected_attributes(
            frame,
            min_confidence=min_confidence,
            max_unique_values=max(50, len(frame)),
        )
    }
    candidates: List[Dict[str, Any]] = []
    for col in columns:
        hit = found.get(col)
        signals = list(hit.signals) if hit is not None else []
        scheme = None
        if not pd.api.types.is_numeric_dtype(frame[col]):
            read = _postcode_scheme(str(col), frame[col])
            if read is not None and read[0] in _POSTCODE_SCHEMES:
                scheme = read[0]
                if set(name_token_list(str(col))) & _POSTCODE_NAME_TOKENS:
                    signals.append("postcode_name")
                signals.append("postcode_values")
        substantive = [s for s in signals if s in SUBSTANTIVE_SIGNALS]
        if not substantive:
            continue
        by_name = any(s in _NAME_SIGNALS for s in substantive)
        by_values = any(s not in _NAME_SIGNALS for s in substantive)
        category = hit.category if hit is not None else "proxy_indicators"
        if scheme is not None and category == "unknown":
            category = "proxy_indicators"
        candidates.append(
            {
                "column": str(col),
                "confidence": round(float(hit.confidence), 3) if hit is not None else None,
                "category": category,
                "signals": list(dict.fromkeys(signals)),
                "value_patterns": list(hit.value_patterns) if hit is not None else [],
                "proxy_for": (
                    hit.proxy_for
                    if hit is not None and hit.proxy_for
                    else ("geography (postcode)" if scheme is not None else None)
                ),
                "postcode_scheme": scheme,
                "n_unique": int(frame[col].nunique(dropna=True)),
                "basis": (
                    "name and values" if by_name and by_values else "name" if by_name else "values"
                ),
            }
        )
    candidates.sort(key=lambda c: (-(c["confidence"] or 0.0), c["column"]))
    return {
        "status": "measured",
        "advisory": True,
        "statement": STATEMENT,
        "method": (
            "column-name keywords and value patterns of detect_protected_attributes, "
            "and postcode formats (Swiss, German, US, UK) read from the values"
        ),
        "columns_read": len(columns),
        "candidates": candidates,
    }
