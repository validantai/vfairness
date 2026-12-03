"""Outcome rates by area deprivation decile, from open deprivation indices (G-44).

Geography is the canonical proxy, and the US redlining data the library used to
fetch was non-commercially licensed and is gone (stage 1). What Europe publishes
openly are area deprivation indices: the English Indices of Deprivation 2025, the
Welsh WIMD 2025 and the Scottish SIMD 2020v2 (Open Government Licence) and the
German GISD (CC BY 4.0). :func:`area_deprivation_screen` joins an area code in the
data to one of them and reads the outcome rate by deprivation decile, with Wilson
intervals, a Cochran-Armitage trend test and the gap between the most and the
least deprived fifth of areas.

What it measures is AREA DISADVANTAGE, NOT HISTORICAL DISCRIMINATION. A gradient
says that people from more deprived areas receive the favourable outcome less (or
more) often in this data. It does not say why: the index is built from income,
employment, education and other area characteristics, some of which may be
legitimate factors for the decision, and an area score says nothing about any one
person in it. No open European dataset of historical redlining was found.

Switzerland returns could-not-check: the Swiss socio-economic position index
(Swiss-SEP) is licensed for research under contract only. A caller who holds a
licence for another index can pass it as ``index=`` with ``index_source=``.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pandas as pd
from scipy import stats

from ...evaluation.vfairness_metrics import _statistics as _stats
from ...evaluation.vfairness_metrics._validation import matches_value, read_binary, value_key
from ...reference_data import _resolve_jurisdiction, deprivation_index

__all__ = ["area_deprivation_screen", "AREA_DEPRIVATION_LABEL"]

#: The label every result of :func:`area_deprivation_screen` carries.
AREA_DEPRIVATION_LABEL = "area disadvantage, not historical discrimination"

_UK_INDICES = (
    ("england_iod2025", re.compile(r"^E01[0-9]{6}$")),
    ("wales_wimd2025", re.compile(r"^W01[0-9]{6}$")),
    ("scotland_simd2020v2", re.compile(r"^S01[0-9]{6}$")),
)
_DE_LEVELS = {
    "gemeinde": ("germany_gisd_gemeinde", 8),
    "municipality": ("germany_gisd_gemeinde", 8),
    "kreis": ("germany_gisd_kreis", 5),
    "district": ("germany_gisd_kreis", 5),
    "postcode": ("germany_gisd_plz_5", 5),
    "plz": ("germany_gisd_plz_5", 5),
    "postal_code": ("germany_gisd_plz_5", 5),
}

_LIMITS = [
    "Area disadvantage, not historical discrimination: the index ranks areas by income, "
    "employment, education and other area characteristics, and a gradient does not say why "
    "outcomes differ.",
    "Ecological: an area's decile describes the area, not any person living in it.",
    "Each index ranks the areas of one nation only; deciles of different indices are not "
    "comparable, so each index is read separately.",
    "The index describes the period it was built for; areas change, and the data may come "
    "from another year.",
    "Some inputs of an index may be legitimate factors for the decision (for example income "
    "in lending); a gradient is a screen to examine, not a finding of unlawful treatment.",
]


def _could_not_check(reason: str, **extra: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "status": "could_not_check",
        "state": "could_not_check",
        "label": AREA_DEPRIVATION_LABEL,
        "reason": reason,
        "indices": [],
        "limits": list(_LIMITS),
        "statement": (
            "No reading by area deprivation was made. This is a could-not-check, not a finding "
            "that outcomes do not differ by area."
        ),
    }
    out.update(extra)
    return out


def _clean_code(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value).strip().upper()
    return text or None


def _coded_outcome(
    series: "pd.Series", favourable_value: Any
) -> Tuple[Optional["pd.Series"], Any, str, Optional[str]]:
    """``(is_favourable, favourable_value, direction_basis, refusal)``.

    A DECLARED VALUE DOES NOT MAKE A SCORE A DECISION (P2 audit, 2026-11-29).
    With ``favourable_value`` given, the outcome was never checked to be
    two-valued: probability scores with ``favourable_value=1`` counted only the
    rows exactly at 1.0 as favourable, and a planted gradient (trend p 2.8e-31
    on the decisions) read "measured, no_gradient_shown". An outcome with more
    than two values is refused, and values are matched by value, so 1, 1.0,
    True and "1" are one outcome.
    """
    present = series.dropna()
    if favourable_value is not None:
        values = {value_key(v) for v in present}
        if len(values) > 2:
            return (
                None,
                favourable_value,
                "declared",
                (
                    f"the outcome holds {len(values)} distinct values; a favourable rate needs a "
                    "two-valued outcome, so probability scores have to be thresholded into "
                    "decisions first"
                ),
            )
        fav = pd.Series(matches_value(present, favourable_value), index=present.index)
        if not fav.any():
            return (
                None,
                favourable_value,
                "declared",
                (f"the favourable value {favourable_value!r} does not occur in the outcome column"),
            )
        return fav, favourable_value, "declared", None
    nums, problem = read_binary(present, "the outcome")
    if problem is None and len(present) >= 1:
        return pd.Series(nums == 1.0, index=present.index), 1, "assumed: 1 is favourable", None
    return (
        None,
        None,
        "not determined",
        (
            "the outcome is not coded 0/1 and no favourable_value was given, so which outcome is "
            "favourable could not be determined"
        ),
    )


def _cochran_armitage(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Two-sided Cochran-Armitage test for a linear trend of a rate over scores."""
    n = [r["n"] for r in rows]
    x = [r["favourable"] for r in rows]
    s = [r["decile"] for r in rows]
    big_n = sum(n)
    big_r = sum(x)
    if big_n == 0 or len(rows) < 2:
        return {
            "statistic": None,
            "pvalue": None,
            "slope": None,
            "reason": "fewer than two deciles hold rows",
        }
    p = big_r / big_n
    t_stat = sum(si * (xi - ni * p) for si, xi, ni in zip(s, x, n))
    sxx = (
        sum(ni * si * si for ni, si in zip(n, s))
        - (sum(ni * si for ni, si in zip(n, s)) ** 2) / big_n
    )
    var = p * (1 - p) * sxx
    if var <= 0:
        reason = (
            "every row has the same outcome"
            if p in (0.0, 1.0)
            else "the rows fall in a single decile"
        )
        return {"statistic": None, "pvalue": None, "slope": None, "reason": reason}
    z = t_stat / math.sqrt(var)
    pval = float(2 * stats.norm.sf(abs(z)))
    return {
        "test": "Cochran-Armitage test for trend (two-sided, scores = decile, 1 = most deprived)",
        "statistic": float(z),
        "pvalue": pval,
        # The least-squares slope of the favourable rate on the decile score: the
        # change in the rate per decile step towards LESS deprived areas.
        "slope": float(t_stat / sxx),
        "reason": None,
    }


def _read_index(
    df: pd.DataFrame,
    codes: "pd.Series",
    fav: "pd.Series",
    index_id: str,
    record: Dict[str, Any],
    deciles: Mapping[str, int],
    *,
    min_rows_per_decile: int,
    confidence_level: float,
) -> Dict[str, Any]:
    most = int(record["most_deprived_decile"])
    mapped = codes.map(lambda c: deciles.get(c) if c is not None else None)
    keep = mapped.notna() & fav.notna()
    frame = pd.DataFrame({"published": mapped[keep].astype(int), "fav": fav[keep].astype(bool)})
    frame["decile"] = frame["published"] if most == 1 else 11 - frame["published"]
    rows: List[Dict[str, Any]] = []
    for d in range(1, 11):
        part = frame[frame["decile"] == d]
        n_d = int(len(part))
        k = int(part["fav"].sum())
        row: Dict[str, Any] = {
            "decile": d,
            "published_decile": d if most == 1 else 11 - d,
            "n": n_d,
            "favourable": k,
            "rate": (k / n_d) if n_d else None,
            "ci": None,
            "below_minimum": n_d < min_rows_per_decile,
        }
        if n_d:
            w = _stats.wilson_score_interval(k, n_d, confidence_level)
            row["ci"] = [float(w.lower_bound), float(w.upper_bound)]
        rows.append(row)
    populated = [r for r in rows if r["n"] > 0]
    usable = [r for r in rows if r["n"] >= min_rows_per_decile]
    trend = _cochran_armitage(populated)
    most_n = sum(r["n"] for r in rows if r["decile"] <= 2)
    most_k = sum(r["favourable"] for r in rows if r["decile"] <= 2)
    least_n = sum(r["n"] for r in rows if r["decile"] >= 9)
    least_k = sum(r["favourable"] for r in rows if r["decile"] >= 9)
    gap: Dict[str, Any] = {
        "definition": "favourable rate in the most deprived 20% of areas (deciles 1-2) minus the least deprived 20% (deciles 9-10)",
        "n_most_deprived": most_n,
        "n_least_deprived": least_n,
        "value": None,
        "ci": None,
        "method": "newcombe_hybrid_score",
    }
    if most_n and least_n:
        nc = _stats.newcombe_difference_ci(most_k, most_n, least_k, least_n, confidence_level)
        gap["value"] = float(nc.point_estimate)
        gap["ci"] = [float(nc.lower_bound), float(nc.upper_bound)]
    out = {
        "index_id": index_id,
        "name": record["name"],
        "area_unit": record["area_unit"],
        "period": record["period"],
        "decile_basis": record["decile_basis"]
        + (
            ""
            if most == 1
            else "; reported here as 11 minus the published decile, so 1 = most deprived"
        ),
        "citation": record["attribution"],
        "licence": record["licence"]["name"],
        "n_rows": int(len(frame)),
        # The rows whose code the index holds, and of those the ones with no
        # outcome: they matched, they were not read.
        "n_rows_area_matched": int(mapped.notna().sum()),
        "n_rows_without_outcome": int((mapped.notna() & fav.isna()).sum()),
        "deciles": rows,
        "deciles_below_minimum": [r["decile"] for r in rows if 0 < r["n"] < min_rows_per_decile],
        "trend": trend,
        "gap": gap,
    }
    if len(usable) < 2:
        out["state"] = "could_not_check"
        out["reason"] = (
            f"fewer than two deciles hold at least {min_rows_per_decile} rows "
            f"({len(usable)} do), so no gradient can be read"
        )
    elif trend.get("pvalue") is None:
        out["state"] = "could_not_check"
        out["reason"] = trend.get("reason")
    else:
        out["state"] = "pending"  # set after the family correction
        out["reason"] = None
    return out


def area_deprivation_screen(
    df: pd.DataFrame,
    area_column: str,
    outcome_column: str,
    *,
    jurisdiction: Any = None,
    area_level: Optional[str] = None,
    index: Optional[Mapping[Any, int]] = None,
    index_source: Optional[Dict[str, Any]] = None,
    most_deprived_decile: Optional[int] = None,
    favourable_value: Any = None,
    min_rows_per_decile: int = 30,
    alpha: float = 0.05,
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """Favourable-outcome rate by area deprivation decile, with a trend test.

    Args:
        df: The data, one row per decision.
        area_column: The column holding an area code: an LSOA 2021 code (E01...,
            W01...) or a Scottish 2011 data zone (S01...) for the UK; an 8-digit
            municipality key, a 5-digit district key or a 5-digit postcode for
            Germany.
        outcome_column: The decision or outcome column.
        jurisdiction: Picks the packaged index (``'uk'``, ``'england'``,
            ``'wales'``, ``'scotland'``, ``'de'``). UK codes are read against the
            index of their own nation, each separately. Switzerland and any
            jurisdiction without a packaged index return could-not-check.
        area_level: For Germany, ``'gemeinde'``, ``'kreis'`` or ``'postcode'``.
            Five-digit codes are district keys or postcodes, which cannot be told
            apart, so they need it; eight-digit codes are municipalities.
        index: A caller's own index instead of a packaged one: area code to
            decile. Needs ``index_source`` (at least ``name`` and ``licence``)
            and ``most_deprived_decile`` (1 or 10).
        favourable_value: The favourable outcome. Without it a 0/1 outcome is
            read with 1 favourable, and the result says this was assumed.
        min_rows_per_decile: Deciles with fewer rows are shown and flagged; at
            least two deciles must reach it for a reading.
        alpha: Significance level of the trend test, after a Holm correction
            over the indices read (one per UK nation present).
        confidence_level: For the Wilson intervals and the gap interval.

    Returns:
        ``status`` ``measured`` or ``could_not_check`` (with ``reason``),
        ``state`` ``gradient_shown`` (the trend test is significant for at least
        one index after correction), ``no_gradient_shown`` or
        ``could_not_check``, ``label`` (always "area disadvantage, not historical
        discrimination"), ``favourable_value``, ``direction_basis``, ``match``
        (``rows_with_area``; ``rows_matched``, whose area code the index holds,
        and ``match_share``; ``rows_unmatched``, whose code it does not;
        ``rows_without_outcome``, matched but with no outcome; ``rows_read``),
        ``indices`` (per index: name, period, citation, licence, ``deciles``
        with n, favourable count, rate and interval, ``trend`` with statistic,
        p-value, adjusted p-value and slope per decile towards less deprived
        areas, ``gap`` most minus least deprived fifth with its interval,
        ``state`` and ``direction``), ``correction``, ``family_size``,
        ``statement`` and ``limits``. ``no_gradient_shown`` is not evidence that
        outcomes do not depend on area.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha!r}")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(
            f"confidence_level must be strictly between 0 and 1, got {confidence_level!r}"
        )
    # `NaN < 1` is False, so a NaN floor passed and every decile failed it: the
    # screen read "fewer than two deciles hold at least nan rows" and echoed the
    # NaN (G2 consolidation, 2026-12-01). ConfigurationError is a ValueError.
    _stats.validate_parameter(
        min_rows_per_decile,
        "min_rows_per_decile",
        low=1.0,
        high=None,
        low_inclusive=True,
        fn="area_deprivation_screen",
    )
    for col in (area_column, outcome_column):
        if col not in df.columns:
            return _could_not_check(f"{col!r} is not a column of the frame")
    fav_present, fav_value, basis, refusal = _coded_outcome(df[outcome_column], favourable_value)
    if refusal is not None or fav_present is None:
        return _could_not_check(str(refusal), direction_basis=basis)
    fav = pd.Series(pd.NA, index=df.index, dtype="object")
    fav.loc[fav_present.index] = fav_present.astype(bool)
    codes = df[area_column].map(_clean_code)
    n_rows = int(codes.notna().sum())
    if n_rows == 0:
        return _could_not_check(f"{area_column!r} holds no area code")

    plan: List[Tuple[str, Dict[str, Any], Mapping[str, int], "pd.Series"]] = []
    juris_key: Optional[str] = None
    if index is not None:
        src = dict(index_source or {})
        if not src.get("name") or not src.get("licence"):
            return _could_not_check(
                "a caller index needs index_source with at least 'name' and 'licence', so the "
                "result can say what it was read against and under which terms"
            )
        if most_deprived_decile not in (1, 10):
            return _could_not_check("a caller index needs most_deprived_decile, 1 or 10")
        cleaned: Dict[str, int] = {}
        for k, v in dict(index).items():
            ck = _clean_code(k)
            if ck is None:
                continue
            # A decile is a whole number: int() truncated 7.95 to 7 and read
            # True as decile 1 (P2 audit, 2026-11-29).
            try:
                if isinstance(v, bool):
                    raise TypeError
                d_float = float(v)
                if not math.isfinite(d_float) or d_float != int(d_float):
                    raise ValueError
                d = int(d_float)
            except (TypeError, ValueError):
                raise ValueError(f"index decile for {k!r} is not a whole number: {v!r}") from None
            if not 1 <= d <= 10:
                raise ValueError(f"index decile for {k!r} is {d}, outside 1 to 10")
            cleaned[ck] = d
        record = {
            "name": str(src["name"]),
            "area_unit": str(src.get("area_unit", "as supplied")),
            "period": str(src.get("period", "not stated")),
            "most_deprived_decile": most_deprived_decile,
            "decile_basis": f"supplied by the caller ({most_deprived_decile} = most deprived)",
            "attribution": str(src.get("attribution") or src["name"]),
            "licence": {"name": str(src["licence"])},
        }
        plan.append(("caller_index", record, cleaned, codes))
    else:
        juris_key, j_reason = _resolve_jurisdiction(jurisdiction)
        if juris_key is None:
            return _could_not_check(f"no deprivation index could be chosen: {j_reason}")
        if juris_key.startswith("uk"):
            wanted = {
                "uk": {"england", "wales", "scotland"},
                "uk-ew": {"england", "wales"},
                "uk-eng": {"england"},
                "uk-wls": {"wales"},
                "uk-sct": {"scotland"},
            }.get(juris_key, set())
            for index_id, pattern in _UK_INDICES:
                if index_id.split("_", 1)[0] not in wanted:
                    continue
                part = codes.where(codes.map(lambda c: bool(c and pattern.match(c))))
                if part.notna().any():
                    rec = deprivation_index(index_id)
                    plan.append((index_id, rec, rec["deciles"], part))
            if not plan:
                return _could_not_check(
                    f"no value of {area_column!r} is an LSOA 2021 code (E01..., W01...) or a "
                    "Scottish 2011 data zone (S01...), the units the UK indices are published for",
                    match={"rows_with_area": n_rows, "rows_matched": 0},
                )
        elif juris_key == "de":
            level = (area_level or "").strip().lower() or None
            digits = codes.dropna().map(lambda c: c if c.isdigit() else None).dropna()
            if level is None:
                lengths = set(digits.map(len))
                if lengths and lengths <= {7, 8}:
                    level = "gemeinde"
                else:
                    return _could_not_check(
                        "five-digit German area codes may be district keys or postcodes, which "
                        "cannot be told apart from the codes; pass area_level='kreis' or "
                        "area_level='postcode' ('gemeinde' for 8-digit municipality keys)"
                    )
            if level not in _DE_LEVELS:
                raise ValueError(
                    f"area_level must be one of {sorted(_DE_LEVELS)}, got {area_level!r}"
                )
            index_id, width = _DE_LEVELS[level]
            padded = codes.map(lambda c: c.zfill(width) if c is not None and c.isdigit() else c)
            rec = deprivation_index(index_id)
            plan.append((index_id, rec, rec["deciles"], padded))
        elif juris_key == "ch":
            return _could_not_check(
                "no deprivation index is packaged for Switzerland: the Swiss socio-economic "
                "position index (Swiss-SEP) is licensed for research under contract only. Pass "
                "index= and index_source= for an index you hold a licence for."
            )
        else:
            return _could_not_check(
                f"no deprivation index is packaged for {juris_key!r} (packaged: England, Wales, "
                "Scotland, Germany). Pass index= and index_source= for an index you hold a "
                "licence for."
            )

    results = []
    matched_total = 0
    read_total = 0
    without_outcome = 0
    for index_id, rec, deciles, part in plan:
        res = _read_index(
            df,
            part,
            fav,
            index_id,
            rec,
            deciles,
            min_rows_per_decile=min_rows_per_decile,
            confidence_level=confidence_level,
        )
        # A row whose code matched but whose outcome is missing is matched, not
        # unmatched (G2 audit, 2026-12-01): half the outcomes missing read 2,500
        # rows "unmatched" though every code was in the index.
        matched_total += res["n_rows_area_matched"]
        read_total += res["n_rows"]
        without_outcome += res["n_rows_without_outcome"]
        results.append(res)

    # Holm over the indices whose trend test ran.
    tested = [r for r in results if r["state"] == "pending"]
    m = len(tested)
    order = sorted(tested, key=lambda r: r["trend"]["pvalue"])
    running = 0.0
    for i, r in enumerate(order):
        adj = min(1.0, (m - i) * r["trend"]["pvalue"])
        running = max(running, adj)
        r["trend"]["adjusted_pvalue"] = running
    for r in results:
        if r["state"] != "pending":
            r["direction"] = None
            continue
        slope = r["trend"]["slope"]
        if r["trend"]["adjusted_pvalue"] < alpha:
            r["state"] = "gradient_shown"
            r["direction"] = (
                "lower_in_more_deprived_areas" if slope > 0 else "higher_in_more_deprived_areas"
            )
        else:
            r["state"] = "no_gradient_shown"
            r["direction"] = None

    states = [r["state"] for r in results]
    if "gradient_shown" in states:
        state = "gradient_shown"
    elif "no_gradient_shown" in states:
        state = "no_gradient_shown"
    else:
        state = "could_not_check"
    shown = [r for r in results if r["state"] == "gradient_shown"]
    if shown:
        parts = []
        for r in shown:
            word = "lower" if r["direction"] == "lower_in_more_deprived_areas" else "higher"
            parts.append(f"{r['name']}: the favourable rate is {word} in more deprived areas")
        statement = (
            "; ".join(parts)
            + ". This is area disadvantage, not historical discrimination: it says outcomes "
            "differ with the deprivation of where people live, not why."
        )
    elif state == "no_gradient_shown":
        statement = (
            "No trend by area deprivation was shown. That is not evidence that outcomes do not "
            "depend on area: the test reads a linear trend only and may lack power."
        )
    else:
        statement = "No index could be read; see each index's reason."
    return {
        "status": "measured" if state != "could_not_check" else "could_not_check",
        "state": state,
        "label": AREA_DEPRIVATION_LABEL,
        "reason": None
        if state != "could_not_check"
        else "; ".join(str(r.get("reason")) for r in results if r.get("reason")),
        "area_column": area_column,
        "outcome_column": outcome_column,
        "jurisdiction": juris_key,
        "favourable_value": fav_value,
        "direction_basis": basis,
        "match": {
            "rows_with_area": n_rows,
            "rows_matched": matched_total,
            "match_share": matched_total / n_rows if n_rows else None,
            "rows_unmatched": n_rows - matched_total,
            "rows_without_outcome": without_outcome,
            "rows_read": read_total,
        },
        "indices": results,
        "correction": "holm",
        "family_size": m,
        "alpha": alpha,
        "confidence_level": confidence_level,
        "min_rows_per_decile": min_rows_per_decile,
        "statement": statement,
        "limits": list(_LIMITS),
    }
