"""Encodings that bring high-cardinality columns into the proxy screen (G-10).

A nominal column with thousands of levels (a surname, a street, an
alphanumeric code) cannot enter a contingency table: Cramér's V on a sparse
table is inflated, so the proxy screen used to skip such columns and report
them as unassessed. Two encodings replace the skip:

* a postcode-like column is rolled up by prefix to a real geographic unit
  (:func:`vfairness.preprocessing.protected_binning._postcode_rollup_for_screen`),
  and the rolled-up column is measured like any other nominal column;
* any other high-cardinality column gets out-of-fold target encoding of the
  protected attribute: each held-out row is scored with the attribute's
  distribution among the training-fold rows that share its value, smoothed
  toward the training-fold prior and read as its departure from that prior.
  How well those scores separate the
  attribute's classes is read as a cross-validated ROC AUC (macro one-vs-rest
  for more than two classes) and tested against a label-permutation null that
  repeats the whole cross-fitting on shuffled labels (the exact test of Ojala
  and Garriga 2010), so a column with no signal stays quiet whatever its
  cardinality. A value seen only once is scored with the prior, which is why a
  pure identifier reads as no association rather than a perfect one.

The values never leave this module: what is returned are scores, counts and
the AUC, never a level or its encoding.

References:
    Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality
    categorical attributes in classification and prediction problems.
    SIGKDD Explorations 3(1), 27-32.

    Ojala, M. and Garriga, G. C. (2010). Permutation tests for studying
    classifier performance. Journal of Machine Learning Research 11,
    1833-1863.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

#: Name of the estimator a target-encoded pair carries.
OOF_TARGET_ENCODING_AUC = "oof_target_encoding_auc"

#: Additive smoothing toward the training-fold prior, in pseudo-rows.
TARGET_ENCODING_SMOOTHING = 1.0

#: Exceedances after which the sequential permutation test stops (Besag and
#: Clifford 1991), as in ``vfairness._association``.
_STOP_AFTER = 10


def _complete_rows(
    frame: pd.DataFrame, *, drop_missing: bool = True
) -> Tuple[pd.DataFrame, int, Dict[str, int]]:
    """The rows of ``frame`` whose numeric cells are all finite, the shared input
    reader of the proxy functions.

    Returns ``(rows, n_infinite_rows, infinite_by_column)``: the rows kept, how
    many were left out for holding an infinity, and per column how many of its
    cells did (only columns with at least one). With ``drop_missing`` (the
    default) a row with an empty cell is left out as well, uncounted, as
    ``dropna`` does. An infinite cell is no more a value than an empty one: the
    proxy screen counted it as a row (G2 audit), and linear_proxy_use read it
    into every covariance and came back "measured" beside a NaN association
    (G2-R2 re-audit, 2026-12-01). One rule for every proxy function that reads
    these columns, so none of them counts rows differently.
    """
    infinite = np.zeros(len(frame), dtype=bool)
    by_column: Dict[str, int] = {}
    for i in range(frame.shape[1]):
        inf = _infinite_cells(frame.iloc[:, i])
        if bool(inf.any()):
            by_column[str(frame.columns[i])] = int(inf.sum())
            infinite |= inf
    rows = frame[~infinite]
    if drop_missing:
        rows = rows.dropna()
    return rows, int(infinite.sum()), by_column


def _infinite_cells(series: pd.Series) -> np.ndarray:
    """Which cells of a column hold an infinity: in a numeric column, or as a
    float in an object column (a JSON column, a column of mixed values)."""
    if pd.api.types.is_bool_dtype(series):
        return np.zeros(len(series), dtype=bool)
    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce").astype(float).to_numpy()
        return np.isinf(np.where(np.isnan(values), 0.0, values))
    if series.dtype != object:
        return np.zeros(len(series), dtype=bool)
    return np.array(
        [isinstance(v, (float, np.floating)) and bool(np.isinf(v)) for v in series], dtype=bool
    )


def _attribute_values(series: pd.Series) -> Tuple[pd.Series, int]:
    """A protected attribute with its non-finite values read as missing, and their count.

    G2-R3 re-audit (2026-12-01): the shared reader covered the model inputs
    only, so an attribute value of inf became a group 'inf' and was chosen as
    the advantaged group of a decomposition, counted nowhere. An infinite
    attribute value is no group and no level, on a numeric column or a float
    held in an object column; the callers leave those rows out with the empty
    ones and count them.
    """
    bad = _infinite_cells(series)
    if not bad.any():
        return series, 0
    return series.mask(pd.Series(bad, index=series.index)), int(bad.sum())


#: The least share of a text column's present values (absence markers aside)
#: that must read as finite numbers, in ONE format, for
#: :func:`_numbers_held_as_text` to read the column as numbers.
MIN_NUMERIC_TEXT_SHARE = 0.95

#: The share of present values reading as numbers at which a text column is
#: taken to hold numbers at all: past it, a column that cannot be read in one
#: format is refused, not handed to the categorical encodings.
LOOKS_NUMERIC_SHARE = 0.5

#: Spellings that mean "no value" in a column of numbers held as text. In a
#: column of group labels 'NA' can be a region, but in a column of amounts
#: none of these is an amount.
NUMBER_ABSENCE_MARKERS = frozenset(
    {
        "",
        "none",
        "nan",
        "<na>",
        "nat",
        "null",
        "nil",
        "na",
        "n/a",
        "n.a.",
        "n.a",
        "#n/a",
        "unknown",
        "unk",
        "missing",
        "not available",
        "not known",
        "not stated",
        "nk",
        "n.k.",
        "k.a.",
        "keine angabe",
        "withheld",
        "refused",
        "declined",
        "prefer not to say",
        "-",
        "--",
        "?",
        ".",
        "\u2013",
        "\u2014",
    }
)

#: Units written before or after an amount. A currency symbol is recognised by
#: its Unicode category; these are the written-out ones.
_UNIT_WORDS = frozenset(
    {
        "chf",
        "fr",
        "fr.",
        "sfr",
        "sfr.",
        "usd",
        "eur",
        "gbp",
        "jpy",
        "cad",
        "aud",
        "nzd",
        "sek",
        "nok",
        "dkk",
        "pln",
        "czk",
        "huf",
        "inr",
        "cny",
        "rmb",
        "hkd",
        "sgd",
        "zar",
        "brl",
        "mxn",
        "try",
        "rub",
        "krw",
        "rs",
        "rs.",
        "kr",
        "kr.",
        "r$",
        "us$",
        "c$",
        "a$",
        "hk$",
        "s$",
        "nz$",
        "%",
    }
)

#: Magnitude suffixes ("52.3k", "1.2 Mio"): read as the multiplier they name.
_MAGNITUDES = {
    "k": 1e3,
    "K": 1e3,
    "M": 1e6,
    "Mio": 1e6,
    "Mio.": 1e6,
    "mn": 1e6,
    "Mn": 1e6,
    "bn": 1e9,
    "Bn": 1e9,
    "Mrd": 1e9,
    "Mrd.": 1e9,
}

#: Characters that separate digit groups (thousands) or decimals.
_SEPARATORS = ".,'\u2019 \u00a0\u202f"

#: Name tokens that mark a digit column as codes rather than amounts.
_CODE_NAME_TOKENS = frozenset(
    {
        "code",
        "codes",
        "id",
        "ids",
        "number",
        "nr",
        "ref",
        "isco",
        "isic",
        "naics",
        "nace",
        "sic",
        "soc",
        "fips",
        "geoid",
        "tract",
        "dept",
        "department",
        "occupation",
        "industry",
    }
)


def _is_unit(token: str) -> bool:
    import unicodedata

    if token.lower() in _UNIT_WORDS:
        return True
    return len(token) >= 1 and all(unicodedata.category(ch) == "Sc" for ch in token)


def _split_amount(text: str) -> Optional[Tuple[bool, str, Optional[str], float]]:
    """``(negative, digits with separators, unit, multiplier)`` of one written
    amount, or None when the text is not one amount."""
    s = text.strip().replace("\u2212", "-")
    negative = False
    if len(s) > 2 and s[0] == "(" and s[-1] == ")":
        negative, s = True, s[1:-1].strip()
    # The numeric core runs from the first digit (or a separator just before
    # one, as in ".5") to the last digit, with an exponent when there is one.
    first = next((i for i, ch in enumerate(s) if ch.isdigit()), None)
    if first is None:
        return None
    if first > 0 and s[first - 1] in ".,":
        first -= 1
    last = max(i for i, ch in enumerate(s) if ch.isdigit())
    core = s[first : last + 1]
    prefix, suffix = s[:first].strip(), s[last + 1 :].strip()
    if any(not (ch.isdigit() or ch in _SEPARATORS or ch in "eE+-") for ch in core):
        return None
    # The sign sits at the outer edge of the prefix or next to the number.
    for edge in ("-", "+"):
        if prefix.startswith(edge) or prefix.endswith(edge):
            negative = negative or edge == "-"
            prefix = (prefix[1:] if prefix.startswith(edge) else prefix[:-1]).strip()
            break
    if prefix.startswith(("-", "+")) or prefix.endswith(("-", "+")):
        return None
    units: List[str] = []
    multiplier = 1.0
    if prefix:
        if not _is_unit(prefix):
            return None
        units.append(prefix.lower())
    if suffix:
        if _is_unit(suffix):
            units.append(suffix.lower())
        elif suffix in _MAGNITUDES:
            multiplier = _MAGNITUDES[suffix]
        else:
            # A magnitude and a unit together ("52k CHF", "1.2 Mio EUR").
            head, _, tail = suffix.partition(" ")
            if not (head in _MAGNITUDES and tail and _is_unit(tail.strip())):
                return None
            multiplier = _MAGNITUDES[head]
            units.append(tail.strip().lower())
    if len(units) > 1:
        return None
    return negative, core, (units[0] if units else None), multiplier


def _read_core(core: str, decimal_mark: str) -> Optional[Tuple[float, Optional[str], int]]:
    """``(value, group separator used or None, digits after the decimal mark)``
    of a digit string read with ``decimal_mark``, or None when it does not
    read that way.

    Digit groups are strict: a first group of one to three digits and every
    later group of exactly three (or the Indian grouping, groups of two before
    the last three, with a comma). An exponent is read only on a plain number.
    """
    import re

    m = re.fullmatch(r"(\d+(?:[.,]\d*)?|[.,]\d+)[eE]([+-]?\d+)", core)
    if m is not None:
        mant = m.group(1)
        if decimal_mark == "," and "." in mant or decimal_mark == "." and "," in mant:
            return None
        try:
            value = float(mant.replace(",", ".") + "e" + m.group(2))
        except ValueError:
            return None
        return value, None, -1
    if decimal_mark in core:
        whole, _, frac = core.rpartition(decimal_mark)
        if not frac.isdigit() or any(not ch.isdigit() for ch in frac):
            return None
    else:
        whole, frac = core, ""
    if whole == "":
        whole = "0"
    groups_used = {ch for ch in whole if not ch.isdigit()}
    if len(groups_used) > 1 or decimal_mark in groups_used:
        return None
    group = next(iter(groups_used), None)
    if group is not None:
        parts = whole.split(group)
        western = (
            1 <= len(parts[0]) <= 3 and parts[0][0] != "0" and all(len(p) == 3 for p in parts[1:])
        )
        indian = (
            group == ","
            and len(parts) >= 3
            and 1 <= len(parts[0]) <= 2
            and parts[0][0] != "0"
            and all(len(p) == 2 for p in parts[1:-1])
            and len(parts[-1]) == 3
        )
        if not (western or indian) or not all(p.isdigit() for p in parts):
            return None
        whole = "".join(parts)
    if not whole.isdigit():
        return None
    value = float(whole + ("." + frac if frac else ""))
    return value, group, len(frac)


class _TextNumbers:
    """What :func:`_numbers_held_as_text` read: numbers, or why it would not."""

    def __init__(
        self,
        numbers: Optional[pd.Series],
        n_absent: int,
        n_unreadable: int,
        reason: Optional[str],
        basis: str,
    ) -> None:
        self.numbers = numbers
        self.n_absent = n_absent
        self.n_unreadable = n_unreadable
        self.reason = reason
        self.basis = basis

    def summary(self) -> Dict[str, Any]:
        return {
            "format": self.basis,
            "absence_markers_read_as_missing": self.n_absent,
            "values_not_read_as_numbers": self.n_unreadable,
        }


#: Interquartile range over the central 90% range at or above which a digit
#: column is spread as evenly as a code range: 0.56 for a uniform range, 0.41
#: for a normal amount, lower for a skewed one.
FLAT_SPREAD_RATIO = 0.5


def _code_like_values(values: np.ndarray) -> bool:
    """Are these integers distributed like codes rather than like amounts?

    Codes are handed out in blocks (an occupation group, a postal region) or
    fill a range evenly (department or store numbers); amounts pile up around a
    typical value. So a code column has gaps in its central range that no
    amount has (at least a tenth of the range, and twenty times the typical
    spacing of its values), or spreads as flat as a uniform range
    (:data:`FLAT_SPREAD_RATIO`). Reading an amount as codes coarsens it (it is
    rolled up by prefix); reading codes as an amount can read a perfect proxy as
    none, so the doubt goes to codes.
    """
    if values.size < 20:
        return False
    lo, q25, q75, hi = np.quantile(values, [0.05, 0.25, 0.75, 0.95])
    if not hi > lo:
        return False
    if (q75 - q25) / (hi - lo) >= FLAT_SPREAD_RATIO:
        return True
    u = np.unique(values[(values >= lo) & (values <= hi)])
    if u.size < 10:
        return False
    gaps = np.diff(u)
    return bool(gaps.max() >= 0.1 * (hi - lo) and gaps.max() >= 20 * float(np.median(gaps)))


def _numbers_held_as_text(name: str, series: pd.Series) -> Optional[_TextNumbers]:
    """Read a text column that holds numbers, by an explicit rule.

    Returns None when the column does not hold numbers (categories, or codes
    written with digits); a :class:`_TextNumbers` with ``numbers`` set when it
    was read; and one with ``numbers`` None and a ``reason`` when the column
    holds numbers that cannot be read safely, which the caller must report as
    not testable rather than hand to a categorical encoding.

    G2-R2 re-audit (2026-12-01): an income held as two-decimal text was a
    category to every reader that goes by dtype, and a 0.56 proxy read clean.
    G2-R3 re-audit (2026-12-01): the fix read only text that parses as a plain
    number, so "$20.53", "20,53" and 2-decimal text with 8% "unknown" went back
    to the encoding and read clean; and a 5-digit salary was taken for a
    postcode because its values were five digits. The rule, value by value:

    * an absence marker (:data:`NUMBER_ABSENCE_MARKERS`) is missing, counted;
    * an amount is an optional sign or accounting parentheses, an optional unit
      (a currency symbol, a currency code, '%') before or after, digits with
      separators, and an optional magnitude ('k', 'Mio', 'bn');
    * the decimal mark is decided for the column: ',' or '.', each with strict
      digit groups of three (or the Indian grouping) in the other separators.
      The column is read when one decimal mark reads
      :data:`MIN_NUMERIC_TEXT_SHARE` of its present values with one unit at
      most, or both read it to the same numbers up to a constant factor. When
      both read it differently it is ambiguous, unless one reading is the
      written form of grouped thousands (every value with the mark has exactly
      three digits after it, values without it exist, and grouping reads the
      whole column consistently).

    A digit column is codes, not numbers, when it looks like codes: a value
    with a leading zero, a name that says code or postcode, a national
    postcode format, or values of one width that sit in blocks with wide gaps
    between them or spread as flat as a code range. A 5-digit salary is none of
    those.
    """
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return None
    present_at = np.flatnonzero(series.notna().to_numpy())
    if present_at.size == 0:
        return None
    text = pd.Series([str(v).strip() for v in series.iloc[present_at]], dtype=object)
    absent = text.str.lower().isin(NUMBER_ABSENCE_MARKERS).to_numpy()
    n_absent = int(absent.sum())
    values = text[~absent].tolist()
    value_at = present_at[~absent]
    if not values:
        return None
    split = [_split_amount(v) for v in values]

    readings: Dict[str, Tuple[np.ndarray, np.ndarray, set, np.ndarray]] = {}
    for mark in (".", ","):
        vals = np.full(len(split), np.nan)
        frac_len = np.full(len(split), -2)
        groups: set = set()
        for i, p in enumerate(split):
            if p is None:
                continue
            read = _read_core(p[1], mark)
            if read is None:
                continue
            value, group, n_frac = read
            vals[i] = (-value if p[0] else value) * p[3]
            frac_len[i] = n_frac
            if group is not None:
                groups.add(group)
        ok = np.isfinite(vals)
        readings[mark] = (vals, ok, groups, frac_len)
    # A column of words, dates or alphanumeric codes is not numbers at all.
    union = float((readings["."][1] | readings[","][1]).mean())
    if union < LOOKS_NUMERIC_SHARE:
        return None

    def refuse(reason: str) -> _TextNumbers:
        n_bad = int((~(readings["."][1] | readings[","][1])).sum())
        return _TextNumbers(None, n_absent, n_bad, reason, "not read")

    units = sorted({p[2] for p in split if p is not None and p[2] is not None})
    if len(units) > 1:
        return refuse(
            f"the values carry {len(units)} different units ({', '.join(units[:5])}), so they "
            "are not amounts on one scale"
        )

    def usable(mark: str) -> bool:
        _vals, ok, groups, _f = readings[mark]
        return float(ok.mean()) >= MIN_NUMERIC_TEXT_SHARE and len(groups) <= 1

    def grouped_thousands_misread(mark: str) -> bool:
        # Reading `mark` as a decimal mark where it is the thousands
        # separator: every value holding it has exactly three digits after it,
        # some values hold none, and the other reading groups consistently.
        vals, ok, _g, frac = readings[mark]
        with_mark = frac[ok] > 0
        return bool(with_mark.any() and (~with_mark).any() and (frac[ok][with_mark] == 3).all())

    candidates = [m for m in (".", ",") if usable(m)]
    either_way = ""
    if len(candidates) == 2:
        a, b = readings["."], readings[","]
        both = a[1] & b[1]
        ratio = a[0][both] / np.where(b[0][both] == 0, np.nan, b[0][both])
        ratio = ratio[np.isfinite(ratio)]
        same_zero = np.array_equal(a[0][both] == 0, b[0][both] == 0)
        proportional = (
            same_zero
            and ratio.size > 0
            and bool(np.allclose(ratio, ratio[0], rtol=1e-9, atol=0.0))
            and bool(ratio[0] > 0)
        )
        if proportional and (readings["."][2] or readings[","][2]):
            # "52.341" is 52.341 or 52341: the same reading up to a factor,
            # which no association, correlation or AUC depends on.
            either_way = (
                "; the separator reads as a decimal mark or as a thousands separator to "
                "the same numbers up to a constant factor"
            )
        if not proportional:
            misread = [m for m in (".", ",") if grouped_thousands_misread(m)]
            if len(misread) == 1:
                candidates = [m for m in candidates if m not in misread]
            else:
                best = max((float(readings[m][1].mean()), m) for m in readings)
                return refuse(
                    "the decimal mark cannot be told from the thousands separator: '.' and ',' "
                    f"read the values to different numbers ({best[0]:.0%} read either way)"
                )
    if not candidates:
        best_share = max(float(readings[m][1].mean()) for m in readings)
        return refuse(
            f"only {best_share:.0%} of the {len(values)} present values read as numbers in one "
            f"format ({union:.0%} in either), below the {MIN_NUMERIC_TEXT_SHARE:.0%} a numeric "
            "reading needs; the rest are neither numbers nor a known absence marker"
        )
    mark = candidates[0]
    vals, ok, groups, frac = readings[mark]
    # Codes are judged on the values that read: a ZIP column with a few stray
    # words is still a ZIP column.
    read_split = [p for p, good in zip(split, ok) if good and p is not None]
    plain_digits = bool(
        read_split
        and not groups
        and units == []
        and (frac[ok] == 0).all()
        and all(p[3] == 1.0 and p[1].isdigit() for p in read_split)
    )
    if plain_digits:
        if any(len(p[1]) > 1 and p[1][0] == "0" for p in read_split):
            return None
        from vfairness.preprocessing.protected_binning import (
            _POSTCODE_NAME_TOKENS,
            _postcode_scheme,
            _tokens,
        )

        tokens = set(_tokens(str(name)))
        if tokens & (_CODE_NAME_TOKENS | _POSTCODE_NAME_TOKENS):
            return None
        scheme = _postcode_scheme(str(name), series)
        if scheme is not None and scheme[0] != "digits":
            return None
        widths = pd.Series([len(p[1]) for p in read_split])
        fixed_width = float((widths == widths.mode().iloc[0]).mean()) >= 0.9
        if fixed_width and _code_like_values(vals[ok]):
            return None
    full = np.full(len(series), np.nan)
    full[value_at[ok]] = vals[ok]
    numbers = pd.Series(full, index=series.index, dtype=float)
    basis = (
        f"decimal mark '{mark}'"
        + (f", thousands separator {next(iter(groups))!r}" if groups else "")
        + (f", unit '{units[0]}'" if units else "")
        + either_way
    )
    return _TextNumbers(numbers, n_absent, int((~ok).sum()), None, basis)


def _attribute_labels(
    attr: pd.Series, attr_nominal: bool, cv: int
) -> Tuple[Optional[np.ndarray], List[Dict[str, Any]], np.ndarray, str]:
    """Integer class labels of the attribute, the classes left out, the kept-row
    mask and how the classes were formed."""
    basis = "the attribute's own values"
    if (
        not attr_nominal
        and pd.api.types.is_numeric_dtype(attr)
        and int(attr.nunique(dropna=True)) > 20
    ):
        binned = pd.qcut(attr, q=5, duplicates="drop")
        if binned.nunique(dropna=True) < 2:
            binned = pd.cut(attr, bins=5, duplicates="drop")
        raw = binned.astype("string")
        basis = "quintile bands of the numeric attribute"
    else:
        raw = attr.astype("string")
    counts = raw.value_counts()
    floor = max(cv, 10)
    left_out = [
        {
            "class": str(k),
            "n": int(v),
            "reason": f"{int(v)} row(s), below the {floor} a {cv}-fold cross-fit needs per class",
        }
        for k, v in counts[counts < floor].items()
    ]
    keep = raw.isin(counts[counts >= floor].index).to_numpy()
    kept = raw[keep]
    if kept.nunique() < 2:
        return None, left_out, keep, basis
    _, labels = np.unique(kept.to_numpy(dtype=object).astype(str), return_inverse=True)
    return labels.astype(np.int64), left_out, keep, basis


def _feature_codes(feature: pd.Series) -> np.ndarray:
    """Integer codes of the feature's levels (-1 for missing)."""
    codes, _ = pd.factorize(feature.astype("string"), use_na_sentinel=True)
    return np.asarray(codes, dtype=np.int64)


#: The least share of rows whose level occurs at least twice for an out-of-fold
#: target encoding to be read at all (G2-R re-audit, 2026-12-01).
MIN_REPEATED_LEVEL_SHARE = 0.5


def _repeated_level_share(codes: np.ndarray) -> float:
    """Share of the rows (missing excluded) whose level occurs at least twice.

    An out-of-fold encoding learns a level only from OTHER rows holding it, so a
    level seen once is always encoded as the prior. A column where most rows hold
    a level of their own (a numeric column stored as text, an identifier) gives
    every row the prior and an AUC of 0.5 by construction, which is a
    could-not-check, not a measured absence of association.
    """
    present = codes[codes >= 0]
    if present.size == 0:
        return 0.0
    counts = np.bincount(present)
    return float(np.mean(counts[present] >= 2))


def _unlearnable_reason(codes: np.ndarray) -> Optional[str]:
    """Why an out-of-fold encoding of ``codes`` cannot measure anything, or None."""
    share = _repeated_level_share(codes)
    if share >= MIN_REPEATED_LEVEL_SHARE:
        return None
    present = codes[codes >= 0]
    n_levels = int(np.unique(present).size)
    return (
        f"only {share:.0%} of the {present.size} rows hold a level that occurs more than once "
        f"({n_levels} distinct values), so an out-of-fold encoding has nothing to learn from "
        "the rest and its AUC of about 0.5 would be by construction, not a measurement; if the "
        "column holds numbers, pass it as a numeric column"
    )


def _oof_encode(
    codes: np.ndarray,
    labels: np.ndarray,
    n_classes: int,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    smoothing: float = TARGET_ENCODING_SMOOTHING,
    centred: bool = False,
) -> np.ndarray:
    """Out-of-fold target encoding: one row of class probabilities per row.

    Each held-out row gets ``(n_lk + m p_k) / (n_l + m)`` for its level ``l``
    and class ``k``, counted on the training fold only; a level absent from
    the training fold (or a missing value) gets the training-fold prior
    ``p_k``. With ``centred`` the training-fold prior is subtracted, so a
    row's score is how far its level departs from its own fold's prior: the
    priors differ slightly between folds, and uncentred scores would pool
    that difference into the AUC (an identifier column, scored with the prior
    on every row, then reads below chance instead of at it).
    """
    n_levels = int(codes.max()) + 1 if codes.size and codes.max() >= 0 else 0
    out = np.empty((len(codes), n_classes), dtype=float)
    for tr, te in folds:
        prior = np.bincount(labels[tr], minlength=n_classes).astype(float)
        prior /= max(prior.sum(), 1.0)
        seen = codes[tr] >= 0
        flat = codes[tr][seen] * n_classes + labels[tr][seen]
        table = np.bincount(flat, minlength=n_levels * n_classes).astype(float)
        table = table.reshape(max(n_levels, 0), n_classes) if n_levels else np.zeros((0, n_classes))
        n_l = table.sum(axis=1, keepdims=True)
        enc = (table + smoothing * prior) / (n_l + smoothing)
        ct = codes[te]
        rows = np.tile(prior, (len(te), 1))
        known = ct >= 0
        rows[known] = enc[ct[known]]
        out[te] = rows - prior if centred else rows
    return out


def _target_encoding_screen(
    feature: pd.Series,
    attr: pd.Series,
    *,
    attr_nominal: bool,
    cv: int = 5,
    random_state: Optional[int] = 0,
    smoothing: float = TARGET_ENCODING_SMOOTHING,
) -> Dict[str, Any]:
    """Cross-validated AUC of out-of-fold target encoding, with its permutation test.

    ``feature`` and ``attr`` are aligned and hold no missing attribute values.
    Returns ``value`` (Somers' D, ``max(0, 2 AUC - 1)``, on the scale the screen's
    threshold is read on; NaN when the test cannot run), ``auc``, ``n``,
    ``n_classes``, ``classes_not_assessed``, ``class_basis``, ``reason`` (why it
    could not run, or None) and ``permutation`` (a function of the number of
    draws that returns ``(p, draws used)``).
    """
    from sklearn.model_selection import KFold

    from .proxy import _rank_auc_parts

    labels, left_out, keep, basis = _attribute_labels(attr, attr_nominal, cv)
    base: Dict[str, Any] = {
        "value": float("nan"),
        "auc": None,
        "n": int(keep.sum()),
        "n_classes": 0,
        "classes_not_assessed": left_out,
        "class_basis": basis,
        "smoothing": smoothing,
        "folds": cv,
        "reason": None,
        "permutation": lambda _draws: (None, 0),
    }
    if labels is None:
        base["reason"] = "fewer than two classes of the attribute have enough rows"
        return base
    n = int(len(labels))
    if n < max(50, cv * 10):
        base["reason"] = f"{n} usable row(s), below the {max(50, cv * 10)} the cross-fit needs"
        return base
    codes = _feature_codes(feature[keep])
    base["repeated_level_share"] = _repeated_level_share(codes)
    unlearnable = _unlearnable_reason(codes)
    if unlearnable is not None:
        base["reason"] = unlearnable
        return base
    n_classes = int(labels.max()) + 1
    # Plain (not stratified) folds: their assignment does not depend on the
    # labels, so the observed AUC is exchangeable with the AUCs of the
    # shuffled-label refits and the permutation test is exact.
    folds = [
        (tr.astype(np.int64), te.astype(np.int64))
        for tr, te in KFold(n_splits=cv, shuffle=True, random_state=random_state).split(codes)
    ]

    def _auc(lab: np.ndarray) -> float:
        scores = _oof_encode(codes, lab, n_classes, folds, smoothing, centred=True)
        _r, auc_of = _rank_auc_parts(lab, scores, n_classes)
        return float(auc_of(lab))

    observed = _auc(labels)
    seed = 0 if random_state is None else int(random_state)

    def _permutation(draws: int) -> Tuple[Optional[float], int]:
        if draws < 1 or not np.isfinite(observed):
            return None, 0
        rng = np.random.default_rng(seed + 7919)
        exceed = 0
        for i in range(1, int(draws) + 1):
            if _auc(rng.permutation(labels)) >= observed - 1e-12:
                exceed += 1
                if exceed >= _STOP_AFTER:
                    return exceed / i, i
        return (1 + exceed) / (1 + int(draws)), int(draws)

    base.update(
        value=float(max(0.0, 2.0 * observed - 1.0)) if np.isfinite(observed) else float("nan"),
        auc=float(observed) if np.isfinite(observed) else None,
        n=n,
        n_classes=n_classes,
        permutation=_permutation,
    )
    return base


def _fold_target_encoding(
    codes: np.ndarray,
    labels: np.ndarray,
    n_classes: int,
    tr: np.ndarray,
    te: np.ndarray,
    *,
    inner_folds: int = 5,
    random_state: int = 0,
    smoothing: float = TARGET_ENCODING_SMOOTHING,
) -> Tuple[np.ndarray, np.ndarray]:
    """Target-encoded columns for one outer fold of a cross-validated model.

    The training rows are encoded out of fold WITHIN the training set (so the
    model never sees a row's own label through its encoding), and the held-out
    rows are encoded from the whole training set. Returns ``(X_train,
    X_test)``, each with ``n_classes`` columns.
    """
    from sklearn.model_selection import KFold

    k = max(2, min(inner_folds, len(tr)))
    inner = [
        (tr[a].astype(np.int64), tr[b].astype(np.int64))
        for a, b in KFold(n_splits=k, shuffle=True, random_state=random_state).split(tr)
    ]
    full = _oof_encode(codes, labels, n_classes, inner, smoothing)
    x_tr = full[tr]
    x_te = _oof_encode(codes, labels, n_classes, [(tr, te)], smoothing)[te]
    return x_tr, x_te
