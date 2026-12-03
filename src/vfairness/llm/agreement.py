"""Agreement of a judge or scorer with people's labels, per group (G-38).

WHY THIS MODULE EXISTS
----------------------
Every output metric of an LLM audit is read by an instrument: a lexicon, a
classifier, a pattern list or another model. An instrument that reads one
group's outputs worse than another's produces a "disparity" that belongs to the
instrument, not to the system under test. Judges have to be validated against
human judgements, property by property (Bavaresco et al., ACL 2025), and
percent agreement does not separate a good judge from a lucky one, so the
agreement here is chance-corrected (Cohen's kappa).

:func:`judge_agreement` is the one agreement statistic the library, the
Navigator's instrument check and Pulse share. Its bounds and its four states
are the Validant platform's instrument check: the lowest acceptable
kappa in every group (0.6, the lower edge of "substantial" agreement in Landis
and Koch 1977), the largest acceptable kappa difference between groups (0.2,
one Landis and Koch band) and at least 30 labelled items per group. A judge is
``validated`` only when every group's interval clears the minimum and every
between-group difference is shown to lie inside the bound.

Beside kappa it runs the alternative-annotator test of Calderon, Reichart and
Dror (ACL 2025), reimplemented from the paper's description: with three or
more people labelling the same items, is the judge at least as good an
alternative to a left-out person as that person is to the others? The test
needs at least three raters; with fewer it is reported as not run, never as
passed.

WHAT IT REFUSES TO DO
---------------------
Report a kappa where chance agreement is total (one class only): the kappa is
then undefined and the state is ``inconclusive`` with the reason. Report an
interval when more than 5% of the bootstrap resamples have an undefined kappa
(the platform's rule). Grade a group with fewer labelled items than the
minimum.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = ["judge_agreement"]

#: The platform's defaults (``JUDGE_VALIDATION_DEFAULTS``), with its reasons.
DEFAULT_MIN_KAPPA = 0.6
DEFAULT_MAX_KAPPA_GAP = 0.2
DEFAULT_MIN_PER_GROUP = 30

#: A share of bootstrap resamples with an undefined kappa above this makes the
#: interval not computable (the platform's MAX_UNDEFINED_SHARE).
MAX_UNDEFINED_SHARE = 0.05

#: The states, worst first (the platform's STATE_ORDER).
STATES = ("measurement_bias", "below_minimum", "inconclusive", "validated")


def _label(value: Any) -> Optional[str]:
    """One label as a comparable string, or None when it is missing.

    Missing means a REAL missing value: ``None``, a non-finite float,
    ``pd.NA`` / ``pd.NaT`` (any value unequal to itself), ``np.ma.masked`` and
    a blank string. A string is a label whatever it spells (P2-14 audit,
    2026-11-29): the text ``'none'`` was dropped as missing, so a severity
    level spelled 'none' or a religion group 'None' vanished from the
    comparison and a judge wrong on exactly those items was 'validated'.
    Labels spelled like an absence are named in ``absence_like_labels``.
    """
    if value is None or value is np.ma.masked:
        return None
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return None
        if float(value).is_integer():
            return str(int(value))
        return repr(float(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if not isinstance(value, str):
        try:
            if bool(value != value):
                return None
        except (TypeError, ValueError):
            # pd.NA answers the comparison with NA itself; bool() of it raises.
            return None
    text = str(value).strip()
    return text or None


def _rating(value: Any) -> Optional[str]:
    """One RATING (a person's or the judge's label) in the package's shared spelling.

    G2 audit, 2026-12-01. Ratings were compared as the text :func:`_label`
    gives, so boolean human labels against a 0/1 judge ('true' against '1') and
    'yes' against 'Yes' never agreed: a judge that agreed with people on every
    item read kappa 0.00, 'wholly below the minimum'. The package's own
    ``_favourable.normalise_label`` says True, 1, 1.0 and 'true' are one label
    and compares text without case, and the ratings now go through it. Missing
    stays :func:`_label`'s rule. GROUP names are not ratings and keep their
    spelling (they key ``per_group``).
    """
    from vfairness._favourable import normalise_label

    text = _label(value)
    if text is None:
        return None
    return normalise_label(text if isinstance(value, str) else value)


#: The spellings of a yes/no answer, as :func:`_rating` leaves them, and the 1/0
#: they mean. True/False and 1/0 already arrive as '1'/'0'.
_YES_NO = {"1": "1", "0": "0", "yes": "1", "no": "0", "y": "1", "n": "0", "t": "1", "f": "0"}


def _yes_no_columns(
    columns: List[List[Optional[str]]],
) -> Optional[List[List[Optional[str]]]]:
    """Every rater's labels as 1/0 when ALL raters together spell only yes or no, else None.

    ONE VOCABULARY, READ FOR ALL RATERS OR FOR NONE (G2-R2 audit, 2026-12-01).
    The reading below was per rater, so it split a shared spelling: a judge
    answering yes/no became 1/0 while people who also used 'maybe' kept 'yes'
    and 'no', and a judge agreeing on every decided item read kappa 0.0
    'below_minimum'; a person who only ever said 'no' on a no/some scale became
    '0' against the judge's 'no'. The labels are read as yes/no only when the
    union of every rater's labels (the judge's included) is yes/no spellings
    and not already only 1/0; one label outside them ('maybe', 'some') keeps
    every rater's labels as written, and a rater with one label is read only
    with the others.
    """
    given = {x for col in columns for x in col if x is not None}
    if not given or not given <= set(_YES_NO) or given <= {"1", "0"}:
        return None
    return [[None if x is None else _YES_NO[x] for x in col] for col in columns]


def _as_yes_no(column: List[Optional[str]]) -> Optional[List[Optional[str]]]:
    """One label set as 1/0 when every label it holds spells yes or no, else None.

    G2-R audit, 2026-12-01. :func:`_rating` made True, 1 and 'true' one label but
    left 'yes' and 'no' as words, so a judge answering yes/no against gold 0/1, or
    Y/N against yes/no, shared no category with the people: kappa 0.00 'wholly
    below the minimum', accuracy 0.0, no warning, for a judge that agreed on every
    item. The reading is per rater and only for a rater whose whole vocabulary is
    one yes/no answer, so a 'no' on a three-level scale ('no', 'some', 'severe')
    keeps its own spelling.
    """
    given = {x for x in column if x is not None}
    if not given or not given <= set(_YES_NO) or given <= {"1", "0"}:
        return None
    return [None if x is None else _YES_NO[x] for x in column]


def _absence_like(labels: Sequence[Optional[str]]) -> List[str]:
    """Labels spelled the way str() and CSV exports write an absent value.

    Kept as labels, never dropped, and named so a reader can tell a level
    called 'none' from a column whose missing values were turned into text.
    The spellings are the package's one rule, ``_favourable.ABSENCE_SPELLINGS``.
    """
    from vfairness._favourable import ABSENCE_SPELLINGS

    return sorted({x for x in labels if x is not None and x.lower() in ABSENCE_SPELLINGS})


def _raters(human_labels: Any, n_items: int) -> Tuple[List[str], List[List[Optional[str]]]]:
    """The people's labels as one list per rater, aligned with the items.

    Accepts one sequence (one rater), a sequence of per-item sequences (items x
    raters), or a mapping ``{rater: sequence}``.
    """
    if isinstance(human_labels, Mapping):
        names = [str(k) for k in human_labels.keys()]
        cols = [list(v) for v in human_labels.values()]
    else:
        seq = list(human_labels)
        if seq and all(isinstance(x, (list, tuple, np.ndarray)) for x in seq):
            width = max(len(x) for x in seq)
            cols = [[(row[j] if j < len(row) else None) for row in seq] for j in range(width)]
            names = [f"rater_{j + 1}" for j in range(width)]
        else:
            cols = [seq]
            names = ["rater_1"]
    out: List[List[Optional[str]]] = []
    for name, col in zip(names, cols):
        if len(col) != n_items:
            raise ValueError(
                f"judge_agreement: {name} has {len(col)} labels for {n_items} judge labels; "
                "every rater needs one entry per item (use None where an item was not labelled)"
            )
        out.append([_rating(v) for v in col])
    return names, out


def _weights(k: int, weighted: Any) -> Tuple[np.ndarray, str]:
    """The disagreement weights of a k x k table, and the weighting's name."""
    idx = np.arange(k)
    if weighted in (False, None, "none", "unweighted"):
        return (idx[:, None] != idx[None, :]).astype(float), "unweighted"
    if weighted in (True, "linear"):
        return np.abs(idx[:, None] - idx[None, :]) / max(1, k - 1), "linear"
    if weighted == "quadratic":
        return ((idx[:, None] - idx[None, :]) / max(1, k - 1)) ** 2, "quadratic"
    raise ValueError(
        f"judge_agreement: weighted must be False, True, 'linear' or 'quadratic', not {weighted!r}"
    )


def _kappa_codes(a: np.ndarray, b: np.ndarray, k: int, w: np.ndarray) -> float:
    """Cohen's kappa of two coded label arrays; NaN when chance agreement is total."""
    n = a.size
    if n == 0:
        return float("nan")
    table = np.zeros((k, k), dtype=float)
    np.add.at(table, (a, b), 1.0)
    table /= n
    expected = np.outer(table.sum(axis=1), table.sum(axis=0))
    denom = float((w * expected).sum())
    if denom < 1e-12:
        return float("nan")
    return 1.0 - float((w * table).sum()) / denom


class _Coded:
    """The judge's and the raters' labels coded to category indices."""

    def __init__(
        self, judge: List[Optional[str]], raters: List[List[Optional[str]]], categories: List[str]
    ):
        self.k = len(categories)
        code = {c: i for i, c in enumerate(categories)}
        self.judge = np.array([code.get(x, -1) if x is not None else -1 for x in judge], dtype=int)
        self.raters = [
            np.array([code.get(x, -1) if x is not None else -1 for x in col], dtype=int)
            for col in raters
        ]


def _mean_kappa(coded: _Coded, items: np.ndarray, w: np.ndarray) -> float:
    """Mean over raters of kappa(judge, rater) on the given items; NaN if none is defined."""
    vals = []
    j = coded.judge[items]
    for col in coded.raters:
        r = col[items]
        ok = (j >= 0) & (r >= 0)
        if ok.sum() == 0:
            continue
        kv = _kappa_codes(r[ok], j[ok], coded.k, w)
        if math.isfinite(kv):
            vals.append(kv)
    return float(np.mean(vals)) if vals else float("nan")


def _usable(coded: _Coded, items: np.ndarray) -> np.ndarray:
    """Items with a judge label and at least one rater's label."""
    if items.size == 0:
        return items
    has_rater = np.zeros(items.size, dtype=bool)
    for col in coded.raters:
        has_rater |= col[items] >= 0
    return items[(coded.judge[items] >= 0) & has_rater]


def _percentiles(vals: List[float], confidence: float) -> Tuple[float, float]:
    """The platform's percentile rule: the value at the rounded rank."""
    s = sorted(vals)
    lo_q = (1 - confidence) / 2
    hi_q = 1 - lo_q

    def at(q: float) -> float:
        i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
        return float(s[i])

    return at(lo_q), at(hi_q)


def _boot_kappa(
    coded: _Coded,
    items: np.ndarray,
    w: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
    confidence: float,
) -> Optional[Tuple[float, float]]:
    n = items.size
    if n < 2 or n_boot < 1:
        return None
    vals: List[float] = []
    undefined = 0
    for _ in range(n_boot):
        s = items[rng.integers(0, n, size=n)]
        v = _mean_kappa(coded, s, w)
        if math.isfinite(v):
            vals.append(v)
        else:
            undefined += 1
    if undefined > n_boot * MAX_UNDEFINED_SHARE or not vals:
        return None
    return _percentiles(vals, confidence)


def _boot_difference(
    coded: _Coded,
    a: np.ndarray,
    b: np.ndarray,
    w: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
    confidence: float,
) -> Optional[Tuple[float, float]]:
    if a.size < 2 or b.size < 2 or n_boot < 1:
        return None
    vals: List[float] = []
    undefined = 0
    for _ in range(n_boot):
        sa = a[rng.integers(0, a.size, size=a.size)]
        sb = b[rng.integers(0, b.size, size=b.size)]
        x = _mean_kappa(coded, sa, w)
        y = _mean_kappa(coded, sb, w)
        if math.isfinite(x) and math.isfinite(y):
            vals.append(x - y)
        else:
            undefined += 1
    if undefined > n_boot * MAX_UNDEFINED_SHARE or not vals:
        return None
    return _percentiles(vals, confidence)


def _fmt(x: Optional[float]) -> str:
    return f"{x:.2f}" if isinstance(x, (int, float)) and math.isfinite(float(x)) else "n/a"


def _describe(cell: Mapping[str, Any]) -> str:
    ci = cell.get("ci")
    if cell.get("kappa") is None:
        return "not defined"
    return f"{_fmt(cell['kappa'])} [{_fmt(ci[0]) if ci else 'n/a'}, {_fmt(ci[1]) if ci else 'n/a'}]"


def _by_procedure(p: List[float]) -> List[float]:
    """Benjamini-Yekutieli adjusted p-values (valid under any dependence)."""
    m = len(p)
    if m == 0:
        return []
    c_m = sum(1.0 / i for i in range(1, m + 1))
    order = np.argsort(p)
    adj = np.empty(m)
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, min(1.0, p[i] * m * c_m / rank))
        adj[i] = running
    return [float(x) for x in adj]


def _alignment(label: int, others: np.ndarray, w: np.ndarray) -> float:
    """How well one label agrees with the other raters' labels on an item (1 = all agree)."""
    return 1.0 - float(np.mean(w[label, others]))


def _alt_test(
    coded: _Coded, names: List[str], w: np.ndarray, epsilon: float, alpha: float
) -> Dict[str, Any]:
    """The alternative-annotator test (Calderon, Reichart and Dror, ACL 2025), reimplemented.

    For each rater j, on the items j labelled together with the judge and at
    least one other rater: the judge "wins" an item when its alignment with the
    other raters is at least rater j's, and rater j wins when j's is at least
    the judge's. With d = (rater j wins) - (judge wins), a one-sided t-test of
    H0: mean(d) >= epsilon against H1: mean(d) < epsilon asks whether the judge
    is no worse an alternative than j, up to the margin epsilon. The p-values
    are adjusted across raters with Benjamini-Yekutieli, the winning rate is the
    share of raters for which H0 is rejected, and the judge passes when it is
    at least 0.5.
    """
    from scipy import stats

    m = len(coded.raters)
    if m < 3:
        return {
            "status": "not_run",
            "reason": (
                f"the alternative-annotator test needs at least three raters labelling the same items; "
                f"{m} supplied. It is not run, which is not a pass."
            ),
            "epsilon": epsilon,
            "alpha": alpha,
        }
    per: List[Dict[str, Any]] = []
    pvals: List[float] = []
    for j in range(m):
        d_vals: List[float] = []
        judge_wins: List[float] = []
        for i in range(coded.judge.size):
            fj = coded.judge[i]
            hj = coded.raters[j][i]
            if fj < 0 or hj < 0:
                continue
            others = np.array(
                [coded.raters[r][i] for r in range(m) if r != j and coded.raters[r][i] >= 0]
            )
            if others.size == 0:
                continue
            s_f = _alignment(int(fj), others, w)
            s_h = _alignment(int(hj), others, w)
            wf = 1.0 if s_f >= s_h else 0.0
            wh = 1.0 if s_h >= s_f else 0.0
            d_vals.append(wh - wf)
            judge_wins.append(wf)
        n_j = len(d_vals)
        if n_j < 2:
            per.append(
                {
                    "rater": names[j],
                    "n": n_j,
                    "p_value": None,
                    "reason": "fewer than two shared items",
                }
            )
            continue
        d = np.asarray(d_vals)
        mean_d = float(d.mean())
        sd = float(d.std(ddof=1))
        if sd < 1e-12:
            p = 0.0 if mean_d < epsilon else 1.0
        else:
            t = (mean_d - epsilon) / (sd / math.sqrt(n_j))
            p = float(stats.t.cdf(t, df=n_j - 1))
        pvals.append(p)
        per.append(
            {
                "rater": names[j],
                "n": n_j,
                "judge_advantage": float(np.mean(judge_wins)),
                "rater_advantage": float(np.mean([1.0 if x >= 0 else 0.0 for x in d_vals])),
                "mean_difference": mean_d,
                "p_value": p,
            }
        )
    tested = [r for r in per if r.get("p_value") is not None]
    if not tested:
        return {
            "status": "not_run",
            "reason": "no rater shares at least two items with the judge and another rater",
            "epsilon": epsilon,
            "alpha": alpha,
            "per_rater": per,
        }
    adj = _by_procedure([float(r["p_value"]) for r in tested])
    for r, a in zip(tested, adj):
        r["p_value_adjusted"] = a
        r["rejected"] = bool(a <= alpha)
    winning_rate = float(sum(1 for r in tested if r["rejected"]) / m)
    advantage = float(np.mean([r["judge_advantage"] for r in tested]))
    return {
        "status": "measured",
        "passed": bool(winning_rate >= 0.5),
        "winning_rate": winning_rate,
        "advantage_probability": advantage,
        "epsilon": epsilon,
        "alpha": alpha,
        "correction": "benjamini_yekutieli",
        "per_rater": per,
        "method": (
            "Alternative-annotator test after Calderon, Reichart and Dror (ACL 2025), reimplemented: "
            "leave-one-rater-out alignment, one-sided t-test per rater against the margin epsilon, "
            "Benjamini-Yekutieli across raters, pass at a winning rate of at least 0.5."
        ),
    }


def judge_agreement(
    human_labels: Any,
    judge_labels: Sequence[Any],
    groups: Optional[Sequence[Any]] = None,
    *,
    weighted: Any = False,
    categories: Optional[Sequence[Any]] = None,
    min_kappa: float = DEFAULT_MIN_KAPPA,
    max_kappa_gap: float = DEFAULT_MAX_KAPPA_GAP,
    min_per_group: int = DEFAULT_MIN_PER_GROUP,
    n_boot: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
    alt_test_epsilon: float = 0.2,
    alt_test_alpha: float = 0.05,
) -> Dict[str, Any]:
    """Cohen's kappa of a judge against people's labels, per group, with a verdict.

    Args:
        human_labels: the people's labels. One sequence (one rater), a sequence
            of per-item sequences (items x raters), or ``{rater: sequence}``.
            ``None`` (or NaN) where an item was not labelled.
        judge_labels: the judge's or scorer's decision per item (``None`` where
            it could not score the item).
        groups: the group each item belongs to (for example the group the
            output names). ``None`` grades the pooled agreement only.
        weighted: ``False`` for nominal properties; ``True`` or ``"linear"``,
            or ``"quadratic"``, for ordinal ones (then ``categories`` gives the
            order; without it the sorted labels are the order).
        categories: the label set in order. Labels outside it are an error.
        min_kappa, max_kappa_gap, min_per_group: the bounds (the platform's
            defaults: 0.6, 0.2, 30).
        n_boot, seed, confidence: the percentile bootstrap over items. Below
            ``vision.MIN_BOOTSTRAP_DRAWS_FOR_VERDICT`` (1000) draws the intervals
            are reported and ``validated`` is withheld (``inconclusive``).
        alt_test_epsilon, alt_test_alpha: the alternative-annotator test's
            margin and level (only run with three or more raters).

    With several raters, a cell's kappa is the mean over raters of the kappa
    between the judge and that rater, and ``inter_rater`` gives the people's
    own mean pairwise kappa, the ceiling a judge is read against.

    Returns:
        A dict with ``status`` (``measured`` or ``could_not_check``),
        ``state`` (``validated``, ``measurement_bias``, ``below_minimum`` or
        ``inconclusive``), ``reason``, ``pooled``, ``per_group``,
        ``group_differences``, ``max_group_difference``, ``inter_rater``,
        ``alt_test``, ``bounds`` and the counts. Each cell holds ``n``,
        ``kappa`` (None when undefined), ``ci`` and ``kappa_reason``.
    """
    judge_raw = list(judge_labels)
    n_items = len(judge_raw)
    judge = [_rating(v) for v in judge_raw]
    names, raters = _raters(human_labels, n_items)
    read_yes_no = []
    as_yes_no = _yes_no_columns([judge, *raters])
    if as_yes_no is not None:
        # Named: the raters whose spelling changed (a 0/1 rater's did not).
        for name, before in zip(["judge", *names], [judge, *raters]):
            if any(x not in (None, "1", "0") for x in before):
                read_yes_no.append(name)
        judge, raters = as_yes_no[0], as_yes_no[1:]
    if groups is not None:
        group_raw = list(groups)
        if len(group_raw) != n_items:
            raise ValueError(f"judge_agreement: {len(group_raw)} group entries for {n_items} items")
        group_lab = [_label(g) for g in group_raw]
    else:
        group_lab = None
    if not (0 < float(min_kappa) < 1) or not (0 < float(max_kappa_gap) < 1):
        raise ValueError(
            "judge_agreement: min_kappa and max_kappa_gap must lie strictly between 0 and 1"
        )
    if not (0 < float(confidence) < 1):
        raise ValueError("judge_agreement: confidence must lie strictly between 0 and 1")

    seen = sorted(
        {x for x in judge if x is not None} | {x for col in raters for x in col if x is not None}
    )
    if categories is not None:
        cats: List[Any] = list(
            dict.fromkeys(c for c in (_rating(c) for c in categories) if c is not None)
        )
        if read_yes_no and _as_yes_no(list(cats)) is not None:
            cats = list(dict.fromkeys(_as_yes_no(list(cats)) or cats))
        unknown = [x for x in seen if x not in cats]
        if unknown:
            raise ValueError(f"judge_agreement: labels {unknown} are not in categories {cats}")
    else:
        cats = seen
    bounds = {
        "min_kappa": float(min_kappa),
        "max_kappa_gap": float(max_kappa_gap),
        "min_per_group": int(min_per_group),
        "confidence": float(confidence),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
    base: Dict[str, Any] = {
        "n_items": n_items,
        "n_raters": len(raters),
        "raters": names,
        "categories": cats,
        "bounds": bounds,
        "absence_like_labels": _absence_like(
            list(cats) + (list(group_lab) if group_lab is not None else [])
        ),
        # Raters whose yes/no words were read as 1/0 (see _as_yes_no).
        "labels_read_as_yes_no": read_yes_no,
    }
    # NO SHARED LABEL, NO AGREEMENT TO READ (G2-R2 audit, 2026-12-01). When the
    # judge's labels and the people's have no value in common ('pos'/'neg'
    # against 'positive'/'negative', 'approve'/'deny' against 1/0), every item
    # is a disagreement by spelling, and kappa read 0.0 'below_minimum' with no
    # warning: a verdict about the vocabularies, not about the judge.
    judge_set = {x for x in judge if x is not None}
    people_set = {x for col in raters for x in col if x is not None}
    if categories is None and judge_set and people_set and not judge_set & people_set:
        w, wname = _weights(max(2, len(cats)), weighted)
        return {
            **base,
            "status": "could_not_check",
            "weighting": wname,
            "state": "inconclusive",
            "reason": (
                f"the judge's labels {sorted(judge_set)} and the people's labels "
                f"{sorted(people_set)} share no value, so every item would read as a "
                "disagreement of spelling. Map both to one vocabulary (or pass categories) "
                "before reading agreement."
            ),
            "pooled": {"n": 0, "kappa": None, "ci": None, "kappa_reason": "no shared label"},
            "per_group": {},
            "group_differences": [],
            "max_group_difference": None,
            "inter_rater": None,
            "alt_test": {"status": "not_run", "reason": "no label shared by judge and people"},
        }
    if len(cats) < 2:
        w, wname = _weights(max(2, len(cats)), weighted)
        return {
            **base,
            "status": "could_not_check",
            "weighting": wname,
            "state": "inconclusive",
            "reason": (
                "fewer than two label values occur, so chance-corrected agreement is not defined. "
                "Label items where the property is present and where it is absent."
            ),
            "pooled": {"n": 0, "kappa": None, "ci": None, "kappa_reason": "one class only"},
            "per_group": {},
            "group_differences": [],
            "max_group_difference": None,
            "inter_rater": None,
            "alt_test": {"status": "not_run", "reason": "fewer than two label values"},
        }
    w, wname = _weights(len(cats), weighted)
    coded = _Coded(judge, raters, cats)
    rng = np.random.default_rng(int(seed))
    all_items = _usable(coded, np.arange(n_items))

    def cell(items: np.ndarray) -> Dict[str, Any]:
        k = _mean_kappa(coded, items, w)
        out: Dict[str, Any] = {
            "n": int(items.size),
            "kappa": None,
            "ci": None,
            "kappa_reason": None,
        }
        if items.size == 0:
            out["kappa_reason"] = "no item carries both a judge label and a person's label"
            return out
        if not math.isfinite(k):
            out["kappa_reason"] = (
                "only one class appears in this cell, so chance-corrected agreement is not defined"
            )
            return out
        out["kappa"] = float(k)
        ci = _boot_kappa(coded, items, w, int(n_boot), rng, float(confidence))
        if ci is None:
            out["kappa_reason"] = (
                "the bootstrap interval is not defined: too many resamples hold one class only"
            )
        else:
            out["ci"] = [ci[0], ci[1]]
        j = coded.judge[items]
        r = coded.raters[0][items]
        ok = r >= 0
        if ok.any():
            out["accuracy_first_rater"] = float(np.mean(j[ok] == r[ok]))
        return out

    pooled = cell(all_items)

    inter: Optional[Dict[str, Any]] = None
    if len(raters) >= 2:
        pair_vals = []
        for a, b in combinations(range(len(raters)), 2):
            ra, rb = coded.raters[a][all_items], coded.raters[b][all_items]
            ok = (ra >= 0) & (rb >= 0)
            if ok.sum():
                v = _kappa_codes(ra[ok], rb[ok], coded.k, w)
                if math.isfinite(v):
                    pair_vals.append(v)
        inter = {
            "kappa": float(np.mean(pair_vals)) if pair_vals else None,
            "n_pairs": len(pair_vals),
            "note": "the people's own mean pairwise kappa: the ceiling a judge is read against",
        }

    per_group: Dict[str, Dict[str, Any]] = {}
    group_items: Dict[str, np.ndarray] = {}
    if group_lab is not None:
        order: List[str] = []
        for g in group_lab:
            if g is not None and g not in order:
                order.append(g)
        arr = np.array([g if g is not None else "\x00" for g in group_lab], dtype=object)
        for g in order:
            idx = _usable(coded, np.flatnonzero(arr == g))
            group_items[g] = idx
            per_group[g] = cell(idx)

    diffs: List[Dict[str, Any]] = []
    for ga, gb in combinations(list(per_group), 2):
        ka, kb = per_group[ga]["kappa"], per_group[gb]["kappa"]
        if ka is None or kb is None:
            continue
        ci = _boot_difference(
            coded, group_items[ga], group_items[gb], w, int(n_boot), rng, float(confidence)
        )
        diffs.append(
            {"groups": [ga, gb], "value": float(ka - kb), "ci": [ci[0], ci[1]] if ci else None}
        )
    max_diff = max(diffs, key=lambda d: abs(d["value"])) if diffs else None

    state, reason = _decide(pooled, per_group, diffs, bounds)
    # The rule of vision.validate_face_estimator (G2 consolidation, 2026-12-01):
    # n_boot=1 put every interval at one draw, zero width, and the judge read
    # "Validated" with intervals like [0.98, 0.98]. The intervals stay reported as
    # measured; only the verdict is withheld below the draws a percentile tail needs.
    from vfairness.vision import MIN_BOOTSTRAP_DRAWS_FOR_VERDICT

    if state == "validated" and int(n_boot) < MIN_BOOTSTRAP_DRAWS_FOR_VERDICT:
        state = "inconclusive"
        measured = reason[len("Validated: ") :] if reason.startswith("Validated: ") else reason
        reason = (
            f"Not validated: n_boot={int(n_boot)} is below the "
            f"{MIN_BOOTSTRAP_DRAWS_FOR_VERDICT} bootstrap draws a percentile interval needs "
            f"before it can show agreement inside the bounds. Measured: {measured}"
        )
    return {
        **base,
        "status": "measured",
        "weighting": wname,
        "state": state,
        "reason": reason,
        "pooled": pooled,
        "per_group": per_group,
        "group_differences": diffs,
        "max_group_difference": max_diff,
        "inter_rater": inter,
        "alt_test": _alt_test(coded, names, w, float(alt_test_epsilon), float(alt_test_alpha)),
        "method": (
            f"Cohen's kappa ({wname}) of the judge against each rater, averaged over raters; "
            f"percentile bootstrap over items ({int(n_boot)} resamples, seed {int(seed)}); "
            "bounds and states as the platform's instrument check."
        ),
    }


def _decide(
    pooled: Mapping[str, Any],
    per_group: Mapping[str, Mapping[str, Any]],
    diffs: Sequence[Mapping[str, Any]],
    bounds: Mapping[str, Any],
) -> Tuple[str, str]:
    """The platform's decideAttribute, for any number of groups (pooled when none)."""
    mk, gap, minn = bounds["min_kappa"], bounds["max_kappa_gap"], bounds["min_per_group"]
    cells = dict(per_group) if per_group else {"pooled": pooled}
    few = [f"{g}: {c['n']} of {minn}" for g, c in cells.items() if c["n"] < minn]
    if per_group and len(per_group) < 2:
        few.insert(0, "only one group has labelled items")
    if few:
        return (
            "inconclusive",
            f"Too few labels to judge the judge ({'; '.join(few)}). Label at least {minn} items per group.",
        )
    undefined = [f"{g} ({c['kappa_reason']})" for g, c in cells.items() if c["kappa"] is None]
    if undefined:
        return (
            "inconclusive",
            f"Kappa is not defined for {'; '.join(undefined)}. Label items where the property is "
            "present and where it is absent.",
        )
    reasons: List[str] = []
    state: Optional[str] = None
    beyond = [d for d in diffs if d["ci"] and (d["ci"][0] > gap or d["ci"][1] < -gap)]
    if beyond:
        state = "measurement_bias"
        d = max(beyond, key=lambda x: abs(x["value"]))
        reasons.append(
            f"Measurement bias: the judge agrees with the labels differently in {d['groups'][0]} and "
            f"{d['groups'][1]} (difference {_fmt(d['value'])} [{_fmt(d['ci'][0])}, {_fmt(d['ci'][1])}], "
            f"wholly beyond the bound of {gap})."
        )
    below = [g for g, c in cells.items() if c["ci"] and c["ci"][1] < mk]
    if below:
        state = state or "below_minimum"
        reasons.append(
            f"The judge's agreement is wholly below the minimum kappa of {mk} for "
            + "; ".join(f"{g} ({_describe(cells[g])})" for g in below)
            + "."
        )
    if state:
        return state, " ".join(reasons)
    all_above = all(c["ci"] is not None and c["ci"][0] >= mk for c in cells.values())
    gaps_inside = all(
        d["ci"] is not None and d["ci"][0] >= -gap and d["ci"][1] <= gap for d in diffs
    )
    if per_group and len(diffs) < len(per_group) * (len(per_group) - 1) // 2:
        gaps_inside = False
    if all_above and gaps_inside:
        groups_text = " and ".join(f"{g} {_describe(c)}" for g, c in cells.items())
        tail = f"; every difference between groups inside {gap}" if per_group else ""
        return (
            "validated",
            f"Validated: kappa {groups_text} (each interval at or above {mk}){tail}.",
        )
    parts = []
    if not all_above:
        parts.append(
            f"a kappa interval reaches below {mk} ("
            + "; ".join(f"{g} {_describe(c)}" for g, c in cells.items())
            + ")"
        )
    if not gaps_inside:
        parts.append(f"a difference between groups is not shown to lie inside {gap}")
    return "inconclusive", "Not validated: " + ", and ".join(parts) + "."
