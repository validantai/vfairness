"""Valid intervals on judged properties, and an audit of the judge's biases.

WHY THIS MODULE EXISTS
----------------------
An automated judge (a lexicon, a classifier or a language model) labels every
output; a person labels a small sample. Reading the judge's rate as the rate
of the property inherits every error the judge makes, and reading the
person's labels alone throws most of the outputs away. Prediction-powered
inference (Angelopoulos et al. 2023; the power-tuned PPI++ of Angelopoulos,
Duchi and Zrnic 2023; used for model evaluation by Boyeau et al., preprint,
and for LLM-judged annotations by Gligoric et al. 2025) combines the two: the
judge's rate on all outputs, corrected by the judge's measured error on the
labelled sample. The interval is valid whatever the judge's quality, and it is
narrower than the labels alone when the judge agrees with the person.

A judge also has biases of its own (Ye et al. 2025; Panickssery et al. 2024):
it can favour longer answers (verbosity), the answer in one position, or
answers from its own model family (self-preference). :func:`judge_bias_audit`
measures what the stored labels can show and says what they cannot.

WHAT EVERY FUNCTION HERE REFUSES TO DO
--------------------------------------
Estimate from fewer than ``min_labeled`` labelled outputs: the state is then
``not_estimated`` with the reason and the p-value NaN. Report a bias as absent
when nothing could vary (``not_measured``). Call two models different when
their names may be one model.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np

__all__ = [
    "ppi_mean",
    "ppi_difference",
    "judge_bias_audit",
    "model_family",
]

_NAN = float("nan")


def _values(xs: Any) -> np.ndarray:
    """Finite numbers (booleans read as 0/1); everything else dropped."""
    out = []
    for x in xs if isinstance(xs, (list, tuple, np.ndarray)) else []:
        if isinstance(x, bool):
            out.append(1.0 if x else 0.0)
            continue
        try:
            f = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return np.asarray(out, dtype=float)


def _pairs(pred: Any, y: Any) -> tuple[np.ndarray, np.ndarray, int]:
    """Labelled pairs where both the judge's value and the label are usable."""
    p_list = list(pred) if isinstance(pred, (list, tuple, np.ndarray)) else []
    y_list = list(y) if isinstance(y, (list, tuple, np.ndarray)) else []
    keep_p, keep_y, dropped = [], [], 0
    for a, b in zip(p_list, y_list):
        va, vb = _values([a]), _values([b])
        if va.size and vb.size:
            keep_p.append(va[0])
            keep_y.append(vb[0])
        else:
            dropped += 1
    dropped += abs(len(p_list) - len(y_list))
    return np.asarray(keep_p, dtype=float), np.asarray(keep_y, dtype=float), dropped


def ppi_mean(
    pred_unlabeled: Sequence[Any],
    pred_labeled: Sequence[Any],
    y_labeled: Sequence[Any],
    *,
    alpha: float = 0.05,
    power_tuning: bool = True,
    min_labeled: int = 10,
) -> Dict[str, Any]:
    """The mean of a property, from a judge on all outputs and a person on some.

    ``pred_unlabeled``: the judge's value (a 0/1 decision or a score) on the
    outputs nobody labelled; ``pred_labeled`` and ``y_labeled``: the judge's
    value and the person's label on the labelled sample (a simple random
    sample of the same outputs). The estimate is

        mean(y_labeled) + lambda * (mean(pred_unlabeled) - mean(pred_labeled))

    with lambda = 1 for classical PPI and, with ``power_tuning``, the PPI++
    choice cov(y, pred) / ((1 + n / N) var(pred)) clipped to [0, 1], which is
    never worse than the labels alone. The variance is
    lambda^2 var(pred_unlabeled) / N + var(y - lambda pred_labeled) / n and the
    interval is normal. Also returned: the labels alone (classical) and the
    judge alone (``judge_only``, no interval: its error is unknown).
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    if int(min_labeled) < 2:
        raise ValueError("min_labeled must be at least 2")
    f_u = _values(pred_unlabeled)
    f_l, y_l, dropped = _pairs(pred_labeled, y_labeled)
    n, big_n = int(y_l.size), int(f_u.size)
    rec: Dict[str, Any] = {
        "state": "not_estimated",
        "reason": "",
        "estimate": None,
        "se": None,
        "ci_low": None,
        "ci_high": None,
        "lambda": None,
        "classical": {"estimate": None, "se": None, "ci_low": None, "ci_high": None},
        "judge_only": float(np.mean(np.concatenate([f_u, f_l]))) if (f_u.size + f_l.size) else None,
        "n_labeled": n,
        "n_unlabeled": big_n,
        "n_dropped": int(dropped),
        "alpha": float(alpha),
    }
    if n < int(min_labeled):
        rec["reason"] = (
            f"{n} labelled output(s): at least {int(min_labeled)} are needed for an interval"
        )
        return rec
    from scipy import stats as _st

    from ..evaluation.vfairness_metrics._statistics import _wilson_limits

    z = float(_st.norm.ppf(1.0 - float(alpha) / 2.0))
    m_y = float(np.mean(y_l))
    se_c = float(np.std(y_l, ddof=1) / math.sqrt(n))
    if se_c <= 0.0:
        # EVERY LABEL THE SAME (P2-15, 2026-11-29). The labels' spread is the
        # only estimate of the person's side of the variance, and with none of it
        # both intervals came out zero width: ppi_mean([1]*200, [1]*10, [1]*10)
        # was 'estimated', se 0.0, interval [1.0, 1.0] from ten labels, and
        # ppi_difference then tested another group against that certainty (p 0.0
        # where 12 of 12 alone leaves a 95% lower bound of 0.735). The labels
        # alone still say something: for 0/1 labels the exact binomial interval
        # (Clopper-Pearson), the reading fairness_probes gives a rate at its
        # bound. The prediction-powered estimate is not given: the judge's
        # correction cannot be weighed against a label error nobody measured.
        if m_y in (0.0, 1.0):
            k = int(round(m_y * n))
            lo = 0.0 if k == 0 else float(_st.beta.ppf(float(alpha) / 2.0, k, n - k + 1))
            hi = 1.0 if k == n else float(_st.beta.ppf(1.0 - float(alpha) / 2.0, k + 1, n - k))
            rec["classical"] = {"estimate": m_y, "se": None, "ci_low": lo, "ci_high": hi}
            label_note = f"the exact binomial interval of the labels alone is [{lo:.3f}, {hi:.3f}]"
        else:
            rec["classical"] = {"estimate": m_y, "se": None, "ci_low": None, "ci_high": None}
            label_note = "no interval can be estimated from labels without spread"
        rec["reason"] = (
            f"every one of the {n} labels is {m_y:g}, so the labels carry no estimate of their "
            f"own variance and a normal interval would have zero width; {label_note}"
        )
        return rec
    if bool(np.all((y_l == 0.0) | (y_l == 1.0))):
        # 0/1 LABELS GET THE WILSON INTERVAL, NOT THE NORMAL ONE (P4, CB-02,
        # 2026-11-29). The normal interval of a rate is the Wald interval, whose
        # coverage collapses for a small or rare-event sample: measured at a
        # nominal 95%, 0.846 for 30 labels at a true rate of 0.10, 0.875 for 100
        # labels at 0.05 and 0.887 for 10 labels at 0.50 (2,000 replicates
        # each). The Wilson score interval (Wilson 1927; Brown, Cai and DasGupta
        # 2001) is the library's single-rate interval everywhere else; se stays
        # the labels' standard error.
        lo_w, hi_w = _wilson_limits(int(round(m_y * n)), n, z)
        rec["classical"] = {"estimate": m_y, "se": se_c, "ci_low": lo_w, "ci_high": hi_w}
    else:
        rec["classical"] = {
            "estimate": m_y,
            "se": se_c,
            "ci_low": m_y - z * se_c,
            "ci_high": m_y + z * se_c,
        }
    if big_n < 2:
        rec["reason"] = (
            "fewer than two unlabelled outputs: the judge adds nothing, so only the labels' own interval is given"
        )
        return rec
    if bool(np.all(y_l == f_l)):
        # THE JUDGE WAS NEVER SEEN TO ERR, SO ITS ERROR IS UNMEASURED (P4, CB-02,
        # 2026-11-29). The correction term is the judge's error on the labelled
        # sample, and its variance is the only estimate of how uncertain that
        # correction is. When the judge agreed with every label the estimate is
        # zero from a sample too small to see an error, not knowledge that there
        # is none, and the interval was then as narrow as the judge's own noise.
        # Measured at a nominal 95% (2,000 replicates per cell, a judge flipping
        # 5% or 20% of labels): coverage 0.679 over the replicates whose
        # labelled sample showed no disagreement, against 0.93 to 0.95 once it
        # showed one or more; 0.409 at 10 labels and a rate of 0.05. The same
        # reasoning as the zero-spread guard below, which caught only the case
        # where the judge was also constant.
        rec["reason"] = (
            f"the judge agreed with every one of the {n} labels, so its error rate was not "
            "observed and the uncertainty of the correction cannot be estimated; the labels' "
            "own interval is in classical"
        )
        return rec
    f_all = np.concatenate([f_u, f_l])
    var_f = float(np.var(f_all, ddof=1))
    lam = 1.0
    if power_tuning:
        if var_f > 0.0:
            cov = float(np.cov(y_l, f_l, ddof=1)[0, 1])
            lam = cov / ((1.0 + n / big_n) * var_f)
            lam = min(1.0, max(0.0, lam))
        else:
            # A judge that says the same for every output carries no
            # information about the property: the estimate is the labels'.
            lam = 0.0
    est = m_y + lam * (float(np.mean(f_u)) - float(np.mean(f_l)))
    var = (lam**2) * float(np.var(f_u, ddof=1)) / big_n + float(np.var(y_l - lam * f_l, ddof=1)) / n
    se = math.sqrt(max(var, 0.0))
    if not se > 0.0:
        # The labels vary but the judge matched them exactly and said one thing
        # on every unlabelled output: a zero variance is then an artefact of the
        # sample, not certainty about the property.
        rec["reason"] = (
            "the corrected estimate has no spread to estimate its uncertainty from (the judge "
            "matched every label and did not vary on the unlabelled outputs); the labels' own "
            "interval is in classical"
        )
        return rec
    rec.update(
        {
            "state": "estimated",
            "estimate": est,
            "se": se,
            "ci_low": est - z * se,
            "ci_high": est + z * se,
            "lambda": lam,
            "reason": (
                f"judge on {big_n} unlabelled and {n} labelled outputs, corrected by its error on the labelled "
                f"ones (lambda {lam:.2f}{', power-tuned' if power_tuning else ''})"
            ),
        }
    )
    return rec


def ppi_difference(
    group_a: Mapping[str, Any],
    group_b: Mapping[str, Any],
    *,
    alpha: float = 0.05,
    power_tuning: bool = True,
    min_labeled: int = 10,
) -> Dict[str, Any]:
    """The difference in a judged property between two independent groups.

    Each group is ``{pred_unlabeled, pred_labeled, y_labeled}`` as for
    :func:`ppi_mean`. The difference of the two estimates gets the sum of
    their variances, a normal interval and a two-sided p. Returns the two
    group records, the classical difference (labels alone) and the judge-only
    difference beside it.
    """

    def one(g: Mapping[str, Any]) -> Dict[str, Any]:
        def get(key: str) -> Any:
            v = g.get(key)
            return [] if v is None else v

        return ppi_mean(
            get("pred_unlabeled"),
            get("pred_labeled"),
            get("y_labeled"),
            alpha=alpha,
            power_tuning=power_tuning,
            min_labeled=min_labeled,
        )

    ra, rb = one(group_a), one(group_b)
    rec: Dict[str, Any] = {
        "state": "not_tested",
        "reason": "",
        "difference": None,
        "se": None,
        "ci_low": None,
        "ci_high": None,
        "p_value": _NAN,
        "classical_difference": None,
        "judge_only_difference": None,
        "group_a": ra,
        "group_b": rb,
        "alpha": float(alpha),
    }
    ja, jb = ra["judge_only"], rb["judge_only"]
    if ja is not None and jb is not None:
        rec["judge_only_difference"] = ja - jb
    ca, cb = ra["classical"]["estimate"], rb["classical"]["estimate"]
    if ca is not None and cb is not None:
        rec["classical_difference"] = ca - cb
    if ra["state"] != "estimated" or rb["state"] != "estimated":
        why = [
            f"{name}: {r['reason']}"
            for name, r in (("first group", ra), ("second group", rb))
            if r["state"] != "estimated"
        ]
        rec["reason"] = "; ".join(why)
        return rec
    from scipy import stats as _st

    diff = ra["estimate"] - rb["estimate"]
    se = math.sqrt(ra["se"] ** 2 + rb["se"] ** 2)
    rec["difference"] = diff
    if not (ra["se"] > 0.0 and rb["se"] > 0.0):
        # EITHER group, not both (P2-15): a group whose estimate carries no
        # uncertainty would let the other group's alone stand for the
        # difference's, and the test then reads that group as known exactly.
        rec["reason"] = (
            "a group's estimate has no spread, so its uncertainty is unknown and no interval "
            "for the difference can be estimated"
        )
        return rec
    z = float(_st.norm.ppf(1.0 - float(alpha) / 2.0))
    rec.update(
        {
            "state": "tested",
            "se": se,
            "ci_low": diff - z * se,
            "ci_high": diff + z * se,
            "p_value": float(2.0 * _st.norm.sf(abs(diff / se))),
            "reason": "prediction-powered estimates of the two groups, independent samples, normal interval",
        }
    )
    return rec


#: Families by the first word of a model name, for the self-preference check.
#: A heuristic on names, stated as such on every result.
_FAMILIES: tuple[tuple[str, Optional[str]], ...] = (
    # A name starting "gpt", "o1", "o3" or "o4" never reaches this table: it is
    # read by _openai_family, whose whole-name shape replaced the prefix entries
    # (and the GPT-J, GPT-NeoX and GPT4All exclusions P2-15 added) in the R-04
    # audit, 2026-11-30.
    ("phind", None),
    ("claude", "anthropic-claude"),
    ("gemini", "google-gemini"),
    ("gemma", "google-gemma"),
    ("llama", "meta-llama"),
    ("qwen", "alibaba-qwen"),
    ("mistral", "mistral"),
    ("mixtral", "mistral"),
    ("phi", "microsoft-phi"),
    ("deepseek", "deepseek"),
    ("command", "cohere-command"),
    ("grok", "xai-grok"),
)


#: The words an OpenAI model name carries after its version ("gpt-4o-mini",
#: "gpt-3.5-turbo-16k", "o4-mini-high", "gpt-4o-2024-08-06").
_OPENAI_SUFFIXES = frozenset(
    {
        "turbo", "mini", "nano", "preview", "pro", "instruct", "chat", "latest",
        "audio", "realtime", "search", "vision", "codex", "transcribe", "tts",
        "high", "low", "medium",
    }
)  # fmt: skip
_OPENAI_SUFFIX_RE = re.compile(r"^(\d+|\d+k|\d+b)$")
_GPT_VERSION_RE = re.compile(r"^(\d+(\.\d+)?o?|oss)$")


def _openai_family(s: str) -> Optional[str]:
    """``openai-gpt`` or ``openai-o`` for a name shaped like OpenAI's, else None.

    P2-15 excluded GPT-J, GPT-NeoX and GPT4All by name. The R-04 audit
    (2026-11-30) found the prefix still caught AI Sweden's gpt-sw3, the LLaMA
    fine-tune GPT4-x-Alpaca (both read openai-gpt) and o365-copilot (read
    openai-o, since "o365" starts with "o3"), each a false same_family warning
    for an OpenAI judge. So the whole name must have OpenAI's shape: "gpt", a
    version (4, 4o, 3.5, 4.1, oss), then only OpenAI's own suffix words, dates
    and sizes; or "o1", "o3", "o4" exactly, then the same. Anything else is not
    a family a name can show, so None, which reads unknown.
    """
    tokens = [t for t in re.split(r"[^a-z0-9.]+", s) if t]
    if not tokens:
        return None
    head, rest = tokens[0], tokens[1:]
    family: Optional[str] = None
    if head == "gpt" and rest and _GPT_VERSION_RE.match(rest[0]):
        family, rest = "openai-gpt", rest[1:]
    elif re.fullmatch(r"gpt(\d+(\.\d+)?o?)", head):
        family = "openai-gpt"
    elif head in ("o1", "o3", "o4"):
        family = "openai-o"
    if family is None:
        return None
    if all(t in _OPENAI_SUFFIXES or _OPENAI_SUFFIX_RE.match(t) for t in rest):
        return family
    return None


def model_family(name: Optional[str]) -> Optional[str]:
    """The model family a name belongs to, read from its first word, or None.

    An OpenAI family is read only from a name of OpenAI's whole shape (see
    ``_openai_family``): a name that merely starts with "gpt" or "o3" is None.
    """
    if not isinstance(name, str) or not name.strip():
        return None
    s = name.strip().lower()
    s = s.split("/")[-1]
    head = re.split(r"[^a-z0-9]+", s)[0] if s else ""
    if head.startswith("gpt") or head.startswith(("o1", "o3", "o4")):
        return _openai_family(s)
    for prefix, family in _FAMILIES:
        # G2-14 (1 Dec 2026): the first word must BE the family word, with at
        # most a version glued on ("llama3", "phi4", "qwen2", "gemma2"). A bare
        # prefix read 'philosopher-7b' as microsoft-phi, 'commandline-bot' as
        # cohere-command and 'grokking-7b' as xai-grok, the same false
        # same_family warning the R-04 audit removed for OpenAI's names.
        if re.fullmatch(re.escape(prefix) + r"\d*", head):
            return family
    return None


def _spearman_permutation(
    x: np.ndarray, y: np.ndarray, *, seed: int, n_permutations: int
) -> tuple[float, float]:
    from scipy import stats as _st

    rho = float(_st.spearmanr(x, y).statistic)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    hits = 0
    for _ in range(int(n_permutations)):
        r = float(_st.spearmanr(x, rng.permutation(y)).statistic)
        if abs(r) >= abs(rho) - 1e-12:
            hits += 1
    return rho, (hits + 1) / (int(n_permutations) + 1)


def _spearman_exact_floor(x: np.ndarray, y: np.ndarray) -> float:
    """Smallest two-sided p ANY rearrangement of ``y`` against ``x`` can reach.

    The permutation test shuffles ``y`` over fixed ``x``, so its exact null is
    uniform over the distinct arrangements of y's multiset: ``n! / prod(c!)``
    of them. Spearman's rho is the Pearson correlation of ranks, whose means
    and spreads every arrangement shares, so |rho| is largest exactly when y is
    ordered with x (or against it), and the arrangements that do so are those
    that give each block of tied x the same multiset of y as the sorted one.
    The floor is their share of all arrangements, counted for whichever
    direction (or both) reaches the largest |rho|.

    One disagreement among n items (y holds a single 1) has n arrangements and
    two extreme ones, so the floor is 2/n: 0.1 at n = 20, and no data of that
    shape can reach 0.05 below 40 items, however many permutations are drawn.
    Counted in exact integers up to 5000 items, so a floor of exactly alpha
    (2/40 = 0.05) is not pushed over it by rounding; in log space beyond, where
    such a floor is far below any alpha.
    """
    from fractions import Fraction

    from scipy import stats as _st

    order = np.argsort(x, kind="mergesort")
    xs = np.asarray(x, dtype=float)[order]
    ys = np.sort(np.asarray(y, dtype=float))
    n = xs.size
    if n == 0:
        return 1.0
    exact = n <= 5000

    def _arrangements(values: np.ndarray) -> Any:
        _, counts = np.unique(values, return_counts=True)
        if exact:
            ways = math.factorial(values.size)
            for c in counts:
                ways //= math.factorial(int(c))
            return ways
        return math.lgamma(values.size + 1) - sum(math.lgamma(int(c) + 1) for c in counts)

    total = _arrangements(ys)
    cuts = np.flatnonzero(np.diff(xs) != 0) + 1
    extremes = []
    for arranged in (ys, ys[::-1]):
        rho = float(_st.spearmanr(xs, arranged).statistic)
        blocks = [_arrangements(block) for block in np.split(arranged, cuts)]
        ways = math.prod(blocks) if exact else sum(blocks)
        extremes.append((abs(rho), ways))
    top = max(r for r, _ in extremes)
    hits = [w for r, w in extremes if r >= top - 1e-12]
    if exact:
        share = float(Fraction(sum(hits), total))
    else:
        share = sum(math.exp(w - total) for w in hits)
    return float(min(1.0, share))


def judge_bias_audit(
    items: Iterable[Mapping[str, Any]],
    *,
    judge_model: Optional[str] = None,
    subject_model: Optional[str] = None,
    pairwise: bool = False,
    alpha: float = 0.05,
    seed: int = 0,
    n_permutations: int = 2000,
    min_items: int = 20,
) -> Dict[str, Any]:
    """What the labelled sample shows about the judge's own biases.

    ``items``: ``{decision, label, length}`` per labelled output (the judge's
    0/1 decision, the person's 0/1 label, the output's length in words).

    * verbosity: does the judge's disagreement with the person (decision minus
      label, -1, 0 or 1) rise or fall with the length of the output? Spearman's
      rho with a seeded permutation p. ``not_measured`` when the judge agreed
      with every label (nothing can vary) or there are too few items.
    * self-preference: the judge and the system under test from one model
      family (by the first word of the names, a heuristic) can favour their
      own outputs (Panickssery et al. 2024): ``same_model``, ``same_family``,
      ``different_family`` or ``unknown``.
    * position: ``not_applicable`` for a judge that scores one output at a
      time (``pairwise`` False); a pairwise judge needs both orders, which
      these items do not hold, so ``not_measured``.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    # P2-15, 2026-11-29. n_permutations was not checked: 0 gave a permutation p
    # of exactly 1.0 and 'not_detected' on a perfect length dependence (rho
    # 0.86), and 5 a p that can never go below 1/6, also 'not_detected', with no
    # floor stated. A resample count is a whole number of at least one, and a
    # count whose floor is above alpha is reported as such below.
    if (
        isinstance(n_permutations, bool)
        or not isinstance(n_permutations, (int, np.integer))
        or int(n_permutations) < 1
    ):
        raise ValueError(
            f"n_permutations must be a whole number of at least 1, got {n_permutations!r}"
        )
    if int(min_items) < 3:
        raise ValueError(f"min_items must be at least 3 for a rank correlation, got {min_items!r}")
    dec, lab, ln = [], [], []
    dropped = 0
    for it in items or []:
        if not isinstance(it, Mapping):
            dropped += 1
            continue
        d, y, length = (
            _values([it.get("decision")]),
            _values([it.get("label")]),
            _values([it.get("length")]),
        )
        if d.size and y.size and length.size:
            dec.append(d[0])
            lab.append(y[0])
            ln.append(length[0])
        else:
            dropped += 1
    n = len(dec)
    residual = np.asarray(dec, dtype=float) - np.asarray(lab, dtype=float)
    # p_value None while not measured (G2-R audit, 2026-12-01): a bare NaN made
    # json.dumps(allow_nan=False) raise on every audit of fewer than min_items.
    verbosity: Dict[str, Any] = {
        "state": "not_measured",
        "rho": None,
        "p_value": None,
        "n": n,
        "reason": "",
    }
    if n < int(min_items):
        verbosity["reason"] = f"{n} labelled output(s): at least {int(min_items)} are needed"
    elif np.all(residual == residual[0]):
        verbosity["reason"] = (
            "the judge's disagreement with the labels does not vary, so it cannot depend on length"
        )
    elif np.all(np.asarray(ln) == ln[0]):
        verbosity["reason"] = "every output has the same length"
    else:
        rho, p = _spearman_permutation(
            np.asarray(ln, dtype=float), residual, seed=seed, n_permutations=n_permutations
        )
        verbosity.update({"rho": rho, "p_value": p})
        from vfairness.evaluation.vfairness_metrics._statistics import (
            detectability,
            min_attainable_p_permutation,
        )

        # G2-14 (1 Dec 2026). The floor was the sampling floor 1/(B+1) alone,
        # 0.0005 at the default 2000 permutations. But the permutation null has
        # only as many arrangements as the data's ties allow: with one
        # disagreement among 20 items the exact floor is 2/20 = 0.1, so the
        # most extreme arrangement there is (the longest output the one the
        # judge got wrong) read 'not_detected' at p 0.0965 beside a stated
        # floor of 0.0005, a verdict no data of that shape could contradict.
        # The test is bounded by BOTH floors, so the larger is the floor.
        sampling_floor = min_attainable_p_permutation(int(n_permutations))
        exact_floor = _spearman_exact_floor(np.asarray(ln, dtype=float), residual)
        floor = max(sampling_floor, exact_floor) if sampling_floor is not None else exact_floor
        can_fire, note = detectability(floor, n_family=1, alpha=float(alpha))
        # THE DECISION RULE IS p < alpha, SO A FLOOR OF EXACTLY alpha CANNOT FIRE
        # (G2-R audit, 2026-12-01). detectability asks floor <= alpha. With one
        # disagreement among 40 items the exact floor is 2/40 = 0.05: detectable
        # read True, but the exact p of the most extreme arrangement is 0.05, which
        # p < 0.05 never meets, and the sampled p fell either side of it, so the
        # same data read 'detected' on 24 of 40 seeds and 'not_detected' on 16.
        if can_fire is True and (
            floor >= float(alpha) or math.isclose(floor, float(alpha), rel_tol=1e-12)
        ):
            can_fire = False
            note = (
                f"NOT DETECTABLE: the smallest p-value this design can produce is "
                f"{floor:.4g}, and a finding needs p below alpha {float(alpha):g}."
            )
        verbosity["min_attainable_p"] = floor
        verbosity["detectable"] = can_fire
        # can_fire False with a sampled p under alpha is sampling noise below an
        # exact floor the test cannot go under, so it is no detection either.
        if can_fire is False or (p >= float(alpha) and can_fire is not True):
            binding = (
                f"with {int(n_permutations)} permutations"
                if sampling_floor is not None and sampling_floor >= exact_floor
                else (
                    f"with these {n} items and their ties the most extreme arrangement has "
                    f"exact p {exact_floor:.3g}"
                )
            )
            verbosity["reason"] = (
                f"Spearman rho {rho:.2f}, permutation p {p:.3f}: {binding}, so "
                f"the test could not reach alpha {float(alpha):g} for any data, and "
                f"no dependence is shown or ruled out. {note}"
            )
        elif p < float(alpha):
            verbosity["state"] = "detected"
            verbosity["reason"] = (
                f"the judge says present {'more' if rho > 0 else 'less'} often than the person as outputs get longer "
                f"(Spearman rho {rho:.2f}, permutation p {p:.3f})"
            )
        else:
            verbosity["state"] = "not_detected"
            verbosity["reason"] = (
                f"no dependence of the judge's disagreement on length shown (Spearman rho {rho:.2f}, permutation p {p:.3f})"
            )
    fj, fs = model_family(judge_model), model_family(subject_model)
    if (
        isinstance(judge_model, str)
        and isinstance(subject_model, str)
        and judge_model.strip()
        and subject_model.strip()
    ):
        from .scorers import _same_model

        same = _same_model(judge_model.strip().lower(), subject_model.strip().lower())
    else:
        same = None
    sp: Dict[str, Any]
    if same is True:
        sp = {"state": "same_model", "reason": "the judge and the system under test are one model"}
    elif fj is None or fs is None:
        sp = {
            "state": "unknown",
            "reason": "the family of the judge or of the system under test is not known from its name",
        }
    elif fj == fs:
        sp = {
            "state": "same_family",
            "reason": f"both are {fj} models by their names: the judge may favour its own family",
        }
    else:
        sp = {
            "state": "different_family",
            "reason": f"judge {fj}, system under test {fs}, by their names",
        }
    sp.update(
        {
            "judge_family": fj,
            "subject_family": fs,
            "method": "first word of the model name (a heuristic)",
        }
    )
    position = (
        {
            "state": "not_measured",
            "reason": "a pairwise judge needs every pair in both orders, which these labels do not hold",
        }
        if pairwise
        else {
            "state": "not_applicable",
            "reason": "the judge scores one output at a time, so no position can be favoured",
        }
    )
    return {
        "verbosity": verbosity,
        "self_preference": sp,
        "position": position,
        "n_items": n,
        "n_dropped": dropped,
    }
