"""Slices of unstructured data where a model does worse, confirmed on held-out rows (G-42).

Hidden stratification (Oakden-Rayner et al., CHIL 2020): a model can do well
on average and badly on a coherent subset nobody labelled, such as one
dialect, one topic or one kind of photograph. Slice discovery looks for such
subsets in an embedding space. This module reimplements the design of Domino
(Eyuboglu et al., ICLR 2022; the Apache-2.0 code was read as a method source,
nothing is copied) on scikit-learn:

1. The rows are split into a discovery half and a held-out half, stratified
   by group, with a seed.
2. On the discovery half, a Gaussian mixture with diagonal covariances is
   fitted over the embeddings (reduced by PCA) joined with the error or score.
   The error column is repeated ``error_weight`` times, which under diagonal
   covariances weights its log-likelihood term by that factor, the way Domino
   weights the label and prediction terms; so the mixture prefers components
   that are coherent in the embedding AND in the error.
3. A slice is a mixture component, and a row belongs to the slice whose
   component is most likely given its EMBEDDING ALONE (the error dimensions
   are marginalised out). Membership of a held-out row therefore never reads
   that row's error, so the held-out reading is not circular.
4. Slices are ranked by their lift on the discovery half (mean error or score
   in the slice minus the rest, in the harmful direction). The top
   ``n_candidates`` with a positive lift and enough rows are tested on the
   held-out half (one-sided Welch test of a positive lift), with
   Benjamini-Hochberg across the candidates. Only those slices are reported as
   confirmed: users form wrong hypotheses from discovered slices (Johnson et
   al., HCOMP 2023), so a slice that does not hold up on rows it has not seen
   is not a finding.

Each slice comes with its size, its group composition (share of each group in
the slice against its share overall) and example items (the members most
typical of the slice). No plain-language description of a slice is generated:
the D5 or HypotheSAEs designs would need an LLM whose descriptions pass the
judge check of G-38, which has no human labels yet. The result says so.
"""

from __future__ import annotations

import math
import numbers
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

__all__ = ["discover_text_slices"]

_LIMITS = [
    "A slice is a region of the embedding space, not a named population: its meaning has "
    "to be read from its example items, and the group composition is descriptive.",
    "The embedding decides what can be found: a failure the embedding does not separate "
    "from the rest cannot be found as a slice.",
    "Only slices confirmed on held-out rows are findings; a slice not confirmed is not "
    "evidence that the model serves that region well, and finding no slice is not evidence "
    "that no such region exists.",
    "The held-out lift is read on half of the data, so small slices are tested with little power.",
]

DESCRIPTION_STATUS = (
    "not generated: plain-language slice descriptions need an LLM whose descriptions pass "
    "the judge check of G-38, which has no human labels yet"
)


def _not_checked(reason: str, **extra: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "status": "could_not_check",
        "method": "error_aware_gaussian_mixture",
        "reason": reason,
        "slices": [],
        "confirmed": [],
        "n_confirmed": 0,
        "description_status": DESCRIPTION_STATUS,
    }
    out.update(extra)
    return out


def _bh(pvalues: List[float]) -> List[float]:
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    out = [1.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, pvalues[i] * m / rank)
        out[i] = running
    return out


def _welch_one_sided(inside: np.ndarray, outside: np.ndarray, confidence: float) -> Dict[str, Any]:
    """Lift = mean(inside) - mean(outside) with a two-sided Welch interval and
    the one-sided p-value of a positive lift."""
    from scipy import stats

    n1, n2 = len(inside), len(outside)
    m1, m2 = float(inside.mean()), float(outside.mean())
    v1 = float(inside.var(ddof=1)) / n1
    v2 = float(outside.var(ddof=1)) / n2
    lift = m1 - m2
    se = math.sqrt(v1 + v2)
    if not se > 0:
        return {"lift": lift, "ci": None, "pvalue": None, "df": None}
    df = (v1 + v2) ** 2 / (v1**2 / (n1 - 1) + v2**2 / (n2 - 1))
    q = float(stats.t.ppf(0.5 + confidence / 2, df))
    p = float(stats.t.sf(lift / se, df))
    return {"lift": lift, "ci": [lift - q * se, lift + q * se], "pvalue": p, "df": float(df)}


def _split(groups: np.ndarray, holdout: float, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask of held-out rows, stratified by group."""
    held = np.zeros(len(groups), dtype=bool)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        rng.shuffle(idx)
        held[idx[: int(round(len(idx) * holdout))]] = True
    return held


def discover_text_slices(
    embeddings: Any,
    errors_or_scores: Sequence[Any],
    groups: Optional[Sequence[Any]] = None,
    *,
    k: int = 12,
    seed: int = 0,
    holdout: float = 0.5,
    higher_is_worse: bool = True,
    error_weight: int = 1,
    max_dims: int = 32,
    n_candidates: int = 5,
    min_slice_size: int = 30,
    alpha: float = 0.05,
    confidence_level: float = 0.95,
    items: Optional[Sequence[Any]] = None,
    n_examples: int = 5,
) -> Dict[str, Any]:
    """Find regions of an embedding space where errors or scores are worse,
    and keep only those confirmed on held-out rows.

    Args:
        embeddings: Array of shape (n, d), one embedding per item (a prompt,
            an output, a transcript, an image). The caller computes them.
        errors_or_scores: Per item, a 0/1 error indicator or a numeric score.
        groups: Per item, the group (for the composition of each slice).
            Optional; the split is stratified by it when given.
        k: Number of mixture components (candidate slices).
        seed: Seed of the split, the PCA and the mixture.
        holdout: Share of rows held out for confirmation.
        higher_is_worse: Whether a higher error or score is the harmful
            direction (True for errors; say so explicitly for scores).
        error_weight: How many times the standardised error column enters the
            mixture (its log-likelihood weight; 1 joins it once).
        max_dims: PCA components kept from the embeddings.
        n_candidates: How many slices with a positive discovery lift are
            tested on the held-out rows (the family size for the correction).
        min_slice_size: Fewest held-out rows a slice needs to be tested, and
            fewest discovery rows to be a candidate.
        alpha: Level of the Benjamini-Hochberg adjusted p-values.
        confidence_level: Level of the held-out lift interval.
        items: Optional per-row items (texts or ids) to return as examples.
        n_examples: Examples per slice.

    Returns:
        ``{status measured|could_not_check, reason, method, n_rows,
        n_rows_used, n_rows_dropped, measure, higher_is_worse, split{...},
        embedding{dims_in, pca_components, explained_variance}, mixture{k,
        error_weight, converged}, overall{discovery_mean, holdout_mean},
        slices[{id, stage confirmed|not_confirmed|not_tested|not_a_candidate,
        reason, n, n_discovery, n_holdout, rows (positions in the input),
        discovery{mean, rest_mean, lift},
        holdout{mean, rest_mean, lift, lift_ci, test, df, pvalue,
        adjusted_pvalue}, groups{g: {n, share, share_overall, ratio}},
        examples[{row, item}], description}], confirmed[ids], n_confirmed,
        family_size, correction, alpha, confidence_level, statement, limits,
        description_status}``. Lifts are signed so that a positive lift is
        worse whatever ``higher_is_worse`` says.
    """
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture

    if not (0 < alpha < 1 and 0 < confidence_level < 1):
        return _not_checked("alpha and confidence_level must lie strictly between 0 and 1")
    if not 0.2 <= holdout <= 0.8:
        return _not_checked("holdout must lie between 0.2 and 0.8")
    if not (isinstance(k, numbers.Integral) and k >= 2):
        return _not_checked("k must be an integer of at least 2")
    if error_weight < 1 or n_candidates < 1 or min_slice_size < 5 or max_dims < 1:
        return _not_checked(
            "error_weight, n_candidates and max_dims must be at least 1, min_slice_size at least 5"
        )
    try:
        X = np.asarray(embeddings, dtype=float)
        y = np.asarray(errors_or_scores, dtype=float)
    except (TypeError, ValueError):
        return _not_checked("embeddings and errors_or_scores must be numeric")
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        return _not_checked("embeddings must be (n, d) and errors_or_scores length n")
    n = X.shape[0]
    if groups is not None and len(groups) != n:
        return _not_checked("groups must have one entry per row")
    if items is not None and len(items) != n:
        return _not_checked("items must have one entry per row")
    g_all = (
        np.array(["all"] * n, dtype=object)
        if groups is None
        else np.array([None if gi is None else str(gi) for gi in groups], dtype=object)
    )
    ok = np.all(np.isfinite(X), axis=1) & np.isfinite(y) & (g_all != None)  # noqa: E711
    rows = np.flatnonzero(ok)
    base: Dict[str, Any] = {
        "method": "error_aware_gaussian_mixture",
        "design": "Domino (Eyuboglu et al., ICLR 2022), reimplemented on scikit-learn",
        "n_rows": n,
        "n_rows_used": int(ok.sum()),
        "n_rows_dropped": int(n - ok.sum()),
        "higher_is_worse": bool(higher_is_worse),
        "alpha": alpha,
        "confidence_level": confidence_level,
        "limits": list(_LIMITS),
        "description_status": DESCRIPTION_STATUS,
    }
    X, y, g = X[ok], y[ok], g_all[ok]
    binary = bool(np.all((y == 0) | (y == 1)))
    base["measure"] = "error (0/1)" if binary else "score"
    if len(y) < 2 * min_slice_size * 2:
        return _not_checked(
            f"too few usable rows ({len(y)}) for slices of at least {min_slice_size} rows "
            "on both halves",
            **base,
        )
    if float(np.std(y)) == 0.0:
        return _not_checked("errors_or_scores do not vary, so no slice can be worse", **base)
    harm = y if higher_is_worse else -y

    rng = np.random.default_rng(seed)
    held = _split(g, holdout, rng)
    disc = ~held
    base["split"] = {
        "method": "random, stratified by group" if groups is not None else "random",
        "holdout": holdout,
        "seed": seed,
        "discovery_rows": int(disc.sum()),
        "holdout_rows": int(held.sum()),
    }

    n_comp = int(min(max_dims, X.shape[1], int(disc.sum()) - 1))
    pca = PCA(n_components=n_comp, random_state=seed).fit(X[disc])
    Z = pca.transform(X)
    z_sd = Z[disc].std(axis=0)
    z_sd[z_sd == 0] = 1.0
    Z = (Z - Z[disc].mean(axis=0)) / z_sd
    e = (harm - harm[disc].mean()) / harm[disc].std()
    F = np.column_stack([Z] + [e] * int(error_weight))
    gmm = GaussianMixture(
        n_components=int(k),
        covariance_type="diag",
        random_state=seed,
        reg_covar=1e-4,
        n_init=1,
        max_iter=300,
    ).fit(F[disc])
    base["embedding"] = {
        "dims_in": int(X.shape[1]),
        "pca_components": n_comp,
        "explained_variance": float(np.sum(pca.explained_variance_ratio_)),
    }
    base["mixture"] = {
        "k": int(k),
        "error_weight": int(error_weight),
        "covariance": "diagonal",
        "converged": bool(gmm.converged_),
    }

    # Membership from the embedding alone: the error dimensions marginalised.
    mu = gmm.means_[:, :n_comp]
    var = gmm.covariances_[:, :n_comp]
    logp = (
        np.log(gmm.weights_)[None, :]
        - 0.5 * np.sum(np.log(2 * np.pi * var), axis=1)[None, :]
        - 0.5 * (((Z[:, None, :] - mu[None, :, :]) ** 2) / var[None, :, :]).sum(axis=2)
    )
    member = np.argmax(logp, axis=1)
    typicality = logp[np.arange(len(member)), member] - np.logaddexp.reduce(logp, axis=1)

    base["overall"] = {
        "discovery_mean": float(y[disc].mean()),
        "holdout_mean": float(y[held].mean()),
    }
    groups_overall = {lab: float(np.mean(g == lab)) for lab in sorted(set(g.tolist()))}
    slices: List[Dict[str, Any]] = []
    for c in range(int(k)):
        m = member == c
        md, mh = m & disc, m & held
        entry: Dict[str, Any] = {
            "id": f"slice-{c}",
            "n": int(m.sum()),
            "n_discovery": int(md.sum()),
            "n_holdout": int(mh.sum()),
            "rows": [int(rows[i]) for i in np.flatnonzero(m)],
            "description": None,
        }
        if md.sum() > 0 and (disc & ~m).sum() > 0:
            dm, dr = float(y[md].mean()), float(y[disc & ~m].mean())
            lift = (dm - dr) if higher_is_worse else (dr - dm)
            entry["discovery"] = {"mean": dm, "rest_mean": dr, "lift": lift}
        else:
            entry["discovery"] = {"mean": None, "rest_mean": None, "lift": None}
        if m.sum() > 0:
            entry["groups"] = {
                lab: {
                    "n": int(np.sum(g[m] == lab)),
                    "share": float(np.mean(g[m] == lab)),
                    "share_overall": groups_overall[lab],
                    "ratio": float(np.mean(g[m] == lab)) / groups_overall[lab],
                }
                for lab in groups_overall
            }
            top = np.flatnonzero(m)[np.argsort(-typicality[m], kind="stable")][:n_examples]
            entry["examples"] = [
                {"row": int(rows[i]), "item": None if items is None else items[int(rows[i])]}
                for i in top
            ]
        else:
            entry["groups"] = {}
            entry["examples"] = []
        slices.append(entry)

    ranked = sorted(
        (s for s in slices if s["discovery"]["lift"] is not None),
        key=lambda s: -s["discovery"]["lift"],
    )
    candidates = []
    for s in ranked:
        if len(candidates) >= n_candidates:
            break
        if s["discovery"]["lift"] <= 0:
            break
        if s["n_discovery"] < min_slice_size:
            continue
        candidates.append(s)
    cand_ids = {s["id"] for s in candidates}
    tested: List[Dict[str, Any]] = []
    for s in slices:
        c = int(s["id"].split("-")[1])
        m = member == c
        mh, rest = m & held, held & ~m
        if s["id"] not in cand_ids:
            s["stage"] = "not_a_candidate"
            s["reason"] = (
                "no positive lift on the discovery rows"
                if (s["discovery"]["lift"] or 0) <= 0
                else "outside the top candidates or too few discovery rows"
            )
            continue
        if mh.sum() < min_slice_size or rest.sum() < min_slice_size:
            s["stage"] = "not_tested"
            s["reason"] = f"fewer than {min_slice_size} held-out rows in the slice or the rest"
            continue
        w = _welch_one_sided(harm[mh], harm[rest], confidence_level)
        s["holdout"] = {
            "mean": float(y[mh].mean()),
            "rest_mean": float(y[rest].mean()),
            "lift": w["lift"],
            "lift_ci": w["ci"],
            "test": "welch_t_one_sided",
            "df": w["df"],
            "pvalue": w["pvalue"],
        }
        if w["pvalue"] is None:
            s["stage"] = "not_tested"
            s["reason"] = "no variation in the held-out rows"
            continue
        tested.append(s)
    adjusted = _bh([s["holdout"]["pvalue"] for s in tested])
    for s, adj in zip(tested, adjusted):
        s["holdout"]["adjusted_pvalue"] = adj
        if adj < alpha and s["holdout"]["lift"] > 0:
            s["stage"] = "confirmed"
            s["reason"] = None
        else:
            s["stage"] = "not_confirmed"
            s["reason"] = "the held-out lift was not shown after the correction"
    order = {"confirmed": 0, "not_confirmed": 1, "not_tested": 2, "not_a_candidate": 3}
    slices.sort(key=lambda s: (order[s["stage"]], -(s["discovery"]["lift"] or -math.inf), s["id"]))
    confirmed = [s["id"] for s in slices if s["stage"] == "confirmed"]
    base.update(
        {
            "status": "measured",
            "reason": None,
            "slices": slices,
            "confirmed": confirmed,
            "n_confirmed": len(confirmed),
            "family_size": len(tested),
            "correction": "benjamini_hochberg",
        }
    )
    if confirmed:
        base["statement"] = (
            f"{len(confirmed)} slice(s) of the embedding space did worse on held-out rows "
            "than the rest after the correction; read each from its example items and its "
            "group composition."
        )
    else:
        base["statement"] = (
            "No slice found on the discovery rows was confirmed on the held-out rows; this is "
            "not evidence that no such region exists."
        )
    return base
