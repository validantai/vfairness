"""Build a causal skeleton from a raw dataset for the Pulse causal view.

Produces an OVERVIEW graph (not every edge): protected attribute(s) ->
suspected proxy mediators -> outcome, classifying each path as

  * direct      : protected -> outcome
  * indirect    : protected -> proxy -> outcome (the fairness-mediation case)

No 'confounding' path class is produced here: distinguishing a confounder
from a mediator needs causal structure this observational overview does
not have. Confounder-style reasoning lives in the DoWhy identifiability
enrichment (``identified``) and in the domain-template DAG below.

Pure pandas/numpy so the overview ALWAYS renders. If `dowhy`+`networkx`
are available the GML is additionally handed to
``vfairness.operations.causal.identify.identify_paths`` for a formal
identifiability verdict; otherwise we fall back to the structural reading.

Strength is the library's one association estimator (``_association``):
bias-corrected Cramer's V (Bergsma 2013) for two categorical columns, the
correlation ratio (corrected for its number of levels) for a number against a
category, and |corr| for two numbers, the family the proxy detector uses. Edges below a small floor are
dropped so the graph stays an overview, per the product spec ("not all of them
listed").
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_PROXY_MIN = 0.20  # Cramer's V / |r| at/above => meaningful mediator
_DIRECT_MIN = 0.10  # protected-to-outcome association floor for showing
# a DIRECT path edge (deliberately lower than
# _PROXY_MIN so a weak but real direct signal still
# renders in the overview)
_MAX_PROXIES = 4  # overview, not every column
#: Fewer overlapping non-null rows than this and no association can be
#: measured at all. Named rather than inline so the refusal is greppable.
_MIN_OVERLAP = 10


def _assoc(a: pd.Series, b: pd.Series) -> Optional[float]:
    """Association strength in [0,1], or None when it could not be measured.

    Cramer's V, or |corr| if both numeric.

    READINESS-6, 2026-09-10. Every one of the five refusals below returned
    ``0.0``, and 0.0 in this function means "measured, and these two are
    UNRELATED". That is a finding, and it is the finding that decides whether a
    proxy edge is drawn at all:

        if _assoc(df[p], df[f]) >= _PROXY_MIN:   # draw the edge

    So a candidate proxy that could not be assessed, because it is constant, or
    all-null, or has fewer than ten overlapping rows, was silently absent from
    the causal graph, indistinguishable from one that was measured and found
    unrelated. Measured on this repo before the change: a constant column, an
    all-null column and an 8-row overlap all returned exactly 0.0, while two
    genuinely independent normals returned 0.0649. The unmeasurable cases scored
    BETTER than the honest one.

    The overview sentence made it worse. With no proxies found it read "No
    strong proxy mediators detected; any disparity is a more direct effect of
    the protected attribute(s)", which asserts a positive conclusion about where
    a disparity comes from. Over columns that were never assessed, that sentence
    is built out of nothing.

    None is the third state. Callers must exclude it from edge decisions AND
    count it, so the overview can say what it did not look at.

    ONE ESTIMATOR WITH THE LIBRARY (P2 audit, 2026-11-29). This computed an
    uncorrected Cramer's V over a crosstab of the values as text, for every
    pair that was not two numbers. Plain V is biased upward by the number of
    levels: an independent 60-level column over 300 rows read 0.42 against
    the protected attribute and 0.46 against the outcome and was drawn as a
    proxy path; and a number against a category was crosstabbed value by
    value. It is now ``_association``'s statistic: Bergsma's bias-corrected V
    for two categories, |corr| for two numbers, and for a number against a
    category the correlation ratio with the same kind of correction (epsilon
    squared: eta squared less the share ``k - 1`` levels explain by chance),
    because the plain ratio of that 60-level column against a 0/1 outcome
    read 0.46 on independent data.
    """
    from vfairness._association import _statistic, aligned_pair

    av, bv, an, bn = aligned_pair(a, b)
    if len(av) < _MIN_OVERLAP:
        return None
    if av.nunique() < 2 or bv.nunique() < 2:
        # A constant column has no variance, so no association is defined.
        # It is NOT a measured absence of association.
        return None
    stat = _statistic(av, bv, an, bn)
    if stat is None:
        return None
    v = float(stat[0])
    if not math.isfinite(v):
        return None
    if an != bn:
        k = int((bv if an else av).nunique())
        n = len(av)
        if n <= k:
            return None
        eta2 = v * v
        v = math.sqrt(max(0.0, eta2 - (k - 1) / (n - k) * (1.0 - eta2)))
    return float(min(1.0, v))


@dataclass
class CausalSkeleton:
    nodes: List[Dict[str, str]] = field(default_factory=list)
    edges: List[Dict[str, Any]] = field(default_factory=list)
    paths: List[Dict[str, str]] = field(default_factory=list)
    gml: str = ""
    overview: str = ""
    identified: Optional[List[Dict[str, Any]]] = None  # DoWhy verdicts if avail
    #: Candidate features whose association could NOT be measured (constant,
    #: all-null, or fewer than `_MIN_OVERLAP` overlapping rows). They are absent
    #: from the graph because nothing was measured about them, which is a
    #: different claim from being absent because they were measured and found
    #: unrelated. READINESS-6, 2026-09-10.
    unassessed: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": self.nodes,
            "edges": self.edges,
            "paths": self.paths,
            "overview": self.overview,
            "identified": self.identified,
            "unassessed": self.unassessed,
        }


def build_causal_skeleton(
    df: pd.DataFrame,
    protected: List[str],
    outcome: str,
    candidate_features: Optional[List[str]] = None,
) -> CausalSkeleton:
    """Construct the overview causal graph + path classification."""
    sk = CausalSkeleton()
    prot = [p for p in protected if p in df.columns]
    if not prot or outcome not in df.columns:
        sk.overview = "Not enough structure to draw a causal overview."
        return sk

    # Identifiers (ids, names, raw DOB, near-unique columns) are never causal
    # mediators -- reuse the Phase-1 canonical identifier logic so the causal
    # view and the protected-attribute prep agree.
    from vfairness.preprocessing.protected_binning import (
        _MAX_GROUP_CARDINALITY,
        _is_dob,
        _is_identifier_name,
    )

    def _is_named_id(c: str) -> bool:
        return bool(_is_identifier_name(c) or _is_dob(c))

    def _is_near_unique(c: str) -> bool:
        """A different value on nearly every row, read as an identifier.

        A CONTINUOUS NUMBER IS NOT AN IDENTIFIER (P2 audit, 2026-11-29). Every
        column with more than the group cardinality and at least half its
        values distinct was dropped here, so income, the textbook proxy, was
        never assessed and never listed as unassessed, and the overview then
        said "No strong proxy mediators detected; any disparity is a more
        direct effect of the protected attribute(s)" on data whose decision
        was a pure function of income. A number is measured (correlation),
        unless it is a row counter (consecutive integers, one per row).
        """
        s = df[c]
        nun = s.nunique(dropna=True)
        if not (nun > _MAX_GROUP_CARDINALITY and nun / max(1, len(df)) >= 0.5):
            return False
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            v = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            if len(v) == 0 or not np.all(v == np.round(v)):
                return False
            return bool(nun == len(v) and v.max() - v.min() + 1 == nun)
        return True

    near_unique: List[str] = []
    if candidate_features:
        feats = list(candidate_features)
    else:
        feats = []
        for c in df.columns:
            if c in set(prot) | {outcome} or _is_named_id(c):
                continue
            if _is_near_unique(c):
                # Not measured, so never inside a claim of absence: listed as
                # unassessed below, beside the unmeasurable columns.
                near_unique.append(c)
                continue
            feats.append(c)
    y = df[outcome]

    for p in prot:
        sk.nodes.append({"id": p, "kind": "protected", "label": p})
    sk.nodes.append({"id": outcome, "kind": "outcome", "label": outcome})

    proxies: List[Tuple[str, float, float]] = []
    # Protected attributes some assessed candidate could not be measured
    # against (G2 audit, 2026-12-01). A candidate measured on one attribute
    # used to count as assessed, so a zip code that fully carries race, with
    # race recorded on 9 rows, sat inside "any disparity is a more direct
    # effect" although zip against race was never measured. The attribute is
    # listed in ``unassessed`` and no absence is claimed for it.
    unassessed_attrs: List[str] = []
    for f in feats:
        # Association with ANY protected attr and with the outcome.
        #
        # READINESS-6: `max(..., default=0.0)` over values that could be None.
        # An unmeasurable pair used to score 0.0 and be silently dropped, so a
        # candidate proxy nobody could assess looked exactly like one that was
        # assessed and cleared. Measure over what was MEASURED, and record the
        # rest instead of discarding it.
        per_attr = {p: _assoc(df[p], df[f]) for p in prot}
        prot_values = [v for v in per_attr.values() if v is not None]
        a_out = _assoc(df[f], y)
        if not prot_values or a_out is None:
            sk.unassessed.append(f)
            continue
        for p, v in per_attr.items():
            if v is None and p not in unassessed_attrs:
                unassessed_attrs.append(p)
        a_prot = max(prot_values)
        if a_prot >= _PROXY_MIN and a_out >= _PROXY_MIN:
            proxies.append((f, a_prot, a_out))
    proxies.sort(key=lambda t: t[1] * t[2], reverse=True)
    proxies = proxies[:_MAX_PROXIES]
    sk.unassessed.extend(near_unique)
    n_candidates = len(feats) + len(near_unique)
    unassessed_feats = list(sk.unassessed)
    sk.unassessed.extend(unassessed_attrs)
    attr_gap = (
        f" Association with {', '.join(unassessed_attrs)} could not be measured "
        f"(fewer than {_MIN_OVERLAP} rows overlap a candidate feature, or the "
        f"attribute is constant there), so a proxy path carrying "
        f"{'it' if len(unassessed_attrs) == 1 else 'them'} would not show here."
        if unassessed_attrs
        else ""
    )

    # The protected attributes a proxy path runs FROM: those with a measured edge
    # into a proxy feature, in the order given (G2-R audit, 2026-12-01). The
    # overview joined every protected attribute, so on data where sex was
    # constant and only race reached the outcome through zip it said "reachable
    # from sex, race through zip" and then "Association with sex could not be
    # measured". A source is named only when its edge was measured.
    proxy_sources: List[str] = []
    for f, ap, ao in proxies:
        sk.nodes.append({"id": f, "kind": "proxy", "label": f})
        for p in prot:
            strength = _assoc(df[p], df[f])
            if strength is not None and strength >= _PROXY_MIN:
                if p not in proxy_sources:
                    proxy_sources.append(p)
                sk.edges.append(
                    {
                        "source": p,
                        "target": f,
                        "kind": "indirect",
                        "strength": round(strength, 2),
                    }
                )
        sk.edges.append(
            {"source": f, "target": outcome, "kind": "indirect", "strength": round(ao, 2)}
        )

    # Direct path: protected still associates with outcome on its own.
    for p in prot:
        d = _assoc(df[p], y)
        if d is not None and d >= _DIRECT_MIN:
            sk.edges.append(
                {"source": p, "target": outcome, "kind": "direct", "strength": round(d, 2)}
            )
            sk.paths.append(
                {
                    "path": f"{p} -> {outcome}",
                    "kind": "direct",
                    "reading": f'"{p}" still relates to the outcome even setting '
                    "proxies aside: a direct disparity signal.",
                }
            )
    for f, ap, ao in proxies:
        # `max(key=...)` over a key that can be None raises on comparison. Every
        # feature in `proxies` has at least one measured protected association by
        # construction, so rank on those and never on a stand-in value.
        src = max(prot, key=lambda p: _assoc(df[p], df[f]) or -1.0)
        sk.paths.append(
            {
                "path": f"{src} -> {f} -> {outcome}",
                "kind": "indirect",
                "reading": f'"{f}" carries "{src}" into the outcome; removing '
                f'"{src}" alone would not remove this path.',
            }
        )

    if proxies:
        sk.overview = (
            f"{len(proxies)} proxy path(s) found: the outcome is reachable "
            f"from {', '.join(p for p in prot if p in proxy_sources)} through "
            f"{', '.join(f for f, _, _ in proxies)}. "
            "Indirect (proxy) paths are why dropping a protected column does "
            "not make a model fair."
        )
        if unassessed_feats:
            sk.overview += (
                f" {len(unassessed_feats)} further candidate feature(s) could not be "
                f"assessed and may carry paths this overview does not show: "
                f"{', '.join(unassessed_feats[:_MAX_PROXIES])}"
                f"{', ...' if len(unassessed_feats) > _MAX_PROXIES else ''}."
            )
        sk.overview += attr_gap
    elif n_candidates == 0:
        # G2 audit, 2026-12-01: a plain protected + decision upload has no
        # column a proxy path could run through, so no search happened and the
        # "more direct effect" sentence was a conclusion over zero pairs.
        sk.overview = (
            "No candidate feature to assess: the data holds only the protected "
            "attribute(s) and the outcome, so no proxy path was searched for. This "
            "is NOT a finding that no proxy exists, and it says nothing about where "
            "a disparity comes from."
        )
    elif unassessed_feats and len(unassessed_feats) == n_candidates:
        # READINESS-6, 2026-09-10. NOT the sentence below. Every candidate
        # feature was unmeasurable, so "no strong proxy mediators detected"
        # would report a search that never happened, and the clause after the
        # semicolon asserts positively where a disparity COMES FROM. That is a
        # conclusion drawn from zero measurements, on the surface a reader
        # trusts most.
        why = (
            f"each is constant, entirely missing, or overlaps the outcome on "
            f"fewer than {_MIN_OVERLAP} rows"
            if not near_unique
            else (
                f"each is constant, entirely missing, overlaps the outcome on "
                f"fewer than {_MIN_OVERLAP} rows, or holds a different value on "
                f"nearly every row"
            )
        )
        sk.overview = (
            f"No proxy path could be assessed: association could not be measured "
            f"for any of the {len(unassessed_feats)} candidate feature(s) "
            f"({', '.join(unassessed_feats[:_MAX_PROXIES])}"
            f"{', ...' if len(unassessed_feats) > _MAX_PROXIES else ''}), because "
            f"{why}. This is NOT a finding that no proxy exists, and it says "
            f"nothing about where a disparity comes from."
        )
    elif unassessed_feats or unassessed_attrs:
        # NO ABSENCE CLAIMED OVER A COLUMN NOBODY MEASURED (P2 audit,
        # 2026-11-29). The sentence below asserts where a disparity comes from,
        # and with candidates left unassessed that assertion covers them too.
        # The same holds for an attribute no candidate was measured against.
        n_assessed = n_candidates - len(unassessed_feats)
        further = (
            f" {len(unassessed_feats)} further candidate feature(s) could not be "
            f"assessed ({', '.join(unassessed_feats[:_MAX_PROXIES])}"
            f"{', ...' if len(unassessed_feats) > _MAX_PROXIES else ''})."
            if unassessed_feats
            else ""
        )
        sk.overview = (
            f"No strong proxy mediator among the {n_assessed} assessed candidate "
            f"feature(s).{further}{attr_gap} This is not a finding that any disparity "
            f"is a direct effect of the protected attribute(s)."
        )
    else:
        sk.overview = (
            "No strong proxy mediators detected; any disparity is a more "
            "direct effect of the protected attribute(s)."
        )

    # GML for the formal identifier (optional enrichment).
    lines = ["graph [", "  directed 1"]
    ids = {n["id"]: i for i, n in enumerate(sk.nodes)}
    for nid, i in ids.items():
        lines.append(f'  node [ id {i} label "{nid}" ]')
    for e in sk.edges:
        if e["source"] in ids and e["target"] in ids:
            lines.append(f"  edge [ source {ids[e['source']]} target {ids[e['target']]} ]")
    lines.append("]")
    sk.gml = "\n".join(lines)

    try:
        from vfairness.operations.causal.identify import identify_paths

        res = identify_paths(sk.gml, treatments=prot, outcomes=[outcome])
        sk.identified = res.to_dict().get("paths") if hasattr(res, "to_dict") else None
    except Exception:
        sk.identified = None  # DoWhy/networkx absent -> structural reading only

    return sk


# DOMAIN-TEMPLATE DAG (read-only, defensible)
#
# Causal discovery from observational data is unreliable (Spirtes et al.
# 2000). The spec asks for a TEMPLATE that is instantiated with the user's
# actual columns -- something to edit (in the Navigator), not argue with.
# Edges are TYPED: legitimate (job-relevant -> decision), direct (protected
# -> decision, problematic), proxy (protected -> proxy -> decision),
# indirect (protected -> legitimate mediator -> decision). Nodes are placed
# from the column-role typology (E2) -- one source of truth.

_DAG_DOMAINS = {
    "hiring": {"qual": "qualifications & skills", "decision": "hiring decision"},
    "lending": {"qual": "creditworthiness signals", "decision": "credit decision"},
    "healthcare": {"qual": "clinical need", "decision": "care / risk decision"},
    "justice": {"qual": "case facts", "decision": "risk decision"},
    "education": {"qual": "academic record", "decision": "admission decision"},
    "insurance": {"qual": "actuarial risk", "decision": "underwriting decision"},
}
_DAG_ALIASES = {
    "employment": "hiring",
    "recruitment": "hiring",
    "recruiting": "hiring",
    "credit": "lending",
    "loan": "lending",
    "finance": "lending",
    "health": "healthcare",
    "medical": "healthcare",
    "recidivism": "justice",
    "criminal": "justice",
    "admissions": "education",
}


def domain_dag_template(
    domain: str,
    schema_roles: Dict[str, Any],
) -> Dict[str, Any]:
    """Template-instantiated, typed, read-only DAG for the domain.

    Args:
        domain: domain tag (hiring / lending / ...)
        schema_roles: the dict from classify_column_roles (E2). Uses its
            buckets: protected, proxy_candidates, job_relevant, model_output.

    Returns {available, domain, nodes, edges, legend, note}. nodes carry
    `kind` (protected|proxy|legitimate|decision); edges carry typed `kind`
    (legitimate|direct|proxy|indirect) + a plain `reading`. Never raises.

    A protected -> proxy edge is drawn only where the proxy screen measured
    that pair: the role's evidence names the attribute and the association.
    A candidate flagged by its name alone gets its proxy path as a hypothesis
    (``measured`` False), and no attribute is said to be encoded in it.
    """
    try:
        key = str(domain or "").strip().lower()
        key = _DAG_ALIASES.get(key, key)
        meta = _DAG_DOMAINS.get(key)
        if not meta or not isinstance(schema_roles, dict):
            return {"available": False, "reason": "No domain template for this domain."}
        protected = list(schema_roles.get("protected") or [])[:6]
        proxies = list(schema_roles.get("proxy_candidates") or [])[:6]
        legit = list(schema_roles.get("job_relevant") or [])[:6]
        outs = list(schema_roles.get("model_output") or [])
        decision = outs[0] if outs else meta["decision"]
        if not protected and not legit:
            return {
                "available": False,
                "reason": "Not enough classified columns to instantiate the domain template.",
            }
        # R-06 audit (2026-11-30): every candidate got the edge
        # "<protected[0]> is encoded in <x>.", so a zip tied to race alone read
        # "sex is encoded in zip_code" and a postcode flagged by its name alone,
        # associated with nothing, read the same. Only the pairs the screen
        # measured are links now.
        measured: Dict[str, Any] = {}
        for r in schema_roles.get("roles") or []:
            if not isinstance(r, dict) or r.get("role") != "proxy_candidate":
                continue
            ev = r.get("evidence") or {}
            attr, assoc = ev.get("protected_attribute"), ev.get("correlation")
            if (
                attr in protected
                and isinstance(assoc, (int, float))
                and not isinstance(assoc, bool)
                and math.isfinite(assoc)
            ):
                measured[str(r.get("column"))] = (attr, float(assoc))
        nodes, edges = [], []
        nodes.append({"id": decision, "kind": "decision", "label": decision})
        for p in protected:
            nodes.append({"id": p, "kind": "protected", "label": p})
            edges.append(
                {
                    "source": p,
                    "target": decision,
                    "kind": "direct",
                    "reading": f"Direct discrimination path: {p} "
                    f"influencing the {meta['decision']} on its own "
                    f"is not legally defensible.",
                }
            )
        for f in legit:
            nodes.append({"id": f, "kind": "legitimate", "label": f})
            edges.append(
                {
                    "source": f,
                    "target": decision,
                    "kind": "legitimate",
                    "reading": f"Legitimate: {f} is a "
                    f"{meta['qual']} factor and may justifiably drive "
                    f"the decision.",
                }
            )
        for x in proxies:
            nodes.append({"id": x, "kind": "proxy", "label": x})
            link = measured.get(x)
            if link is None:
                edges.append(
                    {
                        "source": x,
                        "target": decision,
                        "kind": "proxy",
                        "measured": False,
                        "reading": f"Possible proxy path (a hypothesis, not "
                        f"measured): {x} is the kind of column that often "
                        f"stands in for a protected attribute, but no "
                        f"association with a protected attribute was "
                        f"measured for it here.",
                    }
                )
                continue
            attr, assoc = link
            edges.append(
                {
                    "source": x,
                    "target": decision,
                    "kind": "proxy",
                    "measured": True,
                    "reading": f"Proxy path: {x} is associated with {attr} in "
                    f"this data, so it can carry discrimination indirectly "
                    f"even if {attr} is removed.",
                }
            )
            edges.append(
                {
                    "source": attr,
                    "target": x,
                    "kind": "indirect",
                    "measured": True,
                    "association": assoc,
                    "reading": f"{x} is associated with {attr} in this data "
                    f"(association {assoc:.2f}, measured by the proxy "
                    f"screen).",
                }
            )
        return {
            "available": True,
            "domain": key,
            "nodes": nodes,
            "edges": edges,
            "legend": {
                "legitimate": "job-relevant -> decision (acceptable)",
                "direct": "protected -> decision (problematic)",
                "proxy": "protected -> stand-in -> decision (hidden)",
                "indirect": "protected -> legitimate mediator -> decision",
            },
            "note": (
                "Template instantiated with your columns, not learned "
                "from the data (observational causal discovery is "
                "unreliable). Edit it in the full assessment."
            ),
        }
    except Exception as e:  # noqa: BLE001
        return {"available": False, "reason": f"DAG template error: {e}"}
