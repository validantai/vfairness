"""Causal Modeling roles read into detection (G-26b).

An analyst who sorted variables into roles (confounder, mediator, legitimate)
in a causal model, and may have run a mediation analysis there, passes both to
``BiasDetector(causal_roles=...)``. The audit then attaches to each outcome
disparity:

* the stored mediation of that attribute and outcome, as direct and indirect
  shares of its total effect with the E-value of the direct effect (read as
  given, never recomputed);
* the gap split into direct, indirect and spurious parts by the declared roles
  (``operations.causal.role_decomposition.decompose_disparity_by_roles``);

and marks each proxy finding on a variable declared legitimate, or a resolving
mediator, as "resolving, declared": reported, never cleared.

Shape of ``causal_roles``::

    {"variables": [{"name" or "column", "role", "resolving", "legitimacy_basis"}],
     "mediation": [{"treatment", "outcome", "mediator", "treatment_value",
                    "control_value", "total_effect", "natural_direct_effect",
                    "natural_indirect_effect", "proportion_mediated", "ran_at"}]}

A variable typed ``legitimate`` is read as a resolving mediator: a pathway the
analyst declared acceptable.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd

ROLES = ("confounder", "mediator", "legitimate", "proxy", "outcome", "protected", "intersectional")
#: Most outcome disparities decomposed in one audit (each refits two models per resample).
MAX_DECOMPOSITIONS = 20
DECOMPOSITION_BOOTSTRAP = 400


def _num(x: Any) -> Optional[float]:
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _parse_causal_roles(
    causal_roles: Optional[Mapping[str, Any]], df: pd.DataFrame, protected: Sequence[str]
) -> Optional[Dict[str, Any]]:
    """Roles by column, declared-legitimate columns with their basis, and mediation rows.

    Entries that do not name a column of ``df`` or carry an unknown role are listed
    under ``ignored`` with the reason, never dropped silently. None when not given.
    """
    if causal_roles is None:
        return None
    if not isinstance(causal_roles, Mapping):
        raise TypeError("causal_roles must be a mapping with 'variables' and 'mediation'")
    roles: Dict[str, Dict[str, Any]] = {}
    legitimate: Dict[str, str] = {}
    ignored: List[Dict[str, Any]] = []
    for v in causal_roles.get("variables") or []:
        if not isinstance(v, Mapping):
            ignored.append({"entry": str(v), "reason": "not a mapping"})
            continue
        col = v.get("column") or v.get("name")
        role = v.get("role")
        if not isinstance(col, str) or col not in df.columns:
            ignored.append({"entry": str(col), "reason": "not a column of the frame"})
            continue
        if role not in ROLES:
            ignored.append({"entry": col, "reason": f"unknown role {role!r}"})
            continue
        resolving = v.get("resolving") is True or role == "legitimate"
        roles[col] = {"role": role, "resolving": resolving}
        if col in protected:
            continue
        if role == "legitimate" or (resolving and role == "mediator"):
            basis = v.get("legitimacy_basis")
            what = "a legitimate variable" if role == "legitimate" else "a resolving mediator"
            legitimate[col] = f"declared {what} in the causal model" + (
                f" ({basis})" if isinstance(basis, str) and basis.strip() else ""
            )
    mediation: List[Dict[str, Any]] = []
    for m in causal_roles.get("mediation") or []:
        if not isinstance(m, Mapping):
            ignored.append({"entry": str(m), "reason": "not a mapping"})
            continue
        names = [m.get("treatment"), m.get("outcome"), m.get("mediator")]
        if all(isinstance(x, str) and x in df.columns for x in names):
            mediation.append(dict(m))
        else:
            ignored.append(
                {
                    "entry": str(names),
                    "reason": "a mediation row whose columns are not all in the frame",
                }
            )
    return {
        "roles": roles,
        "legitimate": legitimate,
        "mediation": mediation,
        "ignored": ignored,
        "confounders": [c for c, r in roles.items() if r["role"] == "confounder"],
        "mediators": [c for c, r in roles.items() if r["role"] in ("mediator", "legitimate")],
        "resolving": [
            c
            for c, r in roles.items()
            if r["role"] in ("mediator", "legitimate") and r["resolving"]
        ],
    }


def _mediation_reading(df: pd.DataFrame, m: Mapping[str, Any]) -> Dict[str, Any]:
    """One stored mediation row as direct and indirect shares, with the direct effect's E-value."""
    from vfairness.operations.causal.graph_tests import e_value_for_estimate

    te = _num(m.get("total_effect"))
    nde = _num(m.get("natural_direct_effect"))
    nie = _num(m.get("natural_indirect_effect"))
    out: Dict[str, Any] = {
        "mediator": m.get("mediator"),
        "treatment_value": m.get("treatment_value"),
        "control_value": m.get("control_value"),
        "total_effect": te,
        "direct_effect": nde,
        "indirect_effect": nie,
        "proportion_mediated": _num(m.get("proportion_mediated")),
        "ran_at": m.get("ran_at") if isinstance(m.get("ran_at"), str) else None,
        "direct_share": None,
        "indirect_share": None,
        "source": "stored causal model mediation; not recomputed by this audit",
    }
    if te is not None and abs(te) > 1e-12:
        out["direct_share"] = nde / te if nde is not None else None
        out["indirect_share"] = nie / te if nie is not None else None
    else:
        out["shares_reason"] = (
            "the total effect is zero or was not computed, so no share is defined"
        )
    t_col = str(m.get("treatment"))
    tv, cv = m.get("treatment_value"), m.get("control_value")
    if tv is not None and cv is not None:
        t = df[t_col].astype(str).map({str(tv): 1, str(cv): 0})
    else:
        t = pd.to_numeric(df[t_col], errors="coerce")
    # Without a contrast the stored effect is for one step up in an attribute that
    # holds numbers: per_step reads a two-valued coding such as -1/1 as its groups.
    out["e_value_direct"] = e_value_for_estimate(
        nde, df[str(m.get("outcome"))], t, per_step=tv is None or cv is None
    )
    return out


def _causal_roles_reading(
    df: pd.DataFrame,
    parsed: Optional[Dict[str, Any]],
    disparities: Sequence[Any],
    proxies: Sequence[Any],
    favourable_values: Mapping[str, Any],
    *,
    random_state: int = 0,
    n_bootstrap: int = DECOMPOSITION_BOOTSTRAP,
) -> Dict[str, Any]:
    """The roles' reading on every outcome disparity and proxy finding of one audit."""
    if parsed is None:
        return {"status": "not_run", "reason": "no causal_roles were given"}
    from vfairness.operations.causal.role_decomposition import decompose_disparity_by_roles

    Z, W, R = parsed["confounders"], parsed["mediators"], parsed["resolving"]
    findings: List[Dict[str, Any]] = []
    seen = set()
    skipped = 0
    for f in disparities:
        dtype = getattr(getattr(f, "disparity_type", None), "value", None)
        focal = getattr(f, "disadvantaged_group", None)
        ref = getattr(f, "reference_group", None) or getattr(f, "privileged_group", None)
        if dtype != "outcome" or focal is None or ref is None:
            continue
        attr, outcome = str(f.protected_attribute), str(f.feature)
        key = (attr, outcome, str(focal), str(ref))
        if key in seen:
            continue
        seen.add(key)
        entry: Dict[str, Any] = {
            "attribute": attr,
            "outcome": outcome,
            "focal_group": str(focal),
            "reference_group": str(ref),
            "mediation": [
                _mediation_reading(df, m)
                for m in parsed["mediation"]
                if m.get("treatment") == attr and m.get("outcome") == outcome
            ],
        }
        z = [c for c in Z if c not in (attr, outcome)]
        w = [c for c in W if c not in (attr, outcome)]
        if not z and not w:
            entry["role_decomposition"] = {
                "status": "not_run",
                "reason": "no confounder or mediator is declared for this attribute and outcome",
            }
        elif len(findings) >= MAX_DECOMPOSITIONS:
            skipped += 1
            entry["role_decomposition"] = {
                "status": "not_run",
                "reason": f"only the first {MAX_DECOMPOSITIONS} outcome gaps are decomposed in one audit",
            }
        else:
            entry["role_decomposition"] = decompose_disparity_by_roles(
                df,
                outcome,
                attr,
                confounders=z,
                mediators=w,
                resolving=[c for c in R if c in w],
                focal=focal,
                reference=ref,
                favourable_value=favourable_values.get(outcome),
                n_bootstrap=n_bootstrap,
                random_state=random_state,
            )
        findings.append(entry)
    proxy_rows = []
    for p in proxies:
        feat = str(getattr(p, "feature", ""))
        if feat in parsed["roles"]:
            proxy_rows.append(
                {
                    "attribute": str(getattr(p, "protected_attribute", "")),
                    "feature": feat,
                    "causal_role": parsed["roles"][feat]["role"],
                    "resolving_declared": feat in parsed["legitimate"],
                    "basis": parsed["legitimate"].get(feat),
                }
            )
    return {
        "status": "measured",
        "roles": parsed["roles"],
        "confounders": Z,
        "mediators": W,
        "resolving": R,
        "legitimate": parsed["legitimate"],
        "ignored": parsed["ignored"],
        "findings": findings,
        "decompositions_skipped": skipped,
        "proxies": proxy_rows,
        "statement": (
            "Each outcome gap is split by the declared roles; the split is only as right as the "
            "roles. A proxy on a variable declared legitimate is reported as resolving, declared, "
            "not cleared."
        ),
    }
