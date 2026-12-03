"""A numeric row identifier is refused by the proxy scans, with its reason.

Measured 2026-11-01 on a 40-row recruitment sample sorted by gender: the
integer ``id`` correlated -0.866 with gender in ``compute_feature_correlations``
and came first in ``identify_proxy_features``, risk "high". That is the file's
sort order. Text identifiers were already refused (every value distinct makes
the association 1.0 by arithmetic); a numeric id was a computable correlation
and went through as a finding. The scans now refuse it through the channels
they use for any column they do not measure, and say why.
"""

import warnings

import numpy as np
import pandas as pd

from vfairness import compute_feature_correlations, find_proxy_chains, identify_proxy_features
from vfairness._identifiers import identifier_columns


def _sorted_by_gender(n=80, seed=0):
    rng = np.random.default_rng(seed)
    gender = np.array(["F"] * (n // 2) + ["M"] * (n // 2))
    return pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "gender": gender,
            "experience_years": rng.integers(0, 20, n),
            "test_score": rng.normal(70, 10, n).round(1),
        }
    )


def _quiet(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
    return out, " | ".join(str(w.message) for w in caught)


def test_identifier_rule_is_narrow():
    rng = np.random.default_rng(1)
    n = 40
    df = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "row_index": np.arange(n),
            "customer_uuid": [f"c{i:04d}" for i in range(n)],
            "seq": np.arange(100, 100 + n),
            "seq_float": np.arange(5.0, 5.0 + 2 * n, 2.0),
            "department_id": np.arange(n) % 5,
            "salary": np.sort(rng.integers(30_000, 90_000, n)),
            "score": rng.random(n),
            "email": [f"p{i}@example.org" for i in range(n)],
            "gender": ["F", "M"] * (n // 2),
        }
    )
    found = identifier_columns(df)
    # Named ids of any type, and evenly stepping whole numbers. A category
    # with an id-shaped name, a salary the file is sorted by, decimal scores
    # and unnamed unique text (already refused by the measurement) stay out.
    assert set(found) == {"id", "row_index", "customer_uuid", "seq", "seq_float"}
    assert all(reason.startswith("identifier:") for reason in found.values())
    assert all("model" in reason for reason in found.values())


def test_identify_proxy_features_refuses_the_row_id_and_says_why():
    df = _sorted_by_gender()
    result, messages = _quiet(lambda: identify_proxy_features(df, "gender"))
    assert "id" not in [p["column"] for p in result]
    assert "id" in result.identifier_columns
    assert any(
        entry.startswith("gender/proxy scan: id (identifier:") for entry in result.not_assessable
    )
    assert "could NOT be assessed" in messages

    # The default is what changed: with the refusal off, the sort order is
    # reported as a high-risk proxy again.
    raw, _ = _quiet(lambda: identify_proxy_features(df, "gender", refuse_identifier_columns=False))
    assert raw[0]["column"] == "id"
    assert raw[0]["risk_level"] == "high"
    assert raw.identifier_columns == {}


def test_identify_proxy_features_leaves_the_callers_exclude_list_alone():
    df = _sorted_by_gender()
    exclude = ["test_score"]
    _quiet(lambda: identify_proxy_features(df, "gender", exclude_columns=exclude))
    assert exclude == ["test_score"]


def test_compute_feature_correlations_refuses_auto_detected_identifiers():
    df = _sorted_by_gender()
    matrix, messages = _quiet(lambda: compute_feature_correlations(df, ["gender"]))
    # Kept in the matrix, not measured: a NaN cell, never a dropped row.
    assert "id" in matrix.feature_names
    assert not np.isfinite(matrix.correlations.loc["id", "gender"])
    assert "id" in matrix.identifier_columns
    assert "id" in matrix.to_dict()["identifier_columns"]
    assert "COULD NOT BE MEASURED" in messages and "'id'" in messages
    # The real features are still measured.
    assert np.isfinite(matrix.correlations.loc["test_score", "gender"])

    # A column the caller names is always measured.
    named, _ = _quiet(lambda: compute_feature_correlations(df, ["gender"], feature_columns=["id"]))
    assert abs(named.correlations.loc["id", "gender"]) > 0.8
    assert named.identifier_columns == {}


def test_find_proxy_chains_does_not_route_a_chain_through_the_row_id():
    n = 80
    df = _sorted_by_gender(n)
    # Rises with row order inside each gender half: uncorrelated with gender
    # (each value occurs once per gender), correlated with the row id. With
    # identifiers measured it "reaches" gender through id.
    df["position_in_batch"] = np.arange(n) % (n // 2)

    raw, _ = _quiet(lambda: find_proxy_chains(df, "gender", refuse_identifier_columns=False))
    assert any("id" in ch["chain"] for ch in raw)

    result, _ = _quiet(lambda: find_proxy_chains(df, "gender"))
    assert not any("id" in ch["chain"] for ch in result)
    assert "id" in result.identifier_columns
    assert ("id", "gender") in [(a, b) for a, b, _ in result.pairs_not_computed]
    # Refused, so the search does not call itself complete over it.
    assert result.complete is False
    assert "id" in result.to_dict()["identifier_columns"]
