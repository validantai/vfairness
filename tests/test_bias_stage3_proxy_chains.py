"""F12: the find_proxy_chains that Pulse, the MCP server and
``vfairness.find_proxy_chains`` call is the type-aware, tested search.

Two functions carried the name. The fixed one in
``preprocessing.bias_detection.proxy`` measures each link with a type-aware
association and a permutation test (G-24); the top-level one in
``feature_engineering.correlation`` measured Pearson r on category CODES with
no test, so an unordered link whose codes happen to carry no linear trend was
never seen. The top-level one now delegates.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import vfairness
from vfairness.preprocessing.bias_detection import proxy as typed


def _frame(n: int = 3000, agreement: float = 0.72, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    race = rng.choice(np.array(["a", "b", "c"], dtype=object), n)
    school = np.where(rng.random(n) < np.where(race == "b", 0.2, 0.8), "s_b", "s_a")
    club = np.where(rng.random(n) < agreement, school, np.where(school == "s_a", "s_b", "s_a"))
    return pd.DataFrame(
        {
            "race": race,
            "school": school.astype(object),
            "club": np.where(club == "s_a", "k_x", "k_y").astype(object),
            "noise": rng.normal(size=n),
        }
    )


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def test_an_unordered_link_is_found_by_the_top_level_function():
    df = _frame()
    # The link the old measure could not see: school's codes carry no linear
    # trend in race's codes.
    codes = [pd.Categorical(df[c]).codes for c in ("school", "race")]
    assert abs(float(np.corrcoef(*codes)[0, 1])) < 0.1
    res = _quiet(lambda: vfairness.find_proxy_chains(df, "race"))
    chains = [list(c["chain"]) for c in res]
    assert ["club", "school", "race"] in chains
    c = res[0]
    assert all(q is not None and q < 0.05 for q in c["link_adjusted_pvalues"])
    assert res.n_chains_found == len(res) and res.truncated is False
    assert res.link_family_sizes["direct"] >= 3
    assert res.to_dict()["link_family_sizes"] == res.link_family_sizes


def test_the_top_level_function_returns_what_the_tested_search_returns():
    df = _frame(seed=1)
    top = _quiet(lambda: vfairness.find_proxy_chains(df, "race"))
    ref = _quiet(lambda: typed.find_proxy_chains(df, "race"))
    assert [c["chain"] for c in top] == [c["chain"] for c in ref]
    assert [c["correlations"] for c in top] == [c["correlations"] for c in ref]


def test_no_chain_is_reported_where_none_was_planted():
    res = _quiet(lambda: vfairness.find_proxy_chains(_frame(agreement=0.5, seed=2), "race"))
    assert [c["chain"] for c in res if c["chain"][0] == "club"] == []


def test_pulse_and_the_mcp_server_read_the_tested_search():
    from vfairness.mcp import tools

    out = _quiet(lambda: tools.detect_proxies(_frame(seed=3), ["race"]))
    chains = out["proxy_chains"]["race"]
    assert any(c["chain"] == ["club", "school", "race"] for c in chains)
    assert all("link_pvalues" in c for c in chains)
    from vfairness.operations.pulse import orchestrator as o

    pulse = _quiet(lambda: o._proxies(_frame(seed=3), ["race"]))
    assert ["club", "school", "race"] in [c["path"] for c in pulse["chains"]]


def test_the_coverage_record_of_the_top_level_function_is_kept():
    df = _frame(seed=4)
    df.insert(0, "row_id", np.arange(len(df)))
    res = _quiet(lambda: vfairness.find_proxy_chains(df, "race", max_chain_length=3))
    assert "row_id" in res.identifier_columns
    assert res.depths_not_searched == [3]
    assert res.complete is False
    assert all("row_id" not in c["chain"] for c in res)
    missing = _quiet(lambda: vfairness.find_proxy_chains(df, "nope"))
    assert missing.protected_attribute_present is False and list(missing) == []
