"""G-16: the labelled population against everyone decided on, and bounds on what selection hides."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection.selection import (
    SELECTION_IPW_ASSUMPTION,
    selection_diagnostics,
)


def _population(seed: int, n: int = 4000, group_effect: float = -1.0, x_effect: float = 1.5):
    """No population gap: the outcome depends on x only, and x not on the group.

    Selection depends on x and on the group (B held back), so among the
    selected B needs a higher x and shows a HIGHER favourable rate: a gap the
    population does not have.
    """
    rng = np.random.default_rng(seed)
    g = rng.choice(["A", "B"], n)
    x = rng.normal(size=n)
    noise = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-x))).astype(int)
    s = rng.random(n) < 1 / (1 + np.exp(-(0.3 + x_effect * x + group_effect * (g == "B"))))
    df = pd.DataFrame(
        {"g": g, "x": x, "noise": noise, "sel": s.astype(int), "y": np.where(s, y, np.nan)}
    )
    return df, y, g


def test_planted_collider_is_warned_and_the_weighted_estimate_recovers_the_population():
    df, y, g = _population(3)
    res = selection_diagnostics(
        df, protected_attributes=["g"], selected="sel", outcome="y", n_bootstrap=100
    )
    assert res["status"] == "measured"
    a = res["attributes"]["g"]
    assert a["collider"]["warning"] is True
    assert [d["feature"] for d in a["collider"]["outcome_related_features_driving_selection"]] == [
        "x"
    ]
    assert a["selection_by_group"]["pvalue"] < 1e-6
    d = a["differences"][0]
    # The labelled rows show a gap that is not in the population ...
    assert d["labelled"]["excludes_zero"] is True
    # ... the worst-case bounds do not identify its sign ...
    assert d["bounds"]["sign_identified"] is False
    # ... and the weighted estimate, whose assumption holds here, covers the truth.
    truth = y[g == d["group"]].mean() - y[g == d["reference_group"]].mean()
    lo, hi = d["weighted"]["ci"]
    assert lo <= truth <= hi
    assert d["weighted"]["assumption"] == SELECTION_IPW_ASSUMPTION
    for lab, gi in a["groups"].items():
        balance = {b["feature"]: b for b in gi["feature_balance"]}
        assert balance["x"]["imbalanced"] is True
        assert balance["noise"]["imbalanced"] is False


def test_bounds_always_contain_the_population_rate():
    for seed in range(5):
        df, y, g = _population(seed, n=1500)
        res = selection_diagnostics(
            df, protected_attributes=["g"], selected="sel", outcome="y", n_bootstrap=0
        )
        for lab, gi in res["attributes"]["g"]["groups"].items():
            true_rate = y[g == lab].mean()
            assert gi["bounds"]["lower"] <= true_rate <= gi["bounds"]["upper"]
            assert gi["bounds"]["lower_ci"] <= gi["bounds"]["lower"]
            assert gi["bounds"]["upper_ci"] >= gi["bounds"]["upper"]
            share = gi["labelled_share"]["value"]
            assert gi["bounds"]["upper"] - gi["bounds"]["lower"] == pytest.approx(1 - share)


def test_random_selection_stays_quiet():
    warned = 0
    runs = 40
    for seed in range(runs):
        rng = np.random.default_rng(1000 + seed)
        n = 1000
        g = rng.choice(["A", "B"], n)
        x = rng.normal(size=n)
        y = (rng.random(n) < 1 / (1 + np.exp(-x))).astype(int)
        s = rng.random(n) < 0.5
        df = pd.DataFrame({"g": g, "x": x, "sel": s, "y": np.where(s, y, np.nan)})
        res = selection_diagnostics(
            df, protected_attributes=["g"], selected="sel", outcome="y", n_bootstrap=0
        )
        warned += int(res["attributes"]["g"]["collider"]["warning"])
    # Expected at most alpha = 0.05 of runs; 5 of 40 is beyond Monte Carlo error.
    assert warned <= 5


def test_selection_on_the_group_alone_is_no_collider():
    df, _y, _g = _population(7, x_effect=0.0)
    res = selection_diagnostics(
        df, protected_attributes=["g"], selected="sel", outcome="y", n_bootstrap=0
    )
    c = res["attributes"]["g"]["collider"]
    assert c["selection_depends_on_group"] is True
    assert c["warning"] is False


def test_selection_on_an_outcome_feature_alone_is_no_collider():
    # x drives selection and relates to the outcome, but the group does not
    # enter selection: no common effect of group and outcome, no warning.
    df, _y, _g = _population(9, group_effect=0.0)
    res = selection_diagnostics(
        df, protected_attributes=["g"], selected="sel", outcome="y", n_bootstrap=0
    )
    c = res["attributes"]["g"]["collider"]
    assert [d["feature"] for d in c["outcome_related_features_driving_selection"]] == ["x"]
    assert c["selection_depends_on_group"] is False
    assert c["warning"] is False


def test_missing_outcome_can_be_read_as_not_selected_only_when_confirmed():
    df, _y, _g = _population(1, n=1200)
    frame = df.drop(columns=["sel"])
    refused = selection_diagnostics(frame, protected_attributes=["g"], selected=None, outcome="y")
    assert refused["status"] == "could_not_check"
    assert "missing_outcome_means_unselected" in refused["reason"]
    read = selection_diagnostics(
        frame,
        protected_attributes=["g"],
        selected=None,
        outcome="y",
        missing_outcome_means_unselected=True,
        n_bootstrap=0,
    )
    assert read["status"] == "measured"
    assert read["selection_basis"].startswith("missing outcome read as not selected")
    declared = selection_diagnostics(
        df, protected_attributes=["g"], selected="sel", outcome="y", n_bootstrap=0
    )
    assert read["n_selected"] == declared["n_selected"]


def test_refusals_and_declared_direction():
    df, _y, _g = _population(2, n=800)
    everyone = df.assign(sel=1, y=df["y"].fillna(0))
    res = selection_diagnostics(everyone, protected_attributes=["g"], selected="sel", outcome="y")
    assert res["status"] == "could_not_check" and "every row is selected" in res["reason"]
    bad = df.assign(sel=np.where(df["sel"] == 1, "maybe", "no"))
    res = selection_diagnostics(bad, protected_attributes=["g"], selected="sel", outcome="y")
    assert res["status"] == "could_not_check"
    text = df.assign(y=df["y"].map({1.0: "repaid", 0.0: "default"}))
    res = selection_diagnostics(text, protected_attributes=["g"], selected="sel", outcome="y")
    assert res["status"] == "could_not_check" and "declared" in res["reason"]
    res = selection_diagnostics(
        text,
        protected_attributes=["g"],
        selected="sel",
        outcome="y",
        favourable_values={"y": "repaid"},
        n_bootstrap=0,
    )
    assert res["status"] == "measured" and res["direction_basis"] == "declared"
    yes_no = df.assign(sel=np.where(df["sel"] == 1, "Yes", "No"))
    res = selection_diagnostics(
        yes_no, protected_attributes=["g"], selected="sel", outcome="y", n_bootstrap=0
    )
    assert res["status"] == "measured"
    missing = selection_diagnostics(
        df, protected_attributes=["region"], selected="sel", outcome="y"
    )
    assert missing["status"] == "could_not_check"
    with pytest.raises(ConfigurationError):
        selection_diagnostics(
            df, protected_attributes=["g"], selected="sel", outcome="y", confidence_level=1.5
        )


def test_selected_rows_without_an_outcome_are_counted_not_used():
    df, _y, _g = _population(4, n=1000)
    df.loc[df.index[:20], "sel"] = 1
    df.loc[df.index[:20], "y"] = np.nan
    res = selection_diagnostics(
        df, protected_attributes=["g"], selected="sel", outcome="y", n_bootstrap=0
    )
    assert res["n_selected_without_outcome"] >= 1
    total = sum(gi["n"] for gi in res["attributes"]["g"]["groups"].values())
    assert total == len(df) - res["n_selected_without_outcome"]


# --- Pulse: a selection block when labels are partly missing --------------------


def test_pulse_selection_block_reports_bounds_without_a_weighted_estimate():
    from vfairness.operations.pulse.orchestrator import _selection_block

    df, y, g = _population(5, n=2000)
    df["decision"] = (df["x"] > 0).astype(int)
    work = df.drop(columns=["sel"])
    out = _selection_block(work, ["g"], "decision", "y", True, False, 20)
    assert out["available"] is True
    assert out["rowsUnlabelled"] == int(work["y"].isna().sum())
    attr = out["perAttribute"][0]
    assert attr["colliderWarning"] is True
    assert "x" in attr["colliderFeatures"]
    for grp in attr["groups"]:
        true_rate = y[g == grp["group"]].mean()
        assert grp["bounds"]["lower"] <= true_rate <= grp["bounds"]["upper"]
    assert "weighted" not in str(attr["differences"])
    assert "decision" not in attr["colliderFeatures"]


def test_pulse_selection_block_is_absent_when_every_row_is_labelled():
    from vfairness.operations.pulse.orchestrator import _selection_block

    df, _y, _g = _population(6, n=500)
    full = df.assign(y=df["y"].fillna(0)).drop(columns=["sel"])
    assert _selection_block(full, ["g"], "x", "y", True, False, 20)["available"] is False
    assert _selection_block(full, ["g"], "x", None, False, False, 20)["available"] is False


def test_pulse_selection_block_reads_the_flipped_polarity():
    from vfairness.operations.pulse.orchestrator import _selection_block

    df, _y, _g = _population(8, n=1500)
    work = df.drop(columns=["sel"])
    plain = _selection_block(work, ["g"], "decision", "y", True, False, 20)
    flipped = _selection_block(work, ["g"], "decision", "y", True, True, 20)
    a = {r["group"]: r for r in plain["perAttribute"][0]["groups"]}
    b = {r["group"]: r for r in flipped["perAttribute"][0]["groups"]}
    for grp in a:
        assert a[grp]["labelledRate"]["value"] + b[grp]["labelledRate"]["value"] == pytest.approx(
            1.0
        )


# --- full_audit: report.selection ------------------------------------------------


def test_full_audit_reports_selection_when_a_column_is_named():
    import warnings

    from vfairness.preprocessing.bias_detection import BiasDetector

    df, _y, _g = _population(3)
    df["decision"] = (df["x"] > 0.5).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        det = BiasDetector(df, ["g"], label_column="y", prediction_column="decision")
        rep = det.full_audit(selection_column="sel")
        off = det.full_audit()
    assert rep.selection["status"] == "measured"
    assert rep.selection["features_used"] == ["noise", "x"]
    assert rep.selection["attributes"]["g"]["collider"]["warning"] is True
    assert any("recorded only for selected cases" in r for r in rep.recommendations)
    assert rep.to_dict()["selection"]["status"] == "measured"
    assert off.selection["status"] == "not_run"
    assert not any("recorded only for selected cases" in r for r in off.recommendations)
