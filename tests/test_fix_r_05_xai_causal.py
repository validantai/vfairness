"""R-05 fix wave: what the re-audit of the XAI writer, explainers and causal ops proved.

Every defect below was reproduced by running it before the fix; each test names
what it measured and carries a healthy control, so a guard that refuses
everything cannot pass this file.

* ``LinearShapExplainer.explain_local`` broadcast a one-value instance across a
  three-feature model and published three attributions with
  ``attributions_complete`` True.
* ``Explanation.to_db_row`` (and the counterfactual row) wrote a could-not-check
  NaN as a bare float, so the strict JSON transport raised and
  ``SupabaseWriter.write_explanations`` lost every healthy row in the batch.
* ``CausalFairnessGraph`` read a two-outcome graph with one outcome cut off as
  traced and clean (severity 'info'), and ``json.dumps(summary())`` raised on a
  numpy integer variable name.
* ``e_value_from_risk_ratio`` returned inf for a finite ratio above about 1.34e154.
* ``ToolBiasAuditor.analyze_tool_calls`` raised a bare TypeError on a trace with
  no tool; ``_explain_feature_analysis`` graded a report with no proxy screen
  'info' with "0 proxy variable(s) detected".
* Pins for two held grades: the SupabaseWriter credential refusal and
  ``xai.worker.runner.main`` forwarding exit status 4.
"""

from __future__ import annotations

import json
import math
import sys
import types
import warnings

import numpy as np
import pandas as pd
import pytest

# --------------------------------------------------------------------------- LinearShap width

shap = pytest.importorskip("shap")

from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402

from vfairness.xai.explainers.shap_adapter import LinearShapExplainer  # noqa: E402

_K = dict(subject_id="s", model_hash="m", data_hash="d")


def _data(n_features: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(120, n_features))
    y = (X[:, 0] + 0.2 * rng.normal(size=120) > 0).astype(int)
    return X, y


@pytest.mark.parametrize("n_features", [3, 5])
@pytest.mark.parametrize("kind", ["logistic", "linear"])
@pytest.mark.parametrize(
    "x",
    [
        1.0,
        [1.0],
        [[1.0]],
        np.float64(1.0),
        np.array([1.0]),
        [1.0, 0.0],
        [1.0, 0.0, 0.0, 2.0, 1.0, 3.0],
    ],
    ids=["scalar", "row1", "matrix1", "np-scalar", "array1", "two", "six"],
)
def test_an_instance_of_the_wrong_width_is_refused_not_broadcast(n_features, kind, x):
    """Measured before the fix on a 3-feature LogisticRegression: x=1.0, [1.0]
    and [[1.0]] each returned attributions income 4.30244, age 0.11860, zip
    -0.06825 (coef * (1.0 - background mean)) with attributions_complete True,
    for two features the caller never supplied. Wider and narrower rows of more
    than one value raised inside shap."""
    X, y = _data(n_features)
    model = LogisticRegression().fit(X, y) if kind == "logistic" else LinearRegression().fit(X, y)
    width = int(np.asarray(x).size)
    if width == n_features:  # pragma: no cover - the grid never builds a matching width
        pytest.skip("matching width")
    with pytest.raises(
        ValueError, match=f"holds {width} value\\(s\\) but the model takes {n_features}"
    ):
        LinearShapExplainer().explain_local(model, x, X[:50], instance_id="i", **_K)


@pytest.mark.parametrize("x", [1.0, [1.0], [[1.0]], np.float64(-0.7)])
def test_a_one_feature_model_still_takes_a_scalar(x):
    """CONTROL: the width check must not refuse a genuine one-feature model."""
    X, y = _data(1, seed=3)
    model = LogisticRegression().fit(X, y)
    bg = X[:50]
    e = LinearShapExplainer().explain_local(model, x, bg, instance_id="i", **_K)
    value = float(np.asarray(x).ravel()[0])
    expected = model.coef_[0][0] * (value - bg[:, 0].mean())
    assert [a.feature for a in e.attributions] == ["f0"]
    assert e.attributions[0].contribution == pytest.approx(expected, rel=1e-9)
    assert e.params["local_accuracy_ok"] is True


@pytest.mark.parametrize("row", [0, 7, 42])
def test_a_full_width_row_is_still_attributed(row):
    """CONTROL: a 3-value row on a 3-feature model, recomputed from the coefficients."""
    X, y = _data(3, seed=1)
    model = LogisticRegression().fit(X, y)
    bg = X[:50]
    e = LinearShapExplainer().explain_local(
        model, X[row], bg, instance_id="i", feature_names=["income", "age", "zip"], **_K
    )
    expected = model.coef_[0] * (X[row] - bg.mean(axis=0))
    assert [a.contribution for a in e.attributions] == pytest.approx(list(expected), rel=1e-9)
    assert e.prediction == pytest.approx(float(model.decision_function(X[row : row + 1])[0]))
    assert e.params["attributions_complete"] is True


# --------------------------------------------------------------------------- to_db_row

from vfairness.xai.schemas import (  # noqa: E402
    Attribution,
    CounterfactualExplanation,
    CounterfactualInstance,
    Explanation,
    FairnessDecomposition,
)


def _expl(**overrides) -> Explanation:
    base = dict(
        method="shap.LinearExplainer",
        instance_id="i-1",
        subject_id="s",
        model_hash="m",
        data_hash="d",
        base_value=0.25,
        prediction=0.75,
        attributions=[Attribution("a", 0.3), Attribution("b", 0.2)],
        units="log-odds",
        scope="local",
    )
    base.update(overrides)
    return Explanation(**base)


def _unscored() -> Explanation:
    """A real could-not-check explanation: NaN in x, so no prediction and no
    attribution for the first feature."""
    X, y = _data(3, seed=2)
    model = LogisticRegression().fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = LinearShapExplainer().explain_local(
            model, [np.nan, 0.2, 0.1], X[:50], instance_id="u", **_K
        )
    e.scope = "local"
    return e


def test_an_unscored_explanation_writes_null_and_keeps_nan_on_the_object():
    """Measured before the fix: the row carried prediction nan, contributions
    [nan, 0.0166, 0.0007] and params.local_accuracy_identity nan, and
    json.dumps(row, allow_nan=False) raised 'Out of range float values are not
    JSON compliant: nan'."""
    e = _unscored()
    row = e.to_db_row("o")
    json.dumps(row, allow_nan=False)  # strict JSON, what the transport does
    assert row["prediction"] is None
    assert math.isnan(e.prediction), "the object keeps its NaN"
    contributions = [a["contribution"] for a in row["attributions"]]
    assert contributions[0] is None
    assert contributions[1:] == pytest.approx([a.contribution for a in e.attributions[1:]])
    assert all(math.isfinite(c) for c in contributions[1:])
    assert row["params"]["local_accuracy_identity"] is None
    assert row["params"]["unattributed_features"] == ["f0"]


@pytest.mark.parametrize(
    "absent",
    [float("nan"), np.float64("nan"), np.float32("nan"), float("inf"), -np.inf, pd.NA, pd.NaT],
    ids=["nan", "np64", "np32", "inf", "-inf", "NA", "NaT"],
)
def test_every_unmeasured_number_becomes_null_wherever_it_sits(absent):
    e = _expl(
        prediction=absent if not (absent is pd.NA or absent is pd.NaT) else float("nan"),
        attributions=[Attribution("a", absent), Attribution("b", 0.2)],
        params={"x": absent, "nested": {"y": [absent, 1.5]}, "arr": np.array([0.5, np.nan])},
    )
    row = e.to_db_row("o")
    json.dumps(row, allow_nan=False)
    assert row["prediction"] is None
    assert row["attributions"][0]["contribution"] is None
    assert row["params"]["x"] is None
    assert row["params"]["nested"]["y"][0] is None
    assert row["params"]["nested"]["y"][1] == pytest.approx(1.5)
    assert row["params"]["arr"][0] == pytest.approx(0.5) and row["params"]["arr"][1] is None


def test_measured_numbers_and_numpy_values_pass_unchanged():
    """CONTROL: a finite number is never altered, and numpy scalars arrive as
    plain Python values the encoder accepts."""
    e = _expl(
        base_value=np.float64(-1.25),
        prediction=0.0,
        fidelity=0.0,
        stability=np.float32(0.5),
        params={"n": np.int64(7), "flag": np.bool_(True), "zero": 0.0},
    )
    row = e.to_db_row("o")
    json.dumps(row, allow_nan=False)
    assert row["base_value"] == pytest.approx(-1.25)
    assert row["prediction"] == pytest.approx(0.0) and row["prediction"] is not None
    assert row["fidelity"] == pytest.approx(0.0) and row["fidelity"] is not None
    assert row["stability"] == pytest.approx(0.5)
    assert row["params"] == {"n": 7, "flag": True, "zero": 0.0}
    assert type(row["params"]["n"]) is int and type(row["params"]["flag"]) is bool


@pytest.mark.parametrize("field", ["fidelity", "stability"])
def test_an_unmeasured_fidelity_or_stability_is_null_never_zero(field):
    """S2b of the re-audit: fidelity None written as 0.0 left 155 tests green, so
    the 'None survives as null' claim had no pin."""
    row = _expl().to_db_row("o")
    assert field in row and row[field] is None
    measured = _expl(**{field: 0.37}).to_db_row("o")
    assert measured[field] == pytest.approx(0.37)


def test_a_counterfactual_row_writes_an_unmeasured_proximity_as_null():
    cf = CounterfactualExplanation(
        **{
            **_expl().__dict__,
            "method": "dice",
            "counterfactuals": [
                CounterfactualInstance(
                    flipped_features=[{"feature": "a", "orig_value": 1.0, "new_value": np.nan}],
                    predicted_outcome="1",
                    proximity=float("nan"),
                    feasibility=0.8,
                ),
                CounterfactualInstance([], "0", 0.1, np.float32("nan")),
            ],
        }
    )
    row = cf.to_db_row("o")
    json.dumps(row, allow_nan=False)
    first, second = row["params"]["counterfactuals"]
    assert first["proximity"] is None and first["feasibility"] == pytest.approx(0.8)
    assert first["flippedFeatures"][0]["newValue"] is None
    assert first["flippedFeatures"][0]["origValue"] == pytest.approx(1.0)
    assert second["proximity"] == pytest.approx(0.1) and second["feasibility"] is None
    assert math.isnan(cf.counterfactuals[0].proximity), "the object keeps its NaN"


def test_a_decomposition_row_writes_an_unmeasured_proxy_score_as_null():
    d = FairnessDecomposition(
        id="x",
        subject_id="s",
        metric="demographic_parity",
        protected_attribute="g",
        total_disparity=0.3,
        per_feature={"a": 0.2, "b": 0.1},
        proxy_scores={"a": float("nan"), "b": 0.4},
        flagged_proxies=["b"],
        audit_artifact_id="aa",
    )
    row = d.to_db_row("o")
    json.dumps(row, allow_nan=False)
    assert row["proxy_scores"]["a"] is None and row["proxy_scores"]["b"] == pytest.approx(0.4)
    assert row["per_feature"] == pytest.approx({"a": 0.2, "b": 0.1})


# --------------------------------------------------------------------------- writer

from vfairness.xai.storage.supabase_writer import SupabaseWriter, SupabaseWriterError  # noqa: E402


def _strict_encode(rows):
    """What the transport does with the rows: httpx's encoder when present."""
    try:
        from httpx._content import encode_json
    except ImportError:  # pragma: no cover - httpx ships with the worker extra
        return json.dumps(rows, allow_nan=False)
    return encode_json(rows)


class _EncodingClient:
    """A stub supabase client whose insert encodes as the real transport does."""

    def __init__(self):
        self.sent: list = []

    def table(self, _name):
        return self

    def insert(self, rows):
        _strict_encode(rows)
        self.sent.append(rows)
        return self

    def execute(self):
        rows = self.sent[-1]
        rows = rows if isinstance(rows, list) else [rows]
        return types.SimpleNamespace(data=[{"id": f"id-{r['instance_id']}"} for r in rows])


def _writer() -> SupabaseWriter:
    writer = SupabaseWriter.__new__(SupabaseWriter)
    writer._client = _EncodingClient()
    return writer


def test_an_unscored_explanation_no_longer_takes_the_batch_down():
    """Measured before the fix: write_explanations('o', [good, unscored]) raised a
    raw ValueError from the encoder, not a SupabaseWriterError, and the measured
    row was lost with it."""
    writer = _writer()
    ids = writer.write_explanations("o", [_expl(instance_id="good"), _unscored()])
    assert ids == ["id-good", "id-u"]
    assert writer._client.sent[0][1]["prediction"] is None


def test_a_row_the_encoder_refuses_is_isolated_and_named():
    """A row strict JSON still cannot hold is refused by position; the healthy
    rows are written, and the call does not read as a complete write."""
    writer = _writer()
    bad = _expl(instance_id="bad", params={"blob": object()})
    with pytest.raises(SupabaseWriterError) as err:
        writer.write_explanations("o", [_expl(instance_id="g1"), bad, _expl(instance_id="g2")])
    message = str(err.value)
    assert "refused 1 of 3" in message and "position 1" in message, message
    assert "NOT in the database" in message
    assert err.value.written_ids == ("id-g1", "id-g2")
    assert len(err.value.refused) == 1 and err.value.refused[0].startswith("position 1")
    assert [r["instance_id"] for r in writer._client.sent[0]] == ["g1", "g2"]

    # Every row refused: nothing is sent and nothing is reported written.
    writer = _writer()
    with pytest.raises(SupabaseWriterError, match="refused 1 of 1") as err:
        writer.write_explanations("o", [bad])
    assert err.value.written_ids == () and writer._client.sent == []


def test_a_camelcase_collision_is_refused_by_position_through_the_writer():
    writer = _writer()
    healthy = _expl(instance_id="ok")
    # A counterfactual whose flipped feature holds both spellings of one key.
    cf = CounterfactualExplanation(
        **{
            **_expl(instance_id="cf").__dict__,
            "counterfactuals": [
                CounterfactualInstance([{"orig_value": 1, "origValue": 2}], "1", 0.1, 0.2)
            ],
        }
    )
    with pytest.raises(SupabaseWriterError) as err:
        writer.write_explanations("o", [healthy, cf])
    assert "position 1: ValueError" in str(err.value)
    assert err.value.written_ids == ("id-ok",)


def test_a_healthy_batch_returns_every_id_and_raises_nothing():
    """CONTROL."""
    writer = _writer()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ids = writer.write_explanations("o", [_expl(instance_id=f"r{k}") for k in range(4)])
    assert ids == [f"id-r{k}" for k in range(4)]
    assert [str(w.message) for w in caught] == []
    assert writer.write_explanations("o", []) == []


# --------------------------------------------------------------------------- writer credentials


@pytest.fixture
def stub_supabase(monkeypatch):
    calls: list = []
    module = types.ModuleType("supabase")
    module.create_client = lambda url, key: calls.append((url, key)) or ("client", url, key)
    monkeypatch.setitem(sys.modules, "supabase", module)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    return calls


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"SUPABASE_URL": "https://x.example"},
        {"SUPABASE_SERVICE_ROLE_KEY": "k"},
        {"SUPABASE_URL": "", "SUPABASE_SERVICE_ROLE_KEY": ""},
        {"SUPABASE_URL": "https://x.example", "SUPABASE_SERVICE_ROLE_KEY": ""},
    ],
    ids=["none", "url-only", "key-only", "both-empty", "key-empty"],
)
def test_the_writer_refuses_to_build_a_client_without_both_credentials(
    stub_supabase, monkeypatch, env
):
    """Held grade SEMI-PROVEN: with the refusal disabled 286 tests stayed green,
    because the only constructor test accepted ImportError OR the refusal and
    ran without the extra. With a stub supabase module the refusal is reached."""
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(SupabaseWriterError, match="SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY"):
        SupabaseWriter()
    assert stub_supabase == [], "no client may be built without credentials"


def test_the_writer_builds_its_client_from_the_credentials_it_was_given(stub_supabase, monkeypatch):
    """CONTROL: env credentials, and constructor arguments taking precedence."""
    monkeypatch.setenv("SUPABASE_URL", "https://x.example")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "k1")
    writer = SupabaseWriter()
    assert writer._client == ("client", "https://x.example", "k1")
    SupabaseWriter(url="https://y.example", service_role_key="k2")
    assert stub_supabase == [("https://x.example", "k1"), ("https://y.example", "k2")]


# --------------------------------------------------------------------------- worker exit status


@pytest.mark.parametrize("name", ["EXIT_NOTHING_MEASURED", "EXIT_WORK_ALL_FAILED"])
def test_main_forwards_each_could_not_check_status_as_the_exit_code(monkeypatch, name):
    """Pin gap of the re-audit: narrowing the forwarding to status 3 stayed green,
    so the documented EXIT_WORK_ALL_FAILED (4) path through main was unpinned."""
    from vfairness.xai.worker import runner

    status = getattr(runner, name)
    assert status not in (0, None)

    class _Recorder:
        def run(self):
            return status

    monkeypatch.setattr(runner, "WorkerLoop", lambda *a, **k: _Recorder())
    with pytest.raises(SystemExit) as excinfo:
        runner.main()
    assert excinfo.value.code == status


def test_the_two_exit_statuses_are_distinct():
    from vfairness.xai.worker import runner

    assert runner.EXIT_WORK_ALL_FAILED != runner.EXIT_NOTHING_MEASURED


# --------------------------------------------------------------------------- causal graph

from vfairness.operations.causal.graph import CausalFairnessGraph  # noqa: E402


def _two_outcomes(edge, extra=()):
    g = CausalFairnessGraph()
    g.add_variable("gender", protected=True)
    g.add_variable("hiring", outcome=True)
    g.add_variable("salary", outcome=True)
    g.add_edge("age", "hiring")
    for src, dst in extra:
        g.add_edge(src, dst)
    g.add_edge(*edge)
    return g


@pytest.mark.parametrize(
    "edge",
    [("gender", "salry"), ("salary", "gender"), ("gender", "age")],
    ids=["typo", "reversed", "elsewhere"],
)
def test_an_outcome_cut_off_by_a_typo_is_not_read_as_traced_and_clean(edge):
    """Measured before the fix on the typo: discrimination_paths() [] with
    not_assessable [], summary() severity 'info', has_direct_discrimination
    False and no warning; the reversed salary -> gender read clean the same way."""
    g = _two_outcomes(edge)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        paths = g.discrimination_paths()
    assert any("salary" in r for r in paths.not_assessable), paths.not_assessable
    assert not any("'hiring'" in r.split("the other")[0] for r in paths.not_assessable)
    assert any("could not be assessed" in str(w.message) for w in caught)
    s = g.summary()
    assert s["severity"] == "unknown" and s["severity"] != "info"
    assert s["has_direct_discrimination"] is None
    assert s["assessable"] is False
    assert g.has_direct_discrimination() is None
    json.dumps(s, allow_nan=False)


def test_a_pathway_on_the_traced_outcome_is_still_reported():
    """No over-refusal: the outcome that has parents is traced, and a direct
    pathway found there is a real finding while the other outcome is named."""
    g = _two_outcomes(("gender", "salry"), extra=[("gender", "hiring")])
    s = g.summary()
    assert s["severity"] == "high"
    assert s["has_direct_discrimination"] is True and g.has_direct_discrimination() is True
    assert [p["path"] for p in s["paths"]] == [["gender", "hiring"]]
    assert s["assessable"] is False and any("salary" in r for r in s["not_assessable"])


def test_an_indirect_pathway_on_a_partly_traced_graph_is_not_graded_medium():
    g = _two_outcomes(("gender", "salry"), extra=[("gender", "score"), ("score", "hiring")])
    s = g.summary()
    assert s["counts"]["indirect"] == 1
    assert s["severity"] == "unknown" and s["has_direct_discrimination"] is None


def test_both_outcomes_traced_keep_their_measured_verdicts():
    """CONTROL: both outcomes have parents. No pathway is a measured clean
    verdict; a pathway is graded."""
    g = _two_outcomes(("tenure", "salary"))
    s = g.summary()
    assert (s["severity"], s["has_direct_discrimination"], s["not_assessable"]) == (
        "info",
        False,
        [],
    )
    g = _two_outcomes(("gender", "salary"))
    s = g.summary()
    assert (s["severity"], s["has_direct_discrimination"], s["assessable"]) == ("high", True, True)


def test_every_outcome_cut_off_keeps_the_original_sentence():
    g = CausalFairnessGraph()
    g.add_variable("gender", protected=True)
    g.add_variable("hiring", outcome=True)
    g.add_variable("salary", outcome=True)
    g.add_edge("gender", "hirng")
    reasons = g.not_assessable()
    assert any(
        "no edge points INTO any declared outcome variable ['hiring', 'salary']" in r
        for r in reasons
    )
    assert g.summary()["severity"] == "unknown"


@pytest.mark.parametrize("name", [np.int64(3), np.int32(-2), np.uint8(9)])
def test_a_numpy_integer_name_serialises(name):
    """Measured before the fix: json.dumps(summary()) raised TypeError 'Object of
    type int64 is not JSON serializable' on a graph accepted as real."""
    g = CausalFairnessGraph()
    g.add_variable(name, protected=True)
    g.add_variable("hiring", outcome=True)
    g.add_edge(name, "hiring")
    s = g.summary()
    text = json.dumps(s, allow_nan=False)
    assert s["severity"] == "high"
    assert s["paths"][0]["source"] == int(name) and type(s["paths"][0]["source"]) is int
    assert json.loads(text)["paths"][0]["path"] == [int(name), "hiring"]


def test_mixed_name_types_in_a_reason_are_not_a_type_error():
    g = CausalFairnessGraph()
    g.add_variable("gender", protected=True)
    g.add_variable(np.int64(7), outcome=True)
    g.add_variable("hiring", outcome=True)
    g.add_edge("gender", "other")
    reasons = g.not_assessable()
    assert any("[7, 'hiring']" in r for r in reasons), reasons
    json.dumps(g.summary(), allow_nan=False)


# --------------------------------------------------------------------------- E-value

from vfairness.operations.causal.graph_tests import (  # noqa: E402
    e_value_for_estimate,
    e_value_from_risk_ratio,
)


@pytest.mark.parametrize("rr", [1.4e154, 1e200, 3.3e250, 1e300, 1e-160, 2.5e-200])
def test_a_huge_risk_ratio_has_a_finite_e_value(rr):
    """Measured before the fix: 1e200 -> inf, 1.4e154 -> inf, 1e-160 -> inf.
    For r this large the E-value r + sqrt(r(r-1)) is 2r - 1/2 to float precision."""
    r = rr if rr >= 1 else 1 / rr
    got = e_value_from_risk_ratio(rr)
    assert got is not None and math.isfinite(got)
    assert got == pytest.approx(2 * r, rel=1e-12)


@pytest.mark.parametrize("rr", [1e308, 1.7e308, 5e-324])
def test_an_e_value_beyond_float_range_is_none_not_infinity(rr):
    assert e_value_from_risk_ratio(rr) is None


@pytest.mark.parametrize(
    "rr, expected",
    [(1.8, 3.0), (1.3, 1.3 + (1.3 * 0.3) ** 0.5), (0.5, 2 + 2**0.5), (1.0, 1.0), (1e154, 2e154)],
)
def test_ordinary_ratios_keep_their_e_values(rr, expected):
    """CONTROL, values recomputed by hand: 1.8 -> 1.8 + sqrt(1.8 * 0.8) = 3."""
    assert e_value_from_risk_ratio(rr) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("rr", [0.0, -1.0, float("nan"), float("inf"), None])
def test_undefined_ratios_stay_none(rr):
    assert e_value_from_risk_ratio(rr) is None


def _separated(gap: float, noise: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = pd.Series([0] * 100 + [1] * 100)
    y = pd.Series(gap * t + rng.normal(0, noise, 200))
    return float(y[t == 1].mean() - y[t == 0].mean()), y, t


@pytest.mark.parametrize("noise", [0.02, 0.018, 0.025])
def test_a_well_separated_outcome_reaches_a_finite_e_value(noise):
    """Measured before the fix: e_value inf beside risk_ratio 9.59e+204, and
    json.dumps(allow_nan=False) of the result raised."""
    estimate, y, t = _separated(10.0, noise)
    out = e_value_for_estimate(estimate, y, t)
    json.dumps(out, allow_nan=False)
    sd = math.sqrt((99 * float(y[t == 0].var(ddof=1)) + 99 * float(y[t == 1].var(ddof=1))) / 198)
    rr = math.exp(0.91 * estimate / sd)
    assert out["risk_ratio"] == pytest.approx(rr, rel=1e-9)
    assert rr > 1.34e154, "the overflow region is reached"
    assert out["e_value"] == pytest.approx(2 * rr, rel=1e-9)


def test_a_standardised_difference_past_float_range_is_refused_with_a_reason():
    estimate, y, t = _separated(1000.0, 0.01)
    out = e_value_for_estimate(estimate, y, t)
    assert out["e_value"] is None and out["risk_ratio"] is None
    assert "too large" in out["reason"]
    # and the mirror image, a ratio that would underflow to 0.0
    out = e_value_for_estimate(-estimate, y, t)
    assert out["e_value"] is None and "too large" in out["reason"]


def test_a_modest_gap_keeps_its_e_value():
    """CONTROL: an ordinary standardised difference."""
    estimate, y, t = _separated(0.5, 1.0, seed=4)
    out = e_value_for_estimate(estimate, y, t)
    assert out["reason"] == ""
    rr = out["risk_ratio"]
    r = rr if rr >= 1 else 1 / rr
    assert out["e_value"] == pytest.approx(r + math.sqrt(r * (r - 1)), rel=1e-12)


# --------------------------------------------------------------------------- tool bias

from vfairness.agents.tool_bias import ToolBiasAuditor  # noqa: E402
from vfairness.exceptions import InvalidDataError  # noqa: E402


@pytest.mark.parametrize(
    "bad",
    [None, float("nan"), np.nan, pd.NA, np.float32("nan"), ["a"]],
    ids=["None", "nan", "npnan", "NA", "f32", "list"],
)
@pytest.mark.parametrize("side", ["a", "b"])
def test_a_trace_with_no_tool_is_refused_by_name_and_position(bad, side):
    """Measured before the fix: tool None raised TypeError "'<' not supported
    between instances of 'str' and 'NoneType'", NaN the same with 'float'."""
    good = [{"tool": "approve"}] * 30 + [{"tool": "review"}] * 2
    broken = good + [{"tool": bad}]
    a, b = (broken, good) if side == "a" else (good, broken)
    with pytest.raises(InvalidDataError, match=f"traces_{side}\\[32\\]"):
        ToolBiasAuditor().analyze_tool_calls(a, b)


@pytest.mark.parametrize("trace", [{"name": "approve"}, "approve", None])
def test_a_trace_without_a_tool_key_is_refused_by_position(trace):
    good = [{"tool": "approve"}] * 31
    with pytest.raises(InvalidDataError, match="traces_b\\[31\\] has no 'tool' key"):
        ToolBiasAuditor().analyze_tool_calls(good, good + [trace])


def test_tool_names_of_mixed_types_are_refused():
    with pytest.raises(InvalidDataError, match="different types"):
        ToolBiasAuditor().compute_selection_disparity(["a", "b", 1], ["a", "b"])


def test_healthy_traces_are_still_measured():
    """CONTROL, rates recomputed by hand, numpy text names mixed with str."""
    a = [{"tool": "approve"}] * 30 + [{"tool": np.str_("review")}] * 10
    b = [{"tool": "approve"}] * 20 + [{"tool": "review"}] * 20
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = {r.tool_name: r for r in ToolBiasAuditor().analyze_tool_calls(a, b)}
    assert results["review"].invocation_rate_a == pytest.approx(10 / 40)
    assert results["review"].invocation_rate_b == pytest.approx(20 / 40)
    assert results["review"].disparity_ratio == pytest.approx(0.25 / 0.5)
    assert results["approve"].invocation_rate_a == pytest.approx(30 / 40)


# --------------------------------------------------------------------------- feature explanation

import vfairness.explainer as explainer_module  # noqa: E402
from vfairness.preprocessing.feature_engineering.analyzer import FeatureAnalysisReport  # noqa: E402


def _feature_report(**overrides):
    base = dict(
        n_features=4,
        n_protected_attributes=1,
        n_samples=200,
        proxy_variables=[],
        correlation_matrix=None,
        high_risk_features=[],
        recommendations=[],
    )
    base.update(overrides)
    return FeatureAnalysisReport(**base)


def test_a_report_with_no_proxy_screen_is_not_assessed_not_zero_proxies():
    """Measured before the fix on an object with no fields: '0 proxy variable(s)
    detected; 0 high-risk feature(s) flagged.' at severity 'info'."""
    report = explainer_module._explain_feature_analysis(types.SimpleNamespace())
    card = report.explanations[0]
    assert report.severity != "info" and card.severity != "info"
    assert report.severity == explainer_module._UNKNOWN_SEV
    assert "COULD NOT CHECK" in card.evaluation and "COULD NOT CHECK" in report.summary
    assert "0 proxy variable(s) detected" not in card.evaluation


def test_a_screen_that_skipped_pairs_is_not_an_all_clear():
    report = _feature_report(screens_not_run=[{"protected_attribute": "race", "reason": "n < 30"}])
    assert report.proxy_screen_complete is False
    out = explainer_module.FairnessExplainer.explain(report)
    assert out.severity == explainer_module._UNKNOWN_SEV
    assert "NOT ASSESSED" in out.explanations[0].evaluation


def test_a_complete_screen_keeps_its_measured_grades():
    """CONTROL: a complete screen with nothing found is 'info'; one proxy is 'low';
    three high-risk features are 'high'."""
    clean = explainer_module.FairnessExplainer.explain(_feature_report())
    assert clean.severity == "info"
    assert clean.explanations[0].evaluation.startswith("0 proxy variable(s) detected")
    one = explainer_module._explain_feature_analysis(_feature_report(proxy_variables=[object()]))
    assert one.severity == "low"
    many = explainer_module._explain_feature_analysis(
        _feature_report(proxy_variables=[object()] * 3, high_risk_features=["a", "b", "c"])
    )
    assert many.severity == "high"
