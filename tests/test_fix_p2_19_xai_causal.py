"""P2-19 fix wave: the XAI sidecar, worker and writer, and the causal ops.

Every defect below was reproduced by running it before the fix; each test names
what it measured and carries a healthy control, so a guard that refuses
everything cannot pass this file.

* ``sidecar_cli.main`` judged the background for every method, so a TreeSHAP run
  in path-dependent mode (which never reads the background) was published as
  "every SHAP value is 0.0 by construction" beside its real, non-zero values; a
  background of one distinct row reported a measured 0.0; ``row_index`` 1.9
  explained row 1.
* ``WorkerLoop`` wrote every status to ``xai_jobs.id = msg_id`` instead of the
  payload's ``job_id``, and counted one failed job twice when the status write
  also raised.
* ``attribute_distribution_change`` refused a whole attribution over one missing
  value in 150 rows.
* ``compute_counterfactual`` reported effect 0.0 for a treatment the training data
  never varies.
* ``CausalFairnessGraph`` accepted numpy NaN and NaT scalars as variable names.
"""

from __future__ import annotations

import base64
import io
import json
import sys
import types
import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

# --------------------------------------------------------------------------- sidecar

shap = pytest.importorskip("shap")
joblib = pytest.importorskip("joblib")

from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

from vfairness.xai import sidecar_cli  # noqa: E402

_COLS = ["a", "b", "c"]


def _data(n=80, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = 2.0 * X[:, 1] - X[:, 0] + rng.normal(0.0, 0.1, n)
    return X, y


def _blob(model) -> str:
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    return base64.b64encode(buffer.getvalue()).decode()


def _csv(rows) -> str:
    return pd.DataFrame(np.asarray(rows, dtype=float), columns=_COLS).to_csv(index=False)


def _run(monkeypatch, capsys, model, rows, **extra):
    payload = {"trust_input": True, "model_base64": _blob(model), "csv_data": _csv(rows), **extra}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    sidecar_cli.main()
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def _values(envelope):
    return [a["contribution"] for a in envelope["data"]["explanation"]["attributions"]]


@pytest.fixture
def forest():
    X, y = _data()
    return X, RandomForestRegressor(n_estimators=20, random_state=0).fit(X, y)


@pytest.fixture
def path_dependent(monkeypatch):
    """TreeSHAP in its path-dependent mode, which ignores any background.

    The mode the tree adapter ran in until P2-18, and the one it still uses when
    no background is passed: the trees' own cover is the baseline.
    """
    from vfairness.xai.explainers import shap_adapter

    monkeypatch.setattr(shap_adapter, "_tree_explainer", lambda s, m, bg: (s.TreeExplainer(m), {}))


@pytest.mark.parametrize("shape", ["one row", "sixty identical rows"])
def test_a_tree_run_that_ignores_the_background_is_not_called_zero_by_construction(
    monkeypatch, capsys, forest, path_dependent, shape
):
    """Measured before the fix: the 1-row and the 60-identical-rows CSVs gave the
    same non-zero values as the 80-row run and were published with
    attributions_measured False and "every SHAP value is 0.0 by construction"."""
    X, model = forest
    row = 3
    full = _run(monkeypatch, capsys, model, X, row_index=row)
    rows = X[[row]] if shape == "one row" else np.repeat(X[[row]], 60, axis=0)
    small = _run(monkeypatch, capsys, model, rows)

    assert full["success"] and small["success"]
    explanation = small["data"]["explanation"]
    assert explanation["method"] == "shap.TreeExplainer"
    assert explanation["background_used"] is False
    # The fact stays disclosed; it just does not decide the verdict for a method
    # that never read the background.
    assert explanation["background_is_the_explained_instance"] is True
    assert _values(small) == pytest.approx(_values(full), abs=1e-9)
    assert max(abs(v) for v in _values(small)) > 0.1
    assert explanation["attributions_measured"] is None
    assert "by construction" not in explanation["attributions_measured_reason"]


def test_an_interventional_tree_run_on_its_own_instance_is_still_refused(
    monkeypatch, capsys, forest
):
    """CONTROL: when TreeSHAP DOES attribute against the background (interventional,
    the sidecar's default since P2-18), a background equal to the instance makes
    every value 0.0 by construction, and that verdict must survive the fix."""
    X, model = forest
    envelope = _run(monkeypatch, capsys, model, X[[3]])
    explanation = envelope["data"]["explanation"]
    assert explanation["background_used"] is True
    assert _values(envelope) == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    assert explanation["attributions_measured"] is False
    assert "by construction" in explanation["attributions_measured_reason"]


def test_a_tree_run_without_a_completeness_flag_stays_a_could_not_check(
    monkeypatch, capsys, forest
):
    """Turning the None into True passed 58 tests (audit sabotage X4). TreeSHAP
    reports no attributions_complete, so whether every feature was attributed was
    not checked: that is None, not a pass."""
    X, model = forest
    explanation = _run(monkeypatch, capsys, model, X)["data"]["explanation"]
    assert explanation["background_distinct_rows"] == 50
    assert explanation["attributions_complete"] is None
    assert explanation["attributions_measured"] is None
    assert "not checked" in explanation["attributions_measured_reason"]


def test_a_background_of_one_distinct_row_is_not_a_measured_zero(monkeypatch, capsys):
    """Measured before the fix: 50 copies of one row as the background and an
    instance differing only in a gave LinearExplainer b and c 0.0 under
    attributions_measured True and background_rows 50."""
    X, y = _data()
    model = LinearRegression().fit(X, y)
    # G2-16 (2026-12-01): the background is a seeded random sample of 50 rows now,
    # not the first 50, so the file holds 200 copies and the seed is one whose
    # sample leaves the instance out.
    copies = np.repeat(X[[3]], 200, axis=0)
    instance = X[[3]].copy()
    instance[0, 0] = 5.0
    seed = next(s for s in range(100) if 200 not in sidecar_cli._background_rows(201, s))
    envelope = _run(
        monkeypatch,
        capsys,
        model,
        np.vstack([copies, instance]),
        method="shap.LinearExplainer",
        row_index=200,
        background_seed=seed,
    )
    explanation = envelope["data"]["explanation"]
    assert explanation["background_rows"] == 50
    assert explanation["background_distinct_rows"] == 1
    assert explanation["attributions_measured"] is False
    assert "only one distinct row" in explanation["attributions_measured_reason"]
    assert "(b, c)" in explanation["attributions_measured_reason"]
    # a really did move: its value is still reported, against the single row.
    # Recomputed: linear SHAP is coef * (x - background mean).
    assert _values(envelope)[0] == pytest.approx(model.coef_[0] * (5.0 - X[3, 0]), rel=1e-6)


def test_a_diverse_linear_background_is_still_measured(monkeypatch, capsys):
    """CONTROL: a real background of 50 different rows keeps attributions_measured True."""
    X, y = _data()
    model = LinearRegression().fit(X, y)
    explanation = _run(monkeypatch, capsys, model, X, method="shap.LinearExplainer", row_index=50)[
        "data"
    ]["explanation"]
    assert explanation["background_distinct_rows"] == 50
    assert explanation["attributions_measured"] is True


@pytest.mark.parametrize("index", [1.9, 0.5, -0.5, "1.9", True])
def test_a_row_index_that_is_not_a_whole_number_names_no_row(monkeypatch, capsys, forest, index):
    X, model = forest
    envelope = _run(monkeypatch, capsys, model, X, row_index=index)
    assert envelope["success"] is False
    assert "not a whole row number" in envelope["error"]


@pytest.mark.parametrize("index", [1, 1.0, "1"])
def test_a_whole_row_index_still_explains_that_row(monkeypatch, capsys, forest, index):
    """CONTROL: 1, 1.0 and "1" all name row 1 and explain it identically."""
    X, model = forest
    reference = _values(_run(monkeypatch, capsys, model, X, row_index=1))
    envelope = _run(monkeypatch, capsys, model, X, row_index=index)
    assert envelope["success"] is True
    assert _values(envelope) == pytest.approx(reference, abs=1e-12)


# --------------------------------------------------------------------------- worker

_JOB = "11111111-1111-1111-1111-111111111111"


class _Resp:
    def __init__(self, data):
        self.data = data


class _Table:
    def __init__(self, client):
        self.client = client

    def update(self, row):
        self.client.statuses.append(row["status"])
        return self

    def insert(self, rows):
        return self

    def eq(self, column, value):
        self.client.written_ids.append(value)
        return self

    def execute(self):
        return _Resp(self.client.update_rows)


class _Rpc:
    def __init__(self, client):
        self.client = client

    def execute(self):
        self.client.reads += 1
        if self.client.reads > len(self.client.messages):
            return _Resp([])
        return _Resp([self.client.messages[self.client.reads - 1]])


class _Client:
    def __init__(self, messages, update_rows):
        self.messages = messages
        self.update_rows = update_rows
        self.written_ids: list = []
        self.statuses: list = []
        self.reads = 0

    def rpc(self, *_a, **_k):
        return _Rpc(self)

    def table(self, _name):
        return _Table(self)


def _real_writer_loop(monkeypatch, messages, update_rows):
    """The REAL SupabaseWriter over a stub client, so its zero-row refusal runs."""
    from vfairness.xai.worker import runner

    client = _Client(messages, update_rows)
    stub = types.ModuleType("supabase")
    stub.create_client = lambda _u, _k: client
    monkeypatch.setitem(sys.modules, "supabase", stub)
    loop = runner.WorkerLoop(
        config=runner.WorkerConfig(
            poll_interval_s=0.0, supabase_url="https://x", supabase_service_role_key="k"
        )
    )

    def fake_sleep(_s):
        if client.reads > len(messages):
            loop.stop()

    monkeypatch.setattr(runner.time, "sleep", fake_sleep)
    return runner, loop, client


@pytest.mark.parametrize("update_rows", [[], [{"id": _JOB}]], ids=["no row matched", "row matched"])
def test_status_writes_go_to_the_payload_job_id_and_one_failure_is_counted_once(
    monkeypatch, update_rows
):
    """Measured before the fix: ids written ['7', '7'], and with an update matching
    no row, three messages were counted as six failed ticks."""
    messages = [{"msg_id": 7, "message": {"owner": "auth0|o", "job_id": _JOB}}] * 3
    runner, loop, client = _real_writer_loop(monkeypatch, messages, update_rows)
    status = loop.run()

    assert set(client.written_ids) == {_JOB}
    assert "7" not in client.written_ids
    assert (loop._ticks_completed, loop._ticks_failed, loop._ticks_invalid) == (0, 3, 0)
    assert status == runner.EXIT_WORK_ALL_FAILED


def test_a_message_without_a_job_id_touches_no_job_row(monkeypatch):
    """The msg_id is the queue's counter, not an xai_jobs id, so it is no fallback."""
    messages = [{"msg_id": 7, "message": {"owner": "auth0|o"}}] * 2
    runner, loop, client = _real_writer_loop(monkeypatch, messages, [{"id": _JOB}])
    status = loop.run()
    assert client.written_ids == []
    assert (loop._ticks_completed, loop._ticks_failed, loop._ticks_invalid) == (0, 0, 2)
    assert status == runner.EXIT_WORK_ALL_FAILED


def test_a_dispatch_that_raises_unrecorded_is_still_counted_once(monkeypatch):
    """CONTROL for the one-per-tick rule: a host dispatcher that raises without
    recording an outcome must still be counted as one failed tick."""
    messages = [{"msg_id": 1, "message": {"owner": "o", "job_id": _JOB}}] * 3
    runner, loop, client = _real_writer_loop(monkeypatch, messages, [{"id": _JOB}])

    def boom(_msg):
        raise RuntimeError("host dispatcher crashed")

    monkeypatch.setattr(loop, "_dispatch", boom)
    status = loop.run()
    assert (loop._ticks_completed, loop._ticks_failed) == (0, 3)
    assert status == runner.EXIT_WORK_ALL_FAILED


@pytest.mark.parametrize(
    "field, value",
    [
        ("poll_interval_s", float("nan")),
        ("poll_interval_s", -1.0),
        ("poll_interval_s", float("inf")),
        ("poll_interval_s", "5"),
        ("concurrency", 0),
        ("concurrency", -2),
        ("concurrency", 1.5),
    ],
)
def test_a_worker_setting_that_cannot_work_is_refused_where_it_is_read(field, value):
    from vfairness.xai.worker.runner import WorkerConfig

    with pytest.raises(ValueError, match=field):
        WorkerConfig(**{field: value})


@pytest.mark.parametrize("raw", ["nan", "-1", "inf"])
def test_a_bad_poll_interval_from_the_environment_is_refused(monkeypatch, raw):
    from vfairness.xai.worker.runner import WorkerConfig

    monkeypatch.setenv("WORKER_POLL_INTERVAL_S", raw)
    with pytest.raises(ValueError, match="poll_interval_s"):
        WorkerConfig.from_env()


def test_working_worker_settings_are_kept():
    """CONTROL: 0 (the suite's no-wait loop), the default and a whole number pass."""
    from vfairness.xai.worker.runner import WorkerConfig

    assert WorkerConfig(poll_interval_s=0.0).poll_interval_s == 0.0
    assert WorkerConfig().poll_interval_s == pytest.approx(5.0)
    assert WorkerConfig(poll_interval_s=2, concurrency=4).concurrency == 4


class _Row:
    def to_db_row(self, owner):
        return {"owner": owner}


def _writer_returning(data):
    from vfairness.xai.storage.supabase_writer import SupabaseWriter

    class _InsertClient:
        def table(self, _name):
            class _T:
                def insert(self, _rows):
                    return self

                def execute(self):
                    return _Resp(data)

            return _T()

    writer = SupabaseWriter.__new__(SupabaseWriter)
    writer._client = _InsertClient()
    return writer


def test_a_null_id_is_not_returned_as_the_id_none():
    """Measured before the fix: [{'id': None}] * 2 came back as ['None', 'None']."""
    from vfairness.xai.storage.supabase_writer import SupabaseWriterError

    with pytest.raises(SupabaseWriterError, match="null 'id'"):
        _writer_returning([{"id": None}, {"id": None}]).write_explanations("o", [_Row(), _Row()])


def test_real_ids_are_still_returned():
    """CONTROL: written rows with ids give their ids, as text."""
    ids = _writer_returning([{"id": "a1"}, {"id": 7}]).write_explanations("o", [_Row(), _Row()])
    assert ids == ["a1", "7"]


# --------------------------------------------------------------------------- causal

pytest.importorskip("dowhy")

from vfairness.operations.causal.attribute import (  # noqa: E402
    AttributionResult,
    NodeContribution,
    attribute_distribution_change,
)
from vfairness.operations.causal.counterfactual import (  # noqa: E402
    CounterfactualResult,
    compute_counterfactual,
)
from vfairness.operations.causal.graph import CausalFairnessGraph  # noqa: E402


def _gml(nodes, edges):
    parts = ["graph [", "  directed 1"]
    parts += [f'  node [ id {i} label "{n}" ]' for i, n in enumerate(nodes)]
    idx = {n: i for i, n in enumerate(nodes)}
    parts += [f"  edge [ source {idx[a]} target {idx[b]} ]" for a, b in edges]
    return "\n".join(parts + ["]"])


ABY_GML = _gml(["A", "B", "Y"], [("A", "Y"), ("B", "Y")])
TY_GML = _gml(["T", "Y"], [("T", "Y")])


def _window(shift_a, seed, n=150):
    r = np.random.default_rng(seed)
    a = r.normal(shift_a, 1.0, n)
    b = r.normal(0.0, 1.0, n)
    return pd.DataFrame({"A": a, "B": b, "Y": 2.0 * a + 0.5 * b + r.normal(0.0, 0.3, n)})


@pytest.mark.parametrize("column, n_missing", [("Y", 1), ("Y", 7), ("Y", 22), ("B", 3), ("A", 10)])
def test_a_few_missing_values_are_left_out_and_counted_not_refused(column, n_missing):
    """Measured before the fix: ONE missing outcome in 150 rows (and 7, 22, or 3 in
    B) refused everything with "Attribution raised: Data contains NaN values!"."""
    holed = _window(1.0, 2)
    holed.loc[holed.index[:n_missing], column] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = attribute_distribution_change(ABY_GML, _window(0.0, 1), holed, "Y")
    assert result.not_assessable == []
    assert result.contributions[0].node == "A"
    assert result.contributions[0].share > 0.5
    assert any(
        f"{n_missing} of 150 row(s) of the current window" in w and "left out" in w
        for w in result.warnings
    ), result.warnings


@pytest.mark.parametrize("column", ["Y", "B"])
def test_missing_values_above_the_ceiling_are_still_refused(column):
    """CONTROL: the ceiling is still a ceiling, for an input column as for the outcome."""
    holed = _window(1.0, 2)
    holed.loc[holed.index[:45], column] = np.nan  # 30 percent
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = attribute_distribution_change(ABY_GML, _window(0.0, 1), holed, "Y")
    assert result.contributions == []
    assert any("ceiling" in r for r in result.not_assessable)


def _cf(data, factual, intervention):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return compute_counterfactual(TY_GML, data, "T", "Y", factual, intervention)


@pytest.mark.parametrize(
    "label, column, factual_t, intervention",
    [
        ("numeric constant", np.zeros(400), 0.0, 1.0),
        ("numeric constant, far value", np.zeros(400), 0.0, 5.0),
        ("binary never treated", np.zeros(400, dtype=int), 0, 1),
        ("one text group", np.array(["a"] * 400), "a", "b"),
    ],
)
def test_a_treatment_the_data_never_varies_mints_no_effect(label, column, factual_t, intervention):
    """Measured before the fix: effect 0.0 and notes [] for each of these."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"T": column, "Y": rng.normal(size=400)})
    result = _cf(data, {"T": factual_t, "Y": 0.0}, intervention)
    assert result.effect is None, label
    assert result.counterfactual_value is None
    assert any("single value" in n for n in result.notes), result.notes


def test_a_varied_treatment_still_gets_its_counterfactual():
    """CONTROL: Y = 3T + noise with T in {0, 1}; factual T=0, Y=0, set T=1 -> about 3."""
    rng = np.random.default_rng(1)
    t = rng.integers(0, 2, 400).astype(float)
    data = pd.DataFrame({"T": t, "Y": 3.0 * t + rng.normal(0.0, 0.1, 400)})
    result = _cf(data, {"T": 0.0, "Y": 0.0}, 1.0)
    assert result.effect == pytest.approx(3.0, abs=0.3)
    assert not any("outside the values" in n for n in result.notes)


def test_an_intervention_beyond_the_training_values_is_flagged_as_extrapolation():
    rng = np.random.default_rng(1)
    t = rng.uniform(0.0, 1.0, 400)
    data = pd.DataFrame({"T": t, "Y": 3.0 * t + rng.normal(0.0, 0.1, 400)})
    result = _cf(data, {"T": 0.5, "Y": 1.5}, 5.0)
    assert result.effect is not None
    assert any("outside the values of 'T'" in n and "extrapolates" in n for n in result.notes)


_NUMPY_ABSENT = [
    np.float32("nan"),
    np.float16("nan"),
    np.float64("nan"),
    np.datetime64("NaT"),
    np.timedelta64("NaT"),
    complex("nan"),
    Decimal("NaN"),
]


@pytest.mark.parametrize("name", _NUMPY_ABSENT, ids=repr)
def test_a_numpy_absent_value_cannot_be_a_variable_name(name):
    """Measured before the fix: np.float32/np.float16 NaN and np.datetime64 /
    np.timedelta64 NaT were accepted, and add_variable(np.float32('nan'),
    protected=True) made a graph with no real protected variable read 'info'."""
    with pytest.raises(ValueError):
        CausalFairnessGraph().add_variable(name, protected=True)
    with pytest.raises(ValueError):
        CausalFairnessGraph().add_edge(name, "hiring")
    with pytest.raises(ValueError):
        CausalFairnessGraph().add_edge("gender", name)
    g = CausalFairnessGraph()
    g.add_variable("hiring", outcome=True)
    g.add_edge("x", "hiring")
    with pytest.raises(ValueError):
        g.add_variable(name, protected=True)
    assert g.summary()["severity"] == "unknown"


@pytest.mark.parametrize("name", [0, np.int64(3), np.str_("gender"), 2.5, ("a", 1)], ids=repr)
def test_real_non_text_names_are_still_variables(name):
    """CONTROL: a self-equal value is a name, numeric or not."""
    g = CausalFairnessGraph()
    g.add_variable(name, protected=True)
    g.add_variable("hiring", outcome=True)
    g.add_edge(name, "hiring")
    assert g.summary()["severity"] == "high"


def test_a_misspelt_edge_target_is_refused_by_its_own_reason():
    """Pinned so removal goes red: with the in-edge reason gone this graph read
    severity 'info', has_direct_discrimination False (audit G11)."""
    g = CausalFairnessGraph()
    g.add_variable("gender", protected=True)
    g.add_variable("hiring", outcome=True)
    g.add_edge("gender", "hirng")
    reasons = g.not_assessable()
    assert any("no edge points INTO any declared outcome" in r for r in reasons), reasons
    assert g.summary()["severity"] == "unknown"
    assert g.has_direct_discrimination() is None


def test_a_protected_outcome_with_no_distinct_pair_is_refused_by_its_own_reason():
    """Pinned so removal goes red (audit G12): y protected AND outcome, x -> y."""
    g = CausalFairnessGraph()
    g.add_variable("y", protected=True, outcome=True)
    g.add_edge("x", "y")
    reasons = g.not_assessable()
    assert any("are also the only outcome variable" in r for r in reasons), reasons
    assert g.summary()["severity"] == "unknown"


def test_a_traced_graph_with_both_reasons_absent_is_assessable():
    """CONTROL: the same shapes, authored correctly, are read."""
    g = CausalFairnessGraph()
    g.add_variable("gender", protected=True)
    g.add_variable("hiring", outcome=True)
    g.add_edge("gender", "hiring")
    assert g.not_assessable() == []
    assert g.summary()["severity"] == "high"


# ------------------------------------------------------------- semi-proven records


def test_an_attribution_result_has_no_p_value_until_a_test_ran():
    """A p-value defaulting to 1.0 reads "no change"; it passed every causal file
    (audit A6). Both the default and a structural refusal carry None."""
    assert AttributionResult(outcome="Y").outcome_change_p_value is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refused = attribute_distribution_change(
            ABY_GML, _window(0.0, 1), _window(1.0, 2).drop(columns="Y"), "Y"
        )
    assert refused.not_assessable
    assert refused.outcome_change_p_value is None
    assert refused.to_dict()["outcome_change_p_value"] is None


def test_attribution_to_dict_carries_the_refusal_and_the_raw_contribution():
    """Audit A7/A8/A9: dropping not_assessable, writing None as 0.0 or dropping
    contribution in to_dict passed every causal file."""
    refused = AttributionResult(outcome="Y", not_assessable=["the reason"])
    out = refused.to_dict()
    assert out["not_assessable"] == ["the reason"]
    assert out["outcome_change"] is None
    assert out["contributions"] == []

    measured = AttributionResult(
        outcome="Y",
        contributions=[NodeContribution(node="A", share=-0.7, contribution=-0.21)],
        outcome_change=0.3,
        outcome_change_p_value=0.001,
    )
    row = measured.to_dict()["contributions"][0]
    assert row == {"node": "A", "share": pytest.approx(-0.7), "contribution": pytest.approx(-0.21)}
    assert measured.to_dict()["outcome_change"] == pytest.approx(0.3)
    assert measured.to_dict()["not_assessable"] == []


def test_counterfactual_to_dict_keeps_a_missing_effect_missing_and_its_notes():
    """Audit C6/C7: a None effect written as 0.0 or notes dropped passed every file."""
    refused = CounterfactualResult(treatment="T", outcome="Y", notes=["why not"])
    out = refused.to_dict()
    assert out["effect"] is None and out["counterfactual_value"] is None
    assert out["notes"] == ["why not"]
    measured = CounterfactualResult(
        treatment="T", outcome="Y", factual_value=0.0, counterfactual_value=2.9, effect=2.9
    )
    assert measured.to_dict()["effect"] == pytest.approx(2.9)


def test_discrimination_path_to_dict_carries_each_kind_and_its_verdict():
    """Audit G18/G19: dropping the verdict or forcing every kind to 'indirect' in
    to_dict passed every graph file."""
    g = CausalFairnessGraph()
    g.add_variable("gender", protected=True)
    g.add_variable("education", mediator=True)
    g.add_variable("zip", proxy=True)
    g.add_variable("hiring", outcome=True)
    for a, b in [
        ("gender", "hiring"),
        ("gender", "education"),
        ("education", "hiring"),
        ("gender", "zip"),
        ("zip", "hiring"),
    ]:
        g.add_edge(a, b)
    paths = {p["kind"]: p for p in g.summary()["paths"]}
    assert sorted(paths) == ["direct", "indirect", "proxy"]
    assert paths["direct"]["verdict"].startswith("DIRECT discrimination")
    assert paths["indirect"]["verdict"].startswith("INDIRECT effect")
    assert paths["proxy"]["verdict"].startswith("PROXY discrimination")
    assert paths["proxy"]["mediators"] == ["zip"]
