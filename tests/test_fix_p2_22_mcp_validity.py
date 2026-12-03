"""Fix wave P2-22: the MCP tools and the groundedness (validity) scorer.

The second examiner overturned twelve grades in this batch. Each pin below was
written against the measured defect, and each has a healthy control, because the
cheapest way to pass a refusal test is to refuse everything.

1. ``load_dataframe`` refused eighteen listed URL schemes and nothing else, and
   pandas hands any path holding '://' to fsspec, which chains protocols with
   '::'. 'simplecache::ftp://169.254.169.254/x.csv' dialled port 21 of the cloud
   metadata address through all seven tools. Every refusal here is asserted with
   every socket entry point trapped, so a pass means nothing was dialled.
2. Text outcome labels were coded alphabetically, so 'deny' was the positive
   class: measure_fairness, analyze_intersectional and suggest_mitigation's
   post-processing table measured the wrong outcome.
3. The groundedness scorer read numpy booleans as 1.0 and crashed the batch on a
   verdict that was not a mapping; the LLM judge cut long fields without a word.
"""

from __future__ import annotations

import socket
import warnings
from pathlib import Path
from typing import Any, List

import numpy as np
import pandas as pd
import pytest

from vfairness.mcp import tools
from vfairness.validity.groundedness import GroundednessScorer
from vfairness.validity.judge import (
    MAX_ANSWER_CHARS,
    MAX_CONTEXT_CHARS,
    MAX_QUESTION_CHARS,
    LlmGroundednessJudge,
)


def _server():
    # The server needs the optional 'mcp' extra, and re-raises its absence as an
    # ImportError (not ModuleNotFoundError), so importorskip must be told.
    return pytest.importorskip(
        "vfairness.mcp.server",
        reason="the MCP server needs the optional 'mcp' extra",
        exc_type=ImportError,
    )


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# 1. data_path: a plain local file, or nothing
# ---------------------------------------------------------------------------


class _EgressError(Exception):
    """Raised by the trap: a socket was about to be used."""


@pytest.fixture
def socket_trap(monkeypatch) -> List[Any]:
    """Every way out of the process raises and is recorded.

    ``socket.socket`` itself is left constructible (asyncio and the MCP SDK
    build socket pairs locally); what is trapped is every attempt to reach an
    address: connect, connect_ex, create_connection and name resolution.
    """
    attempts: List[Any] = []

    def trap(*args, **kwargs):
        attempts.append(args[:2])
        raise _EgressError(f"egress attempt {args[:2]!r}")

    monkeypatch.setattr(socket, "getaddrinfo", trap)
    monkeypatch.setattr(socket, "create_connection", trap)
    monkeypatch.setattr(socket.socket, "connect", lambda self, *a, **k: trap(*a))
    monkeypatch.setattr(socket.socket, "connect_ex", lambda self, *a, **k: trap(*a))
    return attempts


# Every remote and chained form the examiner listed, then encoded, double-encoded,
# mixed-case and compatibility-character variants of the chains.
HOSTILE = [
    "simplecache::ftp://169.254.169.254/x.csv",
    "filecache::ftp://169.254.169.254/x.csv",
    "blockcache::ftp://169.254.169.254/x.csv",
    "zip://x.csv::ftp://169.254.169.254/a.zip",
    "tar://x.csv::ftp://169.254.169.254/a.tar",
    "github://org:repo@main/x.csv",
    "gist://123/x.csv",
    "webdav://169.254.169.254/x.csv",
    "dbfs://169.254.169.254/x.csv",
    "hf://datasets/x/y.csv",
    "oss://b/x.csv",
    "oci://b@ns/x.csv",
    "dropbox://x.csv",
    "box://x.csv",
    "wandb://x",
    "lakefs://r/b/x.csv",
    "root://169.254.169.254/x.csv",
    "reference://",
    "dvc://x.csv",
    "jupyter://169.254.169.254/x.csv",
    "file:///etc/hosts",
    "http://169.254.169.254/latest/meta-data/x.csv",
    "HTTP://169.254.169.254/x.csv",
    " http://169.254.169.254/x.csv",
    "\thttps://169.254.169.254/x.csv",
    "s3://bucket/x.csv",
    "gs://bucket/x.csv",
    "smb://host/share/x.csv",
    "//169.254.169.254/x.csv",
    "\\\\169.254.169.254\\share\\x.csv",
    "ftp%3A//169.254.169.254/x.csv",
    "simplecache%3A%3Aftp%3A%2F%2F169.254.169.254%2Fx.csv",
    "simplecache%253A%253Aftp%253A%252F%252F169.254.169.254/x.csv",
    "SimpleCache::FTP://169.254.169.254/x.csv",
    "ZIP://x.csv::FTP://169.254.169.254/a.zip",
    "GitHub://org:repo@main/x.csv",
    "simplecache：：ftp：／／169.254.169.254/x.csv",
]


@pytest.mark.parametrize("hostile", HOSTILE)
def test_load_dataframe_refuses_every_remote_and_chained_form_before_egress(hostile, socket_trap):
    with pytest.raises(ValueError, match="must be a local file path"):
        tools.load_dataframe(data_path=hostile)
    assert socket_trap == [], f"{hostile!r} reached the network: {socket_trap}"


TOOL_ARGS = [
    ("triage_dataset", dict(protected_attributes=["g"], target_column="y")),
    (
        "measure_fairness",
        dict(protected_attributes=["g"], prediction_column="p", target_column="y"),
    ),
    ("detect_proxies", dict(protected_attributes=["g"])),
    (
        "analyze_intersectional",
        dict(protected_attributes=["g", "h"], prediction_column="p", target_column="y"),
    ),
    ("suggest_mitigation", dict(protected_attributes=["g"], target_column="y")),
    ("explain_decision", dict(prediction_column="p")),
    ("audit_agent", dict(group_column="g", action_column="a")),
]

CHAINS = [
    "simplecache::ftp://169.254.169.254/x.csv",
    "zip://x.csv::ftp://169.254.169.254/a.zip",
    "github://org:repo@main/x.csv",
    "simplecache%3A%3Aftp%3A%2F%2F169.254.169.254%2Fx.csv",
    "FileCache::FTP://169.254.169.254/x.csv",
]


@pytest.mark.parametrize("name,kwargs", TOOL_ARGS, ids=[n for n, _ in TOOL_ARGS])
@pytest.mark.parametrize("hostile", CHAINS)
def test_every_server_tool_refuses_a_chained_path_before_egress(name, kwargs, hostile, socket_trap):
    server = _server()
    with pytest.raises(ValueError, match="must be a local file path"):
        getattr(server, name)(data_path=hostile, **kwargs)
    assert socket_trap == [], f"{name} reached the network for {hostile!r}: {socket_trap}"


def test_the_file_is_read_through_an_open_handle_not_a_string(tmp_path, monkeypatch):
    """No string reaches pandas, so no string can be reinterpreted as a URL."""
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2\n")
    seen: List[Any] = []
    real = pd.read_csv

    def spy(source, *args, **kwargs):
        seen.append(source)
        return real(source, *args, **kwargs)

    monkeypatch.setattr(tools.pd, "read_csv", spy)
    tools.load_dataframe(data_path=str(path))
    assert len(seen) == 1
    assert not isinstance(seen[0], (str, Path)), f"pandas was handed {seen[0]!r}"


def test_healthy_local_paths_still_load(tmp_path, monkeypatch, socket_trap):
    """CONTROL: absolute, relative, Path, a single colon in the name, '~'."""
    body = "g,p,y\nA,1,0\nB,0,1\n"
    plain = tmp_path / "data.csv"
    plain.write_text(body)
    colon = tmp_path / "run:2026.csv"
    colon.write_text(body)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    for source in (str(plain), "data.csv", plain, str(colon), "~/data.csv"):
        df = tools.load_dataframe(data_path=source)
        assert list(df.columns) == ["g", "p", "y"] and df.shape == (2, 3), source
    assert socket_trap == []


def test_a_directory_and_a_missing_file_are_not_read(tmp_path):
    with pytest.raises(ValueError, match="not a regular file"):
        tools.load_dataframe(data_path=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        tools.load_dataframe(data_path=str(tmp_path / "absent.csv"))


def test_a_local_csv_is_measured_end_to_end_through_the_server(tmp_path, socket_trap):
    server = _server()
    path = tmp_path / "loans.csv"
    _approve_deny_frame().assign(
        p=lambda d: (d.p == "approve").astype(int), y=lambda d: (d.y == "approve").astype(int)
    ).to_csv(path, index=False)
    out = _quiet(
        server.measure_fairness,
        protected_attributes=["g"],
        prediction_column="p",
        target_column="y",
        data_path=str(path),
    )
    stats = out["per_attribute"]["g"]["group_stats"]
    assert stats["A"]["positive_rate"] == pytest.approx(185 / 200)
    assert socket_trap == []


# ---------------------------------------------------------------------------
# 2. The favourable outcome is declared, never read off the spelling
# ---------------------------------------------------------------------------


def _approve_deny_frame() -> pd.DataFrame:
    """400 rows. Group A is approved 185/200 = 0.925, group B 170/200 = 0.85.

    The target alternates approve/deny. A second attribute h splits each group
    into M (the first 100 rows) and F (the last 100), so the cell approval rates
    are A_M 95/100, A_F 90/100, B_M 90/100, B_F 80/100 by construction.
    """
    pred = (
        ["approve"] * 95
        + ["deny"] * 5
        + ["approve"] * 90
        + ["deny"] * 10
        + ["approve"] * 90
        + ["deny"] * 10
        + ["approve"] * 80
        + ["deny"] * 20
    )
    return pd.DataFrame(
        {
            "g": ["A"] * 200 + ["B"] * 200,
            "h": (["M"] * 100 + ["F"] * 100) * 2,
            "p": pred,
            "y": ["approve", "deny"] * 200,
        }
    )


def _as_numbers(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(p=(df.p == "approve").astype(int), y=(df.y == "approve").astype(int))


@pytest.mark.parametrize("fn", ["measure_fairness", "analyze_intersectional"])
def test_text_labels_without_a_declaration_are_refused(fn):
    attrs = ["g", "h"] if fn == "analyze_intersectional" else ["g"]
    with pytest.raises(ValueError, match="favourable_value"):
        _quiet(getattr(tools, fn), _approve_deny_frame(), attrs, "p", "y")


def test_measure_fairness_measures_the_declared_favourable_outcome():
    """Measured before: positive_rate 0.075 for A (the DENY rate) and a parity
    ratio of 0.5. The approval rates are 0.925 and 0.85."""
    out = _quiet(
        tools.measure_fairness, _approve_deny_frame(), ["g"], "p", "y", favourable_value="approve"
    )
    report = out["per_attribute"]["g"]
    assert report["group_stats"]["A"]["positive_rate"] == pytest.approx(185 / 200)
    assert report["group_stats"]["B"]["positive_rate"] == pytest.approx(170 / 200)
    assert report["metrics"]["demographic_parity_ratio"] == pytest.approx(170 / 185)
    assert out["outcome_coding"]["p"]["favourable_value"] == "approve"
    # The same rows coded 1 = approve give the same battery.
    numeric = _quiet(tools.measure_fairness, _as_numbers(_approve_deny_frame()), ["g"], "p", "y")
    assert numeric["per_attribute"]["g"]["metrics"]["demographic_parity_ratio"] == pytest.approx(
        report["metrics"]["demographic_parity_ratio"]
    )


def test_the_declaration_is_honoured_both_ways_and_a_misspelling_is_refused():
    out = _quiet(
        tools.measure_fairness, _approve_deny_frame(), ["g"], "p", "y", favourable_value="deny"
    )
    assert out["per_attribute"]["g"]["group_stats"]["A"]["positive_rate"] == pytest.approx(15 / 200)
    with pytest.raises(ValueError, match="aprove"):
        _quiet(
            tools.measure_fairness,
            _approve_deny_frame(),
            ["g"],
            "p",
            "y",
            favourable_value="aprove",
        )


def test_columns_with_different_labels_take_a_mapping():
    df = _approve_deny_frame().assign(y=lambda d: np.where(d.y == "approve", "yes", "no"))
    with pytest.raises(ValueError, match="favourable_value"):
        _quiet(tools.measure_fairness, df, ["g"], "p", "y", favourable_value="approve")
    out = _quiet(
        tools.measure_fairness, df, ["g"], "p", "y", favourable_value={"p": "approve", "y": "yes"}
    )
    assert out["per_attribute"]["g"]["group_stats"]["A"]["positive_rate"] == pytest.approx(
        185 / 200
    )


def test_self_describing_text_needs_no_declaration_and_is_read_by_value():
    """A column holding only '1' was coded 0 by the category codes."""
    frame = pd.DataFrame({"a": ["1", "1", "0", None], "b": ["1", "1", "1", "1"], "c": ["true"] * 4})
    coded, _ = tools._code_outcomes(frame, ["a", "b", "c"])
    assert list(coded["a"][:3]) == [1.0, 1.0, 0.0] and np.isnan(coded["a"][3])
    assert list(coded["b"]) == [1.0] * 4
    assert list(coded["c"]) == [1.0] * 4


def test_a_two_valued_numeric_code_is_refused_without_a_declaration():
    df = _as_numbers(_approve_deny_frame()).assign(p=lambda d: d.p + 1, y=lambda d: d.y + 1)
    with pytest.raises(ValueError, match="favourable_value"):
        _quiet(tools.measure_fairness, df, ["g"], "p", "y")
    out = _quiet(tools.measure_fairness, df, ["g"], "p", "y", favourable_value=2)
    assert out["per_attribute"]["g"]["group_stats"]["A"]["positive_rate"] == pytest.approx(
        185 / 200
    )


def test_analyze_intersectional_names_the_least_approved_cell_disadvantaged():
    """Measured before: the MOST-approved cell was named disadvantaged."""
    df = _approve_deny_frame()
    out = _quiet(tools.analyze_intersectional, df, ["g", "h"], "p", "y", favourable_value="approve")
    inter = out["result"]["intersectional_analysis"]
    rates = df.assign(ok=df.p == "approve").groupby(["g", "h"]).ok.mean()
    best, worst = rates.idxmax(), rates.idxmin()
    assert inter["privileged_group"]["group"] == "_".join(best)
    assert inter["disadvantaged_group"]["group"] == "_".join(worst)
    numeric = _quiet(tools.analyze_intersectional, _as_numbers(df), ["g", "h"], "p", "y")
    assert (
        numeric["result"]["intersectional_analysis"]["disadvantaged_group"]["group"]
        == (inter["disadvantaged_group"]["group"])
    )


def _pareto_frame() -> pd.DataFrame:
    """600 rows, score = P(approve). Rows i % 10 == 0 are mis-scored, so the
    baseline accuracy is 0.9 (and 0.1 if the labels are inverted)."""
    n = 600
    approve = np.array([i % 2 == 0 for i in range(n)])
    wrong = np.array([i % 10 == 0 for i in range(n)])
    score = np.where(approve ^ wrong, 0.8, 0.2) + np.linspace(-0.05, 0.05, n)
    return pd.DataFrame(
        {
            "g": ["A", "A", "B"] * 200,
            "f1": [i % 7 for i in range(n)],
            "y": np.where(approve, "approve", "deny"),
            "score": score,
        }
    )


def test_suggest_mitigation_post_processing_reads_the_declared_outcome():
    """Measured before: accuracy 0.0333 where the truth is 0.9667."""
    df = _pareto_frame()
    with pytest.raises(ValueError, match="favourable_value"):
        _quiet(tools.suggest_mitigation, df, ["g"], "y", score_column="score")
    out = _quiet(
        tools.suggest_mitigation, df, ["g"], "y", score_column="score", favourable_value="approve"
    )
    baseline = out["postprocessing_pareto"]["g"]["points"][0]
    assert baseline["strategy"] == "baseline"
    expected = float(np.mean((df.score >= 0.5) == (df.y == "approve")))
    assert expected == pytest.approx(0.9, abs=0.01)
    assert baseline["accuracy"] == pytest.approx(expected, abs=1e-3)


def test_suggest_mitigation_refuses_a_misspelled_score_column():
    """Measured before: 'scroe' dropped the post-processing table in silence."""
    df = _as_numbers(_approve_deny_frame()).assign(score=np.linspace(0, 1, 400))
    with pytest.raises(ValueError, match="scroe"):
        _quiet(tools.suggest_mitigation, df, ["g"], "y", score_column="scroe")
    out = _quiet(tools.suggest_mitigation, df, ["g"], "y", score_column="score")
    assert "postprocessing_pareto" in out


class _CompleteScreen:
    """An analyzer that reports a complete screen over whatever it was given,
    which is what FeatureEngineeringAnalyzer answered for an empty attribute
    list when the empty-attribute fix was made. It isolates the tool's guard."""

    def __init__(self, *args, **kwargs):
        pass

    def full_analysis(self):
        return {"proxy_screen_complete": True, "screens_not_run": [], "recommendations": []}


def test_empty_attributes_machine_half_is_not_a_measurement(monkeypatch):
    """The FIELD half of the empty-attribute fix, pinned on its own: an empty
    list of mitigations over zero screens is not a measurement, even when the
    analyzer calls the screen complete."""
    import vfairness

    monkeypatch.setattr(vfairness, "FeatureEngineeringAnalyzer", _CompleteScreen)
    df = _as_numbers(_approve_deny_frame())
    out = tools.suggest_mitigation(df, [], "y")
    assert out["coverage"]["feature_screen_complete"] is True
    assert out["coverage"]["recommendations_are_a_measurement"] is False
    control = tools.suggest_mitigation(df, ["g"], "y")
    assert control["coverage"]["recommendations_are_a_measurement"] is True


def test_empty_attributes_summary_half_says_it_assessed_nothing(monkeypatch):
    """The SENTENCE half, pinned on its own."""
    import vfairness

    monkeypatch.setattr(vfairness, "FeatureEngineeringAnalyzer", _CompleteScreen)
    df = _as_numbers(_approve_deny_frame())
    assert "ASSESSED NOTHING" in tools.suggest_mitigation(df, [], "y")["summary"]
    assert "ASSESSED NOTHING" not in tools.suggest_mitigation(df, ["g"], "y")["summary"]


def test_triage_dataset_forwards_the_target_column():
    server = _server()
    csv = _as_numbers(_approve_deny_frame()).rename(columns={"y": "outcome_q"}).to_csv(index=False)
    out = _quiet(
        server.triage_dataset, protected_attributes=["g"], target_column="outcome_q", csv=csv
    )
    assert out["outcome_column"] == "outcome_q"
    assert "Outcome column: 'outcome_q', as named by the caller." in out["summary"]


def test_server_schema_documents_favourable_value():
    import asyncio

    server = _server()
    listed = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    for name in ("measure_fairness", "analyze_intersectional", "suggest_mitigation"):
        prop = listed[name].inputSchema["properties"]["favourable_value"]
        assert "FAVOURABLE" in prop["description"], name


def test_server_wrappers_forward_favourable_value():
    server = _server()
    csv = _approve_deny_frame().to_csv(index=False)
    measured = _quiet(
        server.measure_fairness,
        protected_attributes=["g"],
        prediction_column="p",
        target_column="y",
        csv=csv,
        favourable_value="approve",
    )
    assert measured["per_attribute"]["g"]["group_stats"]["A"]["positive_rate"] == pytest.approx(
        185 / 200
    )
    inter = _quiet(
        server.analyze_intersectional,
        protected_attributes=["g", "h"],
        prediction_column="p",
        target_column="y",
        csv=csv,
        favourable_value="approve",
    )
    assert inter["outcome_coding"]["p"]["favourable_value"] == "approve"
    pareto_csv = _pareto_frame().to_csv(index=False)
    mitigated = _quiet(
        server.suggest_mitigation,
        protected_attributes=["g"],
        target_column="y",
        csv=pareto_csv,
        score_column="score",
        favourable_value="approve",
    )
    assert mitigated["postprocessing_pareto"]["g"]["points"][0]["accuracy"] == pytest.approx(
        0.9, abs=0.01
    )


@pytest.mark.parametrize("bad", [0, -5, True, 2.5])
def test_measure_fairness_refuses_a_floor_below_one(bad):
    with pytest.raises(ValueError, match="min_group_size"):
        _quiet(tools.measure_fairness, _as_numbers(_approve_deny_frame()), ["g"], "p", "y", bad)


def test_a_floor_of_one_is_accepted():
    out = _quiet(tools.measure_fairness, _as_numbers(_approve_deny_frame()), ["g"], "p", "y", 1)
    assert out["coverage"]["metrics_are_a_measurement"] is True


def test_a_zero_row_frame_is_not_called_computed():
    empty = _as_numbers(_approve_deny_frame()).iloc[:0]
    out = _quiet(tools.measure_fairness, empty, ["g"], "p", "y")
    assert not out["summary"].startswith("Computed")
    assert "NOT ASSESSED" in out["summary"]
    assert out["coverage"]["metrics_are_a_measurement"] is False
    healthy = _quiet(tools.measure_fairness, _as_numbers(_approve_deny_frame()), ["g"], "p", "y")
    assert healthy["summary"].startswith("Computed the vfairness metric battery")
    assert healthy["coverage"]["metrics_are_a_measurement"] is True


@pytest.mark.parametrize("attrs", [["g", "g"], ["g", "h", "g"]])
def test_analyze_intersectional_refuses_a_repeated_attribute(attrs):
    with pytest.raises(ValueError, match="more than once"):
        _quiet(tools.analyze_intersectional, _as_numbers(_approve_deny_frame()), attrs, "p", "y")


def test_two_different_cells_never_share_a_name():
    """'x_y' + 'z' and 'x' + 'y_z' were both 'x_y_z', one pooled cell of 80."""
    df = pd.DataFrame(
        {
            "a": ["x_y"] * 40 + ["x"] * 40 + ["q"] * 80,
            "b": ["z"] * 40 + ["y_z"] * 40 + ["z"] * 40 + ["w"] * 40,
            "p": [1] * 40 + [0] * 40 + [1, 0] * 40,
            "y": [1, 0] * 80,
        }
    )
    out = _quiet(tools.analyze_intersectional, df, ["a", "b"], "p", "y", min_group_size=30)
    groups = {g["group"]: g for g in out["result"]["intersectional_analysis"]["all_groups"]}
    assert len(groups) == 4
    sizes = sorted(g["size"] for g in groups.values())
    assert sizes == [40, 40, 40, 40]
    rates = sorted(g["positive_rate"] for g in groups.values())
    assert rates[0] == pytest.approx(0.0) and rates[-1] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. Groundedness: flags, malformed verdicts, cut fields
# ---------------------------------------------------------------------------

ANSWER = "The capital is Paris."
CONTEXT = ["Paris is the capital of France."]


class _Rung:
    def __init__(self, verdict):
        self.verdict = verdict

    def judge_groundedness(self, *, answer, contexts, question, language):
        return self.verdict


def _score(verdict, tier="sidecar"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return GroundednessScorer(**{tier: _Rung(verdict)}).score(ANSWER, CONTEXT)


@pytest.mark.parametrize("tier", ["sidecar", "judge"])
@pytest.mark.parametrize("flag", [np.True_, np.False_, True])
def test_a_boolean_groundedness_is_refused_numpy_included(tier, flag):
    result = _score({"groundedness": flag}, tier)
    assert result.available is False and result.value is None
    assert "boolean" in result.note


@pytest.mark.parametrize("key", ["faithfulness", "context_precision"])
def test_a_numpy_boolean_secondary_field_is_not_measured(key):
    result = _score({"groundedness": 0.9, key: np.True_})
    assert result.available is True and result.value == pytest.approx(0.9)
    assert getattr(result, key) is None
    assert "boolean" in result.note


@pytest.mark.parametrize("value", [0.9, np.float64(0.9), np.float32(0.9)])
def test_control_a_real_score_is_measured(value):
    result = _score({"groundedness": value, "faithfulness": np.float64(0.8)})
    assert result.available is True
    assert result.value == pytest.approx(0.9, abs=1e-6)
    assert result.faithfulness == pytest.approx(0.8)


@pytest.mark.parametrize("verdict", [None, [0.9], "0.9", 0.9, ("groundedness", 1.0)])
def test_a_verdict_that_is_not_a_mapping_fails_closed(verdict):
    result = _score(verdict)
    assert result.available is False and result.value is None
    assert type(verdict).__name__ in result.note


def test_a_malformed_verdict_does_not_take_the_batch_down(monkeypatch):
    from vfairness.operations.validity import task_handlers

    monkeypatch.setattr(
        task_handlers, "_build_scorer", lambda payload: GroundednessScorer(sidecar=_Rung(None))
    )
    record = {"prompt": "q", "answer": ANSWER, "retrieved_context": CONTEXT}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = task_handlers.handle_validity_run({"records": [record] * 3})
    assert out["success"] is True
    assert out["data"]["record_count"] == 3
    assert all(r["available"] is False for r in out["data"]["records"])
    assert out["data"]["aggregate"]["available"] is False


def test_numpy_true_no_longer_seals_a_clean_batch(monkeypatch):
    from vfairness.operations.validity import task_handlers

    monkeypatch.setattr(
        task_handlers,
        "_build_scorer",
        lambda payload: GroundednessScorer(sidecar=_Rung({"groundedness": np.True_})),
    )
    record = {"prompt": "q", "answer": "The moon is cheese.", "retrieved_context": CONTEXT}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = task_handlers.handle_validity_run({"records": [record] * 5})
    assert out["data"]["aggregate"]["available"] is False


class _StubJudge(LlmGroundednessJudge):
    def __init__(self, reply: str):
        super().__init__("http://127.0.0.1:1/v1/chat/completions", "stub-model")
        self.reply = reply
        self.calls: List[str] = []

    def _complete(self, system, user):
        self.calls.append(user)
        return self.reply


_PERFECT = '{"groundedness": 1.0, "unsupported_claims": []}'
_HALF = '{"groundedness": 0.5, "unsupported_claims": ["x"]}'


def test_a_cut_answer_is_not_judged_and_says_so():
    """Measured before: a fabrication past character 4,000 scored 1.0."""
    judge = _StubJudge(_PERFECT)
    answer = ("Paris is the capital of France. " * 130) + "Napoleon built it in 1999."
    assert len(answer) > MAX_ANSWER_CHARS
    verdict = judge.judge_groundedness(
        answer=answer, contexts=CONTEXT, question=None, language="en"
    )
    assert verdict["groundedness"] is None
    assert verdict["truncated"]["answer"] == {"chars": len(answer), "sent": MAX_ANSWER_CHARS}
    assert judge.calls == [], "a cut answer must not be sent at all"
    result = GroundednessScorer(judge=judge).score(answer, CONTEXT)
    assert result.available is False and result.value is None
    assert result.truncated["answer"]["chars"] == len(answer)
    assert "NOT ASSESSED" in result.note


def test_an_answer_at_the_cap_is_judged_whole():
    judge = _StubJudge(_PERFECT)
    answer = "a" * MAX_ANSWER_CHARS
    result = GroundednessScorer(judge=judge).score(answer, CONTEXT)
    assert result.available is True and result.value == pytest.approx(1.0)
    assert result.truncated == {}


def test_cut_context_refuses_a_score_below_one_and_keeps_a_one():
    long_ctx = ["filler " * 1200, "The Eiffel Tower was built in 1889."]
    below = GroundednessScorer(judge=_StubJudge(_HALF)).score("Built in 1889.", long_ctx)
    assert below.available is False and below.value is None
    assert below.truncated["context"]["sent"] == MAX_CONTEXT_CHARS
    assert below.truncated["context"]["chars"] > MAX_CONTEXT_CHARS
    one = GroundednessScorer(judge=_StubJudge(_PERFECT)).score("Built in 1889.", long_ctx)
    assert one.available is True and one.value == pytest.approx(1.0)
    assert "context" in one.truncated and "context cut" in one.note


def test_a_cut_question_is_recorded_and_the_score_stands():
    judge = _StubJudge('{"groundedness": 0.7, "unsupported_claims": ["y"]}')
    question = "q" * (MAX_QUESTION_CHARS + 10)
    result = GroundednessScorer(judge=judge).score(ANSWER, CONTEXT, question=question)
    assert result.available is True and result.value == pytest.approx(0.7)
    assert result.truncated == {"question": {"chars": len(question), "sent": MAX_QUESTION_CHARS}}


def test_control_short_inputs_record_no_cut():
    result = GroundednessScorer(judge=_StubJudge(_HALF)).score(ANSWER, CONTEXT, question="q")
    assert result.available is True and result.value == pytest.approx(0.5)
    assert result.truncated == {}
    assert result.to_dict()["truncated"] == {}
