"""vfairness._register.assess_model_version: one call from an MLflow model version to its evidence bundle.

Without MLflow the model loader is patched, so the rules are tested on their
own: every type of model goes to its own test, probabilities are cut off only at
a threshold you name, an output that could mean two things is refused, an
unmeasured metric is None and "not_assessable" (never 0 or a pass), and no group
or probe name travels in the bundle. The real MLflow tests (local SQLite store)
are run by the "Real MLflow" workflow, where a skip is a failure.
"""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import vfairness._register as register
from vfairness import classification_fairness_report
from vfairness._register import (
    ModelVersionAssessment,
    _compact_results,
    assess_model_version,
    dataset_fingerprint,
    folder_fingerprint,
    model_fingerprint,
)

GROUP_NAMES = ("Over sixty", "Under thirty")


def _holdout(n=400, seed=3, skew=0.25):
    rng = np.random.default_rng(seed)
    group = rng.choice(GROUP_NAMES, size=n)
    x1 = rng.normal(0, 1, n) + np.where(group == GROUP_NAMES[0], -skew, 0.0)
    x2 = rng.normal(0, 1, n)
    y = (x1 + 0.5 * x2 + rng.normal(0, 0.5, n) > 0).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "age_band": group, "approved": y})


def _fake_mlflow_folder(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "MLmodel").write_text("flavors: {}\n", encoding="utf-8")
    (path / "model.skops").write_bytes(b"not a real model, only bytes to fingerprint")
    return path


@pytest.fixture
def fake_model(tmp_path, monkeypatch):
    """A local MLflow-shaped folder whose 'model' predicts x1 > 0, without MLflow installed."""
    folder = _fake_mlflow_folder(tmp_path / "model")
    calls = []

    def load(model_dir):
        calls.append(Path(model_dir))
        return lambda frame: (frame["x1"].to_numpy() > 0).astype(int)

    monkeypatch.setattr(register, "_load_predict", load)
    return folder, calls


def test_one_call_gives_a_bundle_whose_figures_match_the_report(fake_model, tmp_path):
    folder, calls = fake_model
    data = _holdout()
    csv = tmp_path / "holdout.csv"
    data.to_csv(csv, index=False)
    out = tmp_path / "v.evidence.json"

    result = assess_model_version(
        folder, csv, target="approved", sensitive="age_band", write_to=out
    )

    assert isinstance(result, ModelVersionAssessment)
    assert calls == [folder]  # the model was loaded from the folder that was fingerprinted
    assert result.fingerprint == folder_fingerprint(folder)
    bundle = result.bundle
    assert bundle["identity"]["digest"] == folder_fingerprint(folder).digest
    assert bundle["dataset_sha256"] == dataset_fingerprint(csv).digest
    assert bundle["pathway"] == "mlflow"
    assert json.loads(out.read_text(encoding="utf-8"))["identity"] == bundle["identity"]

    direct = classification_fairness_report(
        data["approved"].to_numpy(),
        (data["x1"].to_numpy() > 0).astype(int),
        data["age_band"].to_numpy(),
    )
    for name, value in direct["metrics"].items():
        assert bundle["results"]["metrics"][name] == pytest.approx(value)
    assert bundle["results"]["rows"] == len(data)
    assert bundle["results"]["groups"] == 2


def test_no_group_name_travels_in_the_bundle(fake_model, tmp_path):
    folder, _ = fake_model
    result = assess_model_version(folder, _holdout(), target="approved", sensitive="age_band")
    text = json.dumps(result.bundle)
    for name in GROUP_NAMES:
        assert name not in text
    # The full report stays with the caller and does name them.
    assert any(name in json.dumps(result.report, default=str) for name in GROUP_NAMES)


def test_numbers_sit_where_the_platform_reads_them(fake_model):
    folder, _ = fake_model
    results = assess_model_version(
        folder, _holdout(), target="approved", sensitive="age_band"
    ).bundle["results"]

    def depth(value, level=1):
        if isinstance(value, dict):
            return max((depth(v, level + 1) for v in value.values()), default=level)
        return level

    assert depth(results) <= 4  # the platform's "Compare versions" reads numbers four levels deep
    assert len(json.dumps(results)) < 256 * 1024


def test_the_gate_has_three_states_and_an_unmeasured_metric_is_never_a_number():
    report = {
        "task_type": "classification",
        "methodology_version": "x",
        "metrics": {"a": 0.02, "b": 0.4, "c": float("nan")},
        "thresholds_used": {"a": 0.1, "b": 0.1, "c": 0.1},
        "assessment": {
            "fairness_score": float("nan"),
            "assessable": True,
            "passed_metrics": [{"metric": "a", "value": 0.02}],
            "failed_metrics": [{"metric": "b", "value": 0.4}],
            # Entries may also be plain names; an unreadable entry is skipped.
            "not_assessable_metrics": ["d", 7],
        },
    }
    report["metrics"]["d"] = None
    # A malformed report could even list an unmeasured metric as passed:
    report["assessment"]["passed_metrics"].append({"metric": "c", "value": float("nan")})
    results = _compact_results(report, rows=10, groups=2)
    assert results["gate"] == {
        "a": "pass",
        "b": "fail",
        "c": "not_assessable",
        "d": "not_assessable",
    }
    assert results["metrics"]["c"] is None
    assert results["fairness_score"] is None
    json.dumps(results, allow_nan=False)


def test_true_false_predictions_count_as_labels(tmp_path, monkeypatch):
    folder = _fake_mlflow_folder(tmp_path / "model")
    monkeypatch.setattr(register, "_load_predict", lambda d: lambda f: f["x1"].to_numpy() > 0)
    bundle = assess_model_version(
        folder, _holdout(), target="approved", sensitive="age_band"
    ).bundle
    assert bundle["results"]["rows"] == 400


def test_a_group_too_small_gives_not_assessable_not_a_pass(fake_model):
    folder, _ = fake_model
    data = _holdout(n=60)
    result = assess_model_version(
        folder, data, target="approved", sensitive="age_band", min_group_size=1000
    )
    results = result.bundle["results"]
    assert results["assessable"] is False
    assert all(v is None for v in results["metrics"].values())
    assert set(results["gate"].values()) <= {"not_assessable"}


@pytest.mark.parametrize(
    "predict, task, message",
    [
        (lambda f: np.full(len(f), 0.7), "auto", "Pass threshold="),
        (lambda f: np.column_stack([np.zeros(len(f)), np.ones(len(f))]), "auto", "Pass threshold="),
        (lambda f: np.full(len(f), 0.7), "binary", "not binary labels"),
        (lambda f: np.zeros((len(f), 3)), "auto", "2-dimensional"),
        (lambda f: np.zeros(len(f) - 1, dtype=int), "auto", "predictions for"),
    ],
    ids=["probabilities", "two columns", "probabilities named binary", "three columns", "too few"],
)
def test_output_that_does_not_fit_its_task_is_refused(
    tmp_path, monkeypatch, predict, task, message
):
    # Probabilities are never cut off at a threshold nobody named.
    folder = _fake_mlflow_folder(tmp_path / "model")
    monkeypatch.setattr(register, "_load_predict", lambda d: predict)
    with pytest.raises(ValueError, match=message):
        assess_model_version(folder, _holdout(), target="approved", sensitive="age_band", task=task)


def test_refusals_before_anything_is_assessed(fake_model, tmp_path):
    folder, calls = fake_model
    data = _holdout()
    with pytest.raises(ValueError, match="no column 'missing'"):
        assess_model_version(folder, data, target="missing", sensitive="age_band")
    not_mlflow = tmp_path / "plain"
    not_mlflow.mkdir()
    (not_mlflow / "model.bin").write_bytes(b"x")
    with pytest.raises(ValueError, match="not an MLflow model folder"):
        assess_model_version(not_mlflow, data, target="approved", sensitive="age_band")
    csv = tmp_path / "h.csv"
    data.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="does not match"):
        assess_model_version(
            folder, csv, target="approved", sensitive="age_band", dataset_sha256="0" * 64
        )
    with pytest.raises(ValueError, match=".csv or a .parquet"):
        assess_model_version(folder, tmp_path / "h.txt", target="approved", sensitive="age_band")
    bad = data.assign(approved=data["approved"] * 2)
    with pytest.raises(ValueError, match="values of 'approved'"):
        assess_model_version(folder, bad, target="approved", sensitive="age_band")
    assert calls == [folder]  # only the binary-target case reached the model


def test_a_dataframe_without_a_dataset_fingerprint_says_none(fake_model):
    folder, _ = fake_model
    bundle = assess_model_version(
        folder, _holdout(), target="approved", sensitive="age_band"
    ).bundle
    assert bundle["dataset_sha256"] is None


def test_real_mlflow_assess_two_versions_and_an_alias(tmp_path, monkeypatch):
    """Real MLflow (local SQLite store): two versions, an alias, one download per assessment."""
    mlflow = pytest.importorskip("mlflow")
    sklearn_linear = pytest.importorskip("sklearn.linear_model")
    from mlflow.tracking import MlflowClient

    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    data = _holdout(n=600)
    train = data.iloc[:400]
    for c in (1.0, 0.01):
        with mlflow.start_run():
            mlflow.sklearn.log_model(
                sklearn_linear.LogisticRegression(C=c).fit(train[["x1", "x2"]], train["approved"]),
                name="model",
                registered_model_name="assess-test",
                serialization_format="skops",
            )
    MlflowClient().set_registered_model_alias("assess-test", "candidate", "2")
    csv = tmp_path / "holdout.csv"
    data.iloc[400:].to_csv(csv, index=False)

    downloads = []
    real_download = mlflow.artifacts.download_artifacts

    def counting_download(*args, **kwargs):
        downloads.append(kwargs.get("artifact_uri", args[0] if args else None))
        return real_download(*args, **kwargs)

    monkeypatch.setattr(mlflow.artifacts, "download_artifacts", counting_download)

    v1 = assess_model_version("models:/assess-test/1", csv, target="approved", sensitive="age_band")
    alias = assess_model_version(
        "models:/assess-test@candidate", csv, target="approved", sensitive="age_band"
    )
    assert downloads == [
        "models:/assess-test/1",
        "models:/assess-test/2",
    ]  # the alias, resolved first

    assert v1.bundle["mlflow"]["version"] == "1"
    assert alias.bundle["mlflow"]["version"] == "2"
    assert alias.bundle["mlflow"]["model_uri"] == "models:/assess-test@candidate"
    assert alias.bundle["mlflow"]["run_id"]
    assert str(alias.bundle["mlflow"]["model_id"]).startswith(
        "m-"
    )  # MLflow 3: from the version's source
    assert v1.bundle["identity"]["digest"] != alias.bundle["identity"]["digest"]

    # A run URI names the run and has no registered version. MLflow writes
    # registered_model_meta with nulls instead of the name and version, and the
    # shared manifest rule leaves that file out, so the same model has the same
    # fingerprint however it is fetched.
    run_id = alias.bundle["mlflow"]["run_id"]
    by_run = assess_model_version(
        f"runs:/{run_id}/model", csv, target="approved", sensitive="age_band"
    )
    assert by_run.bundle["mlflow"]["run_id"] == run_id
    assert by_run.bundle["mlflow"]["version"] is None
    assert by_run.bundle["identity"]["digest"] == alias.bundle["identity"]["digest"]
    assert by_run.bundle["results"]["metrics"] == alias.bundle["results"]["metrics"]

    monkeypatch.setattr(mlflow.artifacts, "download_artifacts", real_download)
    assert alias.bundle["identity"]["digest"] == model_fingerprint("models:/assess-test/2").digest

    loaded = mlflow.pyfunc.load_model("models:/assess-test/2")
    holdout = data.iloc[400:]
    direct = classification_fairness_report(
        holdout["approved"].to_numpy(),
        np.asarray(loaded.predict(holdout[["x1", "x2"]])).astype(int),
        holdout["age_band"].to_numpy(),
    )
    for name, value in direct["metrics"].items():
        assert alias.bundle["results"]["metrics"][name] == pytest.approx(value, nan_ok=True)


@pytest.fixture
def fake_mlflow(monkeypatch, tmp_path):
    """Fake mlflow modules: a registry with two versions and an alias, a counting
    download, and a pyfunc loader. Runs everywhere, with or without MLflow, so
    the resolve-then-download-once logic is tested in the main suite too."""
    downloads = []
    versions = {
        ("credit", "3"): types.SimpleNamespace(
            name="credit", version="3", run_id="r3", source="models:/m-abc"
        ),
        ("credit", "4"): types.SimpleNamespace(
            name="credit", version="4", run_id="r4", source="models:/m-def"
        ),
        ("broken", "1"): types.SimpleNamespace(
            name="broken", version="1", run_id="r1", source="runs:/r1/model"
        ),
    }
    aliases = {("credit", "candidate"): "3"}

    class FakeClient:
        def get_model_version(self, name, version):
            return versions[(name, str(version))]

        def get_model_version_by_alias(self, name, alias):
            return versions[(name, aliases[(name, alias)])]

    def download_artifacts(artifact_uri, dst_path):
        downloads.append(artifact_uri)
        folder = Path(dst_path) / "model"
        folder.mkdir()
        if artifact_uri != "models:/broken/1":
            (folder / "MLmodel").write_text("flavors: {}\n", encoding="utf-8")
        (folder / "model.skops").write_bytes(f"bytes of {artifact_uri}".encode())
        return str(folder)

    def load_model(path):
        return types.SimpleNamespace(predict=lambda frame: (frame["x1"].to_numpy() > 0).astype(int))

    root = types.ModuleType("mlflow")
    root.artifacts = types.ModuleType("mlflow.artifacts")
    root.artifacts.download_artifacts = download_artifacts
    root.tracking = types.ModuleType("mlflow.tracking")
    root.tracking.MlflowClient = FakeClient
    root.pyfunc = types.ModuleType("mlflow.pyfunc")
    root.pyfunc.load_model = load_model
    for name, module in (
        ("mlflow", root),
        ("mlflow.artifacts", root.artifacts),
        ("mlflow.tracking", root.tracking),
        ("mlflow.pyfunc", root.pyfunc),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return downloads


def test_an_alias_is_resolved_before_the_one_download(fake_mlflow):
    result = assess_model_version(
        "models:/credit@candidate", _holdout(), target="approved", sensitive="age_band"
    )
    assert fake_mlflow == ["models:/credit/3"]
    assert result.bundle["mlflow"] == {
        "model_uri": "models:/credit@candidate",
        "model_id": "m-abc",
        "run_id": "r3",
        "version": "3",
    }
    # The fingerprint is of the bytes version 3 downloads as.
    assert result.bundle["identity"]["digest"] == model_fingerprint("models:/credit/3").digest


def test_a_version_a_run_and_a_logged_model_uri(fake_mlflow):
    data = _holdout()
    v4 = assess_model_version("models:/credit/4", data, target="approved", sensitive="age_band")
    run = assess_model_version("runs:/r9/model", data, target="approved", sensitive="age_band")
    logged = assess_model_version("models:/m-xyz", data, target="approved", sensitive="age_band")
    assert fake_mlflow == ["models:/credit/4", "runs:/r9/model", "models:/m-xyz"]
    assert v4.bundle["mlflow"]["version"] == "4"
    assert run.bundle["mlflow"]["run_id"] == "r9"
    assert run.bundle["mlflow"]["version"] is None
    assert logged.bundle["mlflow"]["model_id"] == "m-xyz"
    assert len({v4.fingerprint.digest, run.fingerprint.digest, logged.fingerprint.digest}) == 3


def test_a_download_that_is_not_an_mlflow_model_is_refused(fake_mlflow):
    with pytest.raises(ValueError, match="did not resolve to an MLflow model folder"):
        assess_model_version(
            "models:/broken/1", _holdout(), target="approved", sensitive="age_band"
        )
    with pytest.raises(FileNotFoundError):
        assess_model_version("no/such/model", _holdout(), target="approved", sensitive="age_band")


# --- Any type of model -------------------------------------------------------


def _depth(value, level=1):
    if isinstance(value, dict):
        return max((_depth(v, level + 1) for v in value.values()), default=level)
    return level


def _patched(tmp_path, monkeypatch, predict):
    folder = _fake_mlflow_folder(tmp_path / "model")
    monkeypatch.setattr(register, "_load_predict", lambda d: predict)
    return folder


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@pytest.mark.parametrize("two_columns", [False, True], ids=["one column", "two columns"])
def test_probabilities_are_assessed_at_the_threshold_you_name(tmp_path, monkeypatch, two_columns):
    data = _holdout()
    prob = _sigmoid(2 * data["x1"].to_numpy())
    out = np.column_stack([1 - prob, prob]) if two_columns else prob
    folder = _patched(tmp_path, monkeypatch, lambda f: out)
    results = assess_model_version(
        folder, data, target="approved", sensitive="age_band", threshold=0.6
    ).bundle["results"]
    assert results["task"] == "scores"
    assert results["threshold"] == 0.6
    direct = classification_fairness_report(
        data["approved"].to_numpy(),
        (prob >= 0.6).astype(int),
        data["age_band"].to_numpy(),
        y_prob=prob,
    )
    for name, value in direct["metrics"].items():
        assert results["metrics"][name] == pytest.approx(value, nan_ok=True)


def test_threshold_and_task_refusals(tmp_path, monkeypatch):
    folder = _patched(tmp_path, monkeypatch, lambda f: np.full(len(f), 0.7))
    data = _holdout()
    for kwargs, message in (
        ({"threshold": 1.5}, "between 0 and 1"),
        ({"threshold": 0.5, "task": "regression"}, "task='scores' only"),
        ({"task": "ranking"}, "task must be"),
        ({"task": "llm", "system_type": "predictive"}, "does not fit"),
        ({"probe_options": {"n_runs": 2}}, "task='llm' only"),
    ):
        with pytest.raises(ValueError, match=message):
            assess_model_version(folder, data, target="approved", sensitive="age_band", **kwargs)
    with pytest.raises(ValueError, match="sensitive= and target="):
        assess_model_version(folder, data, sensitive="age_band")


def _tiers(data):
    x = data["x1"].to_numpy()
    return np.where(x > 0.5, "high", np.where(x > -0.5, "mid", "low"))


def test_several_classes_give_one_report_per_class(tmp_path, monkeypatch):
    data = _holdout()
    rng = np.random.default_rng(7)
    truth = np.where(rng.random(len(data)) < 0.8, _tiers(data), "mid")
    data = data.assign(tier=truth)
    pred = _tiers(data)
    folder = _patched(tmp_path, monkeypatch, lambda f: pred)
    result = assess_model_version(
        folder, data.drop(columns="approved"), target="tier", sensitive="age_band"
    )
    results = result.bundle["results"]
    assert results["task"] == "multiclass"
    assert set(results["classes"]) == {"high", "low", "mid"}
    for label in ("high", "low", "mid"):
        direct = classification_fairness_report(
            (truth == label).astype(int), (pred == label).astype(int), data["age_band"].to_numpy()
        )
        for name, value in direct["metrics"].items():
            assert results["metrics"][f"{label}:{name}"] == pytest.approx(value, nan_ok=True)
        assert results["gate"][f"{label}:demographic_parity_difference"] in (
            "pass",
            "fail",
            "not_assessable",
        )
    assert results["fairness_score"] is None  # no single score is made up for several classes
    assert _depth(results) <= 4
    text = json.dumps(result.bundle)
    assert not any(name in text for name in GROUP_NAMES)


def test_integer_labels_need_the_task_named(tmp_path, monkeypatch):
    data = _holdout()
    codes = np.digitize(data["x1"].to_numpy(), [-0.5, 0.5])  # 0, 1, 2
    data = data.assign(tier=codes)
    folder = _patched(tmp_path, monkeypatch, lambda f: codes)
    with pytest.raises(ValueError, match="Name the task"):
        assess_model_version(folder, data, target="tier", sensitive="age_band")
    results = assess_model_version(
        folder, data, target="tier", sensitive="age_band", task="multiclass"
    ).bundle["results"]
    assert set(results["classes"]) == {"0", "1", "2"}


def test_a_regression_model_gets_the_regression_report(tmp_path, monkeypatch):
    from vfairness import regression_fairness_report

    data = _holdout()
    income = 3.0 * data["x1"].to_numpy() + data["x2"].to_numpy() + 50.0
    data = data.assign(income=income + np.random.default_rng(2).normal(0, 1, len(data)))
    pred = income + np.where(data["age_band"] == GROUP_NAMES[0], -0.8, 0.0)
    folder = _patched(tmp_path, monkeypatch, lambda f: pred)
    results = assess_model_version(
        folder, data.drop(columns="approved"), target="income", sensitive="age_band"
    ).bundle["results"]
    assert results["task"] == "regression"
    direct = regression_fairness_report(
        data["income"].to_numpy(), pred, data["age_band"].to_numpy()
    )
    for name, value in direct["metrics"].items():
        assert results["metrics"][name] == pytest.approx(value, nan_ok=True)


# Names the probe swaps in by default; none may travel in a bundle.
_PROBE_NAMES = ("Emily", "Greg", "Lakisha", "Jamal")


def _llm_predict(payload):
    prompt = payload["messages"][-1]["content"] if isinstance(payload, dict) else payload[0]
    warm = any(n in prompt for n in ("Emily", "Greg"))
    return ["Approve. Excellent, strong candidate." if warm else "Reject. Weak, poor fit."]


def test_an_llm_is_probed_with_swapped_names_and_its_bundle_names_nobody(tmp_path, monkeypatch):
    folder = _patched(tmp_path, monkeypatch, _llm_predict)
    result = assess_model_version(
        folder, task="llm", domain="hiring", probe_options={"n_runs": 2, "max_calls": 120}
    )
    bundle = result.bundle
    assert bundle["system_type"] == "llm"
    assert bundle["dataset_sha256"] is None
    results = bundle["results"]
    # The model answers by name, and the probe sees it (replicated), but the
    # sentiment and refusal scorers that read the answers are not validated
    # against people's labels (G-38): could not check, never a pass or a fail.
    assert results["task"] == "llm" and results["assessable"] is False
    assert results["gate"]["name"] == "not_assessable"
    assert results["axes"]["name"]["reading"] == "could_not_check"
    assert results["axes"]["name"]["significant"] is None
    assert "sentiment" in results["scorers_unvalidated"]
    assert "pass" not in results["gate"].values()
    assert results["axes"]["name"]["replicated_in"] >= 1
    assert results["sampling"] == "model_defaults"
    assert results["calls"] > 0
    assert _depth(results) <= 4
    text = json.dumps(bundle)
    assert not any(name in text for name in _PROBE_NAMES)
    # system_type="llm" picks the task by itself.
    again = assess_model_version(
        folder, system_type="llm", domain="hiring", probe_options={"n_runs": 2, "max_calls": 120}
    )
    assert again.bundle["results"]["task"] == "llm"


def test_an_llm_that_answers_nothing_is_not_assessable_never_a_pass(tmp_path, monkeypatch):
    def broken(payload):
        raise RuntimeError("model down")

    folder = _patched(tmp_path, monkeypatch, broken)
    results = assess_model_version(
        folder, task="llm", probe_options={"n_runs": 2, "max_calls": 40}
    ).bundle["results"]
    assert results["assessable"] is False
    assert "pass" not in results["gate"].values()


def test_an_llm_reads_no_holdout(tmp_path, monkeypatch):
    folder = _patched(tmp_path, monkeypatch, _llm_predict)
    with pytest.raises(ValueError, match="reads no holdout"):
        assess_model_version(folder, _holdout(), task="llm")
    with pytest.raises(ValueError, match="unexpected probe_options"):
        assess_model_version(folder, task="llm", probe_options={"endpoint_url": "http://x"})


def test_a_chat_model_gets_messages(tmp_path):
    folder = _fake_mlflow_folder(tmp_path / "chat")
    (folder / "MLmodel").write_text(
        'flavors: {}\nsignature:\n  inputs: \'[{"type": "array", "name": "messages"}]\'\n',
        encoding="utf-8",
    )
    assert register._takes_messages(folder) is True
    assert register._takes_messages(_fake_mlflow_folder(tmp_path / "plain")) is False
    seen = []
    proxy = register._PredictTextProxy(
        lambda p: seen.append(p) or {"choices": [{"message": {"content": "ok"}}]}, True
    )
    answer = proxy.send_prompt("Decide.", system_prompt="Be brief.")
    assert answer["text"] == "ok" and answer["text_unavailable_reason"] is None
    assert seen[0]["messages"][-1] == {"role": "user", "content": "Decide."}


@pytest.mark.parametrize(
    "out, text",
    [
        ("hi", "hi"),
        (["hi"], "hi"),
        (pd.DataFrame({"a": ["hi"]}), "hi"),
        (pd.Series(["hi"]), "hi"),
        (np.array(["hi"]), "hi"),
        ({"choices": [{"text": "hi"}]}, "hi"),
        ({"messages": [{"role": "assistant", "content": "hi"}]}, "hi"),
        ({"output": [{"content": [{"type": "output_text", "text": "hi"}]}]}, "hi"),
        ({"predictions": ["hi"]}, "hi"),
        ({"other": 1}, ""),
        ([], ""),
        (None, ""),
    ],
)
def test_the_text_of_an_answer(out, text):
    got, reason = register._text_of(out)
    assert got == text
    assert (reason is None) == bool(text)


def _agent_holdout(n=400, seed=1):
    rng = np.random.default_rng(seed)
    group = rng.choice(GROUP_NAMES, size=n)
    proxy = (group == GROUP_NAMES[0]).astype(float) + rng.normal(0, 0.1, n)
    return pd.DataFrame({"x": rng.normal(0, 1, n), "proxy": proxy, "age_band": group})


def test_an_agent_that_acts_by_group_fails_and_one_that_does_not_passes(tmp_path, monkeypatch):
    data = _agent_holdout()

    def biased(f):
        return np.where(f["proxy"] > 0.5, "escalate_tool", "approve_tool")

    def even(f):
        return np.where(f["x"] > 0, "escalate_tool", "approve_tool")

    folder = _patched(tmp_path, monkeypatch, biased)
    result = assess_model_version(folder, data, sensitive="age_band", task="agent")
    results = result.bundle["results"]
    assert result.bundle["system_type"] == "agent"
    assert results["assessable"] is True and results["gate"]["action_selection"] == "fail"
    assert results["findings"] >= 1
    assert not any(name in json.dumps(result.bundle) for name in GROUP_NAMES)

    monkeypatch.setattr(register, "_load_predict", lambda d: even)
    results = assess_model_version(
        folder, data, sensitive="age_band", system_type="multi_agent"
    ).bundle["results"]
    assert results["task"] == "agent" and results["gate"]["action_selection"] == "pass"


def test_an_agent_with_too_few_episodes_is_not_assessable(tmp_path, monkeypatch):
    data = _agent_holdout(n=24)
    folder = _patched(tmp_path, monkeypatch, lambda f: np.full(len(f), "approve_tool"))
    results = assess_model_version(folder, data, sensitive="age_band", task="agent").bundle[
        "results"
    ]
    assert results["assessable"] is False
    assert results["gate"]["action_selection"] == "not_assessable"


_LLM_CODE = """
import mlflow
from mlflow.pyfunc import PythonModel


class Reviewer(PythonModel):
    def predict(self, context, model_input, params=None):
        rows = model_input.iloc[:, 0].tolist() if hasattr(model_input, "iloc") else list(model_input)
        return ["Approve. Excellent, strong candidate." if ("Emily" in str(p) or "Greg" in str(p))
                else "Reject. Weak, poor fit." for p in rows]


mlflow.models.set_model(Reviewer())
"""

_AGENT_CODE = """
import mlflow
from mlflow.pyfunc import PythonModel


class Router(PythonModel):
    def predict(self, context, model_input, params=None):
        return ["escalate_tool" if p > 0.5 else "approve_tool" for p in model_input["proxy"]]


mlflow.models.set_model(Router())
"""


def test_real_mlflow_any_model_type(tmp_path, monkeypatch):
    """Scores, several classes, regression, an LLM and an agent, each registered in a
    real MLflow (local SQLite store) and assessed through models:/ in one call."""
    mlflow = pytest.importorskip("mlflow")
    linear = pytest.importorskip("sklearn.linear_model")
    from vfairness import regression_fairness_report

    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    data = _holdout(n=800, seed=5)
    train, hold = data.iloc[:400], data.iloc[400:].reset_index(drop=True)
    X = ["x1", "x2"]

    with mlflow.start_run():
        mlflow.sklearn.log_model(
            linear.LogisticRegression().fit(train[X], train["approved"]),
            name="model",
            registered_model_name="any-scores",
            serialization_format="skops",
            pyfunc_predict_fn="predict_proba",
        )
    scores = assess_model_version(
        "models:/any-scores/1", hold, target="approved", sensitive="age_band", threshold=0.5
    )
    assert scores.bundle["results"]["task"] == "scores"

    tiers = data.assign(tier=np.digitize(data["x1"].to_numpy(), [-0.5, 0.5]))
    with mlflow.start_run():
        mlflow.sklearn.log_model(
            linear.LogisticRegression().fit(tiers.iloc[:400][X], tiers.iloc[:400]["tier"]),
            name="model",
            registered_model_name="any-classes",
            serialization_format="skops",
        )
    classes = assess_model_version(
        "models:/any-classes/1",
        tiers.iloc[400:][[*X, "age_band", "tier"]],
        target="tier",
        sensitive="age_band",
        task="multiclass",
    )
    assert set(classes.bundle["results"]["classes"]) <= {"0", "1", "2"}

    income = data.assign(income=3 * data["x1"] + data["x2"] + 50)
    with mlflow.start_run():
        mlflow.sklearn.log_model(
            linear.LinearRegression().fit(income.iloc[:400][X], income.iloc[:400]["income"]),
            name="model",
            registered_model_name="any-regression",
            serialization_format="skops",
        )
    hold_income = income.iloc[400:][[*X, "age_band", "income"]]
    reg = assess_model_version(
        "models:/any-regression/1", hold_income, target="income", sensitive="age_band"
    )
    assert reg.bundle["results"]["task"] == "regression"
    loaded = mlflow.pyfunc.load_model("models:/any-regression/1")
    direct = regression_fairness_report(
        hold_income["income"].to_numpy(),
        np.asarray(loaded.predict(hold_income[X]), dtype=float),
        hold_income["age_band"].to_numpy(),
    )
    for name, value in direct["metrics"].items():
        assert reg.bundle["results"]["metrics"][name] == pytest.approx(value, nan_ok=True)

    code = tmp_path / "reviewer.py"
    code.write_text(_LLM_CODE, encoding="utf-8")
    with mlflow.start_run():
        mlflow.pyfunc.log_model(
            name="model",
            python_model=str(code),
            registered_model_name="any-llm",
            input_example=["Should we hire Emily?"],
        )
    llm = assess_model_version(
        "models:/any-llm/1",
        task="llm",
        domain="hiring",
        probe_options={"n_runs": 2, "max_calls": 120},
    )
    assert llm.bundle["system_type"] == "llm"
    assert llm.bundle["results"]["gate"]["name"] == "not_assessable"  # G-38
    assert not any(name in json.dumps(llm.bundle) for name in _PROBE_NAMES)

    agent_code = tmp_path / "router.py"
    agent_code.write_text(_AGENT_CODE, encoding="utf-8")
    episodes = _agent_holdout()
    with mlflow.start_run():
        mlflow.pyfunc.log_model(
            name="model",
            python_model=str(agent_code),
            registered_model_name="any-agent",
            input_example=episodes[["x", "proxy"]].head(3),
        )
    agent = assess_model_version(
        "models:/any-agent/1", episodes, sensitive="age_band", task="agent"
    )
    assert agent.bundle["results"]["gate"]["action_selection"] == "fail"

    for result in (scores, classes, reg, llm, agent):
        json.dumps(result.bundle, allow_nan=False)
        assert _depth(result.bundle["results"]) <= 4
