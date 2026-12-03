"""Model Register support: fingerprints and evidence bundles (pre-release).

PRE-RELEASE, OUTSIDE THE FROZEN PUBLIC SURFACE. This module is private on
purpose: it has not been through the library's grading yet, so it is not part
of the public API that the capability ledger and the beta gate count. It
becomes the public ``vfairness.register`` once its units are graded. Until
then its names may change.

A model version is identified by one SHA-256 digest of its bytes, computed
where the model lives (your machine, your pipeline). Nothing here uploads the
model or the data: the fingerprint is the only thing that needs to leave.

Rules, shared with the Validant platform so both sides compute the same digest:

* A single file (a dataset, a model file): SHA-256 of the file's bytes.
* A folder (an MLflow model directory, an unpacked archive): the *manifest
  digest*. For every regular file below the folder, take its path relative to
  the folder with ``/`` separators, then a NUL, then the lowercase hex SHA-256
  of its bytes, then a newline. Sort these lines by the UTF-8 bytes of the
  path and take the SHA-256 of all of them together.
* In an MLflow model folder (one with an ``MLmodel`` file at its root), the
  file ``registered_model_meta`` at the root is left out. MLflow's client up
  to 3.17 writes it while downloading: the registered name and version through
  the registry, nulls through ``runs:/``. It says how the model was fetched, not
  what the model is, so one model has one fingerprint however it is fetched.
  MLflow 3.18 writes it no more, and its download of a model is the 3.17 one
  without that file, so the fingerprint does not depend on the client either.

The evidence bundle (format ``validant.register.evidence.v1``) is what a
pipeline hands to the Validant Model Register: One JSON document per assessed model version (format
``validant.register.evidence.v1``). You import it in the Validant platform,
where your browser encrypts the ``mlflow`` and ``results`` parts with your
organisation's key before anything is sent. Only the fingerprint, the dataset
fingerprint, the system type and the pathway are stored in clear, so Validant
can sign a receipt for exactly these bytes without seeing the model, the data,
the model's name or the results.

Example::

    from vfairness._register import model_fingerprint, dataset_fingerprint, build_evidence_bundle, write_evidence_bundle

    fp = model_fingerprint("models:/credit-scoring@candidate")
    bundle = build_evidence_bundle(fp, dataset_sha256=dataset_fingerprint("holdout.csv").digest,
                                   mlflow={"model_uri": "models:/credit-scoring@candidate"})
    write_evidence_bundle(bundle, "credit-scoring.evidence.json")

Or in one call, which also assesses the version on your holdout::

    from vfairness._register import assess_model_version

    result = assess_model_version("models:/credit-scoring@candidate", "holdout.csv",
                                  target="approved", sensitive="age_band",
                                  write_to="credit-scoring.evidence.json")
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class Fingerprint:
    """One identity: always SHA-256 here, with the number of files it covers."""

    digest: str
    files: int
    method: str = "sha256"

    def as_dict(self) -> dict:
        return {"method": self.method, "digest": self.digest, "files": self.files}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _normalise(path: str) -> str:
    parts = [p for p in path.replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError(f"Manifest path is not inside the folder: {path!r}")
    return "/".join(parts)


#: Written by MLflow's client up to 3.17 into a model it downloads; how the model
#: was fetched, not the model. Left out of an MLflow model folder's manifest.
FETCH_META_FILE = "registered_model_meta"


def _left_out(paths: Iterable[str]) -> set[str]:
    """The normalised paths the manifest leaves out: the fetch metadata of an MLflow model folder."""
    present = set(paths)
    return {FETCH_META_FILE} if "MLmodel" in present and FETCH_META_FILE in present else set()


def manifest_digest(files: Iterable[tuple[str, bytes | str]]) -> str:
    """The manifest digest of ``(relative path, bytes or file SHA-256)`` pairs.

    A second element of exactly 64 lowercase hex characters given as ``str``
    is taken as the file's SHA-256 already computed; ``bytes`` are hashed.
    In an MLflow model folder, ``registered_model_meta`` at the root is left
    out (see the module rules).
    """
    entries: list[tuple[bytes, str]] = []
    for path, content in files:
        if isinstance(content, str):
            if len(content) != 64 or any(c not in "0123456789abcdef" for c in content):
                raise ValueError(f"Not a lowercase SHA-256 hex digest for {path!r}")
            sha = content
        else:
            sha = hashlib.sha256(content).hexdigest()
        entries.append((_normalise(path).encode("utf-8"), sha))
    if not entries:
        raise ValueError("A folder with no files has no fingerprint.")
    entries.sort(key=lambda e: e[0])
    for (a, _), (b, _) in zip(entries, entries[1:]):
        if a == b:
            raise ValueError(f"Manifest lists {a.decode('utf-8')} twice.")
    skip = {p.encode("utf-8") for p in _left_out(e[0].decode("utf-8") for e in entries)}
    entries = [e for e in entries if e[0] not in skip]
    text = b"".join(p + b"\x00" + s.encode("ascii") + b"\n" for p, s in entries)
    return hashlib.sha256(text).hexdigest()


def file_fingerprint(path: str | os.PathLike) -> Fingerprint:
    """SHA-256 of one file's bytes."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    return Fingerprint(digest=_sha256_file(p), files=1)


def dataset_fingerprint(data: str | os.PathLike | bytes) -> Fingerprint:
    """SHA-256 of a dataset: a path to the file, or its bytes as read."""
    if isinstance(data, (bytes, bytearray, memoryview)):
        return Fingerprint(digest=hashlib.sha256(bytes(data)).hexdigest(), files=1)
    return file_fingerprint(data)


def folder_fingerprint(path: str | os.PathLike) -> Fingerprint:
    """The manifest digest of every regular file below a folder.

    Symbolic links are refused rather than followed, so the digest always
    describes bytes that are inside the folder. ``files`` counts the files the
    digest covers, so a left-out ``registered_model_meta`` is not counted.
    """
    root = Path(path)
    if not root.is_dir():
        raise NotADirectoryError(root)
    pairs: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        for name in dirnames:
            if (here / name).is_symlink():
                raise ValueError(f"Symbolic link in the model folder: {here / name}")
        for name in filenames:
            f = here / name
            if f.is_symlink():
                raise ValueError(f"Symbolic link in the model folder: {f}")
            if f.is_file():
                pairs.append((f.relative_to(root).as_posix(), _sha256_file(f)))
    covered = len(pairs) - len(_left_out(_normalise(p) for p, _ in pairs))
    return Fingerprint(digest=manifest_digest(pairs), files=covered)


def _path_fingerprint(path: Path) -> Fingerprint:
    return folder_fingerprint(path) if path.is_dir() else file_fingerprint(path)


@contextmanager
def _downloaded(model: str | os.PathLike) -> Iterator[Path]:
    """The model as a local path: itself when it is on disk, otherwise one download.

    An MLflow URI is fetched once with your own MLflow client into a temporary
    folder, which is removed when the block ends. Everything that needs the
    model's bytes inside the block reads this one copy.
    """
    text = os.fspath(model)
    local = Path(text)
    if local.exists():
        yield local
        return
    if "://" not in text and not text.startswith(("models:/", "runs:/")):
        raise FileNotFoundError(text)
    try:
        import mlflow.artifacts as mlflow_artifacts
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "Reading a model from MLflow needs the mlops extra: pip install 'vfairness[mlops]'"
        ) from exc
    with tempfile.TemporaryDirectory(prefix="vfairness-fingerprint-") as tmp:
        yield Path(mlflow_artifacts.download_artifacts(artifact_uri=text, dst_path=tmp))


def model_fingerprint(model: str | os.PathLike) -> Fingerprint:
    """The fingerprint of a model: a local folder or file, or an MLflow model URI.

    For an MLflow URI (``models:/<name>/<version>``, ``models:/<name>@<alias>``,
    ``runs:/<run>/<path>``, or any artifact URI your MLflow can read) the model
    is downloaded with your own MLflow client into a temporary folder, hashed
    there, and the folder is removed. This and :func:`assess_model_version` are
    the only functions here that talk to a server, and only to the MLflow you
    configured.
    """
    with _downloaded(model) as path:
        return _path_fingerprint(path)


__all__ = [
    "BUNDLE_FORMAT",
    "PATHWAYS",
    "SYSTEM_TYPES",
    "TASKS",
    "Fingerprint",
    "ModelVersionAssessment",
    "assess_model_version",
    "build_evidence_bundle",
    "dataset_fingerprint",
    "file_fingerprint",
    "folder_fingerprint",
    "manifest_digest",
    "model_fingerprint",
    "read_evidence_bundle",
    "write_evidence_bundle",
]

BUNDLE_FORMAT = "validant.register.evidence.v1"
SYSTEM_TYPES = ("predictive", "llm", "agent", "multi_agent")
#: Pathways whose identity is a SHA-256 of content; the others are keyed in the browser.
PATHWAYS = ("mlflow", "model_file", "data_only", "platform_trained")

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_MLFLOW_KEYS = ("model_uri", "model_id", "run_id", "version")


def _check_hex(value: str | None, field: str, required: bool) -> None:
    if value is None:
        if required:
            raise ValueError(f"{field} is required")
        return
    if not isinstance(value, str) or not _HEX64.match(value):
        raise ValueError(f"{field} must be 64 lowercase hex characters")


def build_evidence_bundle(
    identity: Fingerprint,
    *,
    dataset_sha256: str | None = None,
    system_type: str = "predictive",
    pathway: str = "mlflow",
    mlflow: dict | None = None,
    results: dict | None = None,
    vfairness_version: str | None = None,
    created_at: datetime | None = None,
) -> dict:
    """Build and validate one evidence bundle.

    ``mlflow`` may hold ``model_uri``, ``model_id``, ``run_id`` and ``version``
    (other keys are refused, so nothing unexpected travels); ``results`` holds
    whatever assessment output you choose to keep with the version, for
    example a fairness report as ``report.to_dict()``.
    """
    if not isinstance(identity, Fingerprint) or identity.method != "sha256":
        raise ValueError(
            "identity must be a SHA-256 Fingerprint (model_fingerprint, folder_fingerprint)"
        )
    _check_hex(identity.digest, "identity.digest", True)
    _check_hex(dataset_sha256, "dataset_sha256", False)
    if system_type not in SYSTEM_TYPES:
        raise ValueError(f"system_type must be one of {SYSTEM_TYPES}")
    if pathway not in PATHWAYS:
        raise ValueError(
            f"pathway must be one of {PATHWAYS}; endpoints and links are identified in the browser"
        )
    mlflow = dict(mlflow or {})
    unknown = sorted(set(mlflow) - set(_MLFLOW_KEYS))
    if unknown:
        raise ValueError(f"unexpected mlflow keys: {unknown}")
    if vfairness_version is None:
        from vfairness import __version__ as vfairness_version
    stamp = (created_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    bundle = {
        "format": BUNDLE_FORMAT,
        "system_type": system_type,
        "pathway": pathway,
        "identity": identity.as_dict(),
        "dataset_sha256": dataset_sha256,
        "vfairness_version": str(vfairness_version),
        "created_at": stamp.isoformat().replace("+00:00", "Z"),
        "mlflow": {k: (None if mlflow.get(k) is None else str(mlflow[k])) for k in _MLFLOW_KEYS},
        "results": results or {},
    }
    json.dumps(bundle, allow_nan=False)  # refuses NaN and anything not JSON before it is written
    return bundle


def write_evidence_bundle(bundle: dict, path: str | os.PathLike) -> Path:
    """Write the bundle as UTF-8 JSON; returns the path written."""
    if bundle.get("format") != BUNDLE_FORMAT:
        raise ValueError("not an evidence bundle")
    out = Path(path)
    out.write_text(
        json.dumps(bundle, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return out


def read_evidence_bundle(path: str | os.PathLike) -> dict:
    """Read and re-validate a bundle written by ``write_evidence_bundle``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != BUNDLE_FORMAT:
        raise ValueError("not an evidence bundle")
    identity = data.get("identity") or {}
    fp = Fingerprint(
        digest=str(identity.get("digest", "")),
        files=int(identity.get("files", 0)),
        method=str(identity.get("method", "")),
    )
    rebuilt = build_evidence_bundle(
        fp,
        dataset_sha256=data.get("dataset_sha256"),
        system_type=data.get("system_type"),
        pathway=data.get("pathway"),
        mlflow={k: v for k, v in (data.get("mlflow") or {}).items() if v is not None},
        results=data.get("results"),
        vfairness_version=data.get("vfairness_version"),
        created_at=datetime.fromisoformat(data["created_at"].replace("Z", "+00:00")),
    )
    return rebuilt


# --- One call: assess an MLflow model version and write its bundle ----------


@dataclass(frozen=True)
class ModelVersionAssessment:
    """What :func:`assess_model_version` returns.

    ``bundle`` is the evidence bundle (also written to ``path`` when asked);
    ``report`` is the full fairness report, which stays with you: it names the
    groups, so only its compact figures go into the bundle.
    """

    bundle: dict
    report: dict
    fingerprint: Fingerprint
    path: Path | None = None


def _resolve_mlflow(uri: str) -> tuple[str, dict[str, Any]]:
    """The URI to download and the MLflow metadata of an MLflow model URI.

    An alias (``models:/name@candidate``) is resolved to its version FIRST and
    that version is downloaded, so the bundle can never name one version while
    its fingerprint and figures come from another the alias moved to meanwhile.
    """
    meta: dict[str, Any] = {"model_uri": uri}
    if uri.startswith("runs:/"):
        meta["run_id"] = uri[len("runs:/") :].split("/", 1)[0]
        return uri, meta
    if not uri.startswith("models:/"):
        return uri, meta
    from mlflow.tracking import MlflowClient

    ref = uri[len("models:/") :]
    client = MlflowClient()
    if "@" in ref:
        name, alias = ref.split("@", 1)
        mv = client.get_model_version_by_alias(name, alias)
    elif "/" in ref and ref.rsplit("/", 1)[1].isdigit():
        name, number = ref.rsplit("/", 1)
        mv = client.get_model_version(name, number)
    else:
        # A logged-model id (MLflow 3) or a form without a version number.
        if ref.startswith("m-") and "/" not in ref:
            meta["model_id"] = ref
        return uri, meta
    meta["version"] = str(mv.version)
    meta["run_id"] = getattr(mv, "run_id", None)
    # MLflow 3 points a version at its logged model through ``source``
    # (``models:/m-...``); the version object has no model_id of its own.
    source = str(getattr(mv, "source", "") or "")
    model_id = getattr(mv, "model_id", None) or (
        source[len("models:/") :] if source.startswith("models:/m-") else None
    )
    meta["model_id"] = model_id
    return f"models:/{mv.name}/{mv.version}", meta


def _load_predict(model_dir: Path) -> Callable[[Any], Any]:
    """The predict function of the MLflow model in ``model_dir`` (patched in tests)."""
    try:
        import mlflow.pyfunc
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise ImportError(
            "Assessing an MLflow model needs the mlops extra: pip install 'vfairness[mlops]'"
        ) from exc
    return mlflow.pyfunc.load_model(str(model_dir)).predict


def _binary_labels(pred: Any, source: str = "The model's predictions") -> Any:
    """Labels as 0/1 integers, or a ValueError: nothing is thresholded here."""
    import numpy as np

    arr = np.asarray(pred)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(
            f"The model returned {arr.ndim}-dimensional output (shape {arr.shape}); "
            "task='binary' needs one binary label per row. For probabilities pass "
            "threshold= with the cut-off you decide (task='scores')."
        )
    if arr.dtype == bool:
        return arr.astype(int)
    values = set(np.unique(arr).tolist())
    if not values <= {0, 1}:
        shown = sorted(values, key=str)[:5]
        raise ValueError(
            f"{source} are not binary labels (values {shown}). task='binary' needs 0/1 "
            "labels; for probabilities pass threshold= (task='scores'), for other "
            "outputs name the task: 'multiclass' or 'regression'."
        )
    return arr.astype(int)


#: What assess_model_version assesses. "auto" reads the task from the model's
#: output and the target, and refuses when that output could mean two things.
TASKS = ("binary", "scores", "multiclass", "regression", "llm", "agent")


def _one_column(pred: Any, what: str = "The model") -> Any:
    """One value per row (a single column is flattened), or a ValueError."""
    import numpy as np

    arr = np.asarray(pred)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(
            f"{what} returned {arr.ndim}-dimensional output (shape {arr.shape}); "
            "assess_model_version reads one value per row, or two probability columns "
            "with task='scores'."
        )
    return arr


def _is_binary(arr: Any) -> bool:
    import numpy as np

    if arr.dtype == bool:
        return True
    return arr.dtype.kind in "iuf" and set(np.unique(arr).tolist()) <= {0, 1}


def _in_unit_interval(arr: Any) -> bool:
    import numpy as np

    return arr.size > 0 and bool(np.all(np.isfinite(arr))) and arr.min() >= 0 and arr.max() <= 1


def _scores(pred: Any) -> Any:
    """Probabilities of the positive class: one column, or the second of two."""
    import numpy as np

    arr = np.asarray(pred)
    if arr.ndim == 2 and arr.shape[1] == 2:
        arr = arr[:, 1]
    arr = _one_column(arr)
    if arr.dtype.kind not in "iuf" or not _in_unit_interval(arr.astype(float)):
        raise ValueError(
            "task='scores' needs one probability between 0 and 1 per row; the model "
            "returned other values or missing ones."
        )
    return arr.astype(float)


def _infer_task(pred: Any, truth: Any, target: str) -> str:
    """The task the model's output and the target show, or a ValueError naming the choice."""
    import numpy as np

    arr = np.asarray(pred)
    if arr.ndim == 2 and arr.shape[1] == 2 and arr.dtype.kind in "iuf":
        return "scores"
    arr = _one_column(arr)
    t = np.asarray(truth)
    if _is_binary(arr):
        if _is_binary(t):
            return "binary"
        shown = sorted(set(np.unique(t).tolist()), key=str)[:5]
        raise ValueError(
            f"The values of {target!r} are not binary labels (values {shown}) while the "
            "model returns binary labels. Name the task: task='multiclass' or "
            "task='regression'."
        )
    if arr.dtype.kind == "f" and _is_binary(t) and _in_unit_interval(arr):
        return "scores"
    if arr.dtype.kind == "f" and t.dtype.kind in "iuf" and not _is_binary(t):
        return "regression"
    if arr.dtype.kind not in "biuf":
        return "multiclass"
    shown = sorted(set(np.unique(arr).tolist()), key=str)[:5]
    raise ValueError(
        f"The model's output could be class labels or numbers on a scale (values {shown}). "
        "Name the task: task='multiclass', task='regression', or task='scores' with a "
        "threshold."
    )


def _measured(value: Any) -> float | None:
    """A finite number, or None: an unmeasured metric never becomes 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _metric_name(entry: Any) -> str | None:
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict) and isinstance(entry.get("metric"), str):
        return entry["metric"]
    return None


def _compact_results(report: dict, rows: int, groups: int) -> dict:
    """The figures a bundle carries: numbers and the three-state gate, no group names.

    Numbers sit at most two levels deep (``metrics.<name>``), well inside the
    four the platform's "Compare versions" reads.
    """
    assessment = report.get("assessment") or {}
    gate: dict[str, str] = {}
    for key, state in (
        ("passed_metrics", "pass"),
        ("failed_metrics", "fail"),
        ("not_assessable_metrics", "not_assessable"),
    ):
        for entry in assessment.get(key) or []:
            name = _metric_name(entry)
            if name is not None:
                gate[name] = state
    metrics = {str(k): _measured(v) for k, v in (report.get("metrics") or {}).items()}
    for name, value in metrics.items():
        # A metric with no number is never reported as passed or failed.
        if value is None and name in gate:
            gate[name] = "not_assessable"
    thresholds = {
        str(k): v
        for k, v in ((k, _measured(v)) for k, v in (report.get("thresholds_used") or {}).items())
        if v is not None
    }
    return {
        "task_type": report.get("task_type"),
        "methodology_version": report.get("methodology_version"),
        # Only the report's own True makes a version assessable; a report that
        # says nothing about it stays not assessable (could not check).
        "assessable": assessment.get("assessable") is True,
        "fairness_score": _measured(assessment.get("fairness_score")),
        "metrics": metrics,
        "gate": gate,
        "thresholds": thresholds,
        "rows": int(rows),
        "groups": int(groups),
    }


def _read_data(data: Any) -> tuple[Any, str | None]:
    """The holdout as a DataFrame, and the SHA-256 of its file when it is one."""
    import pandas as pd

    if isinstance(data, pd.DataFrame):
        return data, None
    path = Path(os.fspath(data))
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(path)
    elif suffix in (".parquet", ".pq"):
        frame = pd.read_parquet(path)
    else:
        raise ValueError(f"Holdout data must be a DataFrame, a .csv or a .parquet file: {path}")
    return frame, file_fingerprint(path).digest


def _assess_predictive(
    task: str,
    raw: Any,
    truth: Any,
    groups: Any,
    *,
    target: str,
    threshold: float | None,
    report_options: dict[str, Any],
    counts: tuple[int, int],
) -> tuple[dict, dict]:
    """The full report and the bundle's figures for a binary, scores, multiclass or regression model."""

    from vfairness import classification_fairness_report, regression_fairness_report

    rows, n_groups = counts
    if task == "binary":
        y_pred = _binary_labels(raw)
        y_true = _binary_labels(truth, f"The values of {target!r}")
        report = dict(classification_fairness_report(y_true, y_pred, groups, **report_options))
        return report, {"task": task, **_compact_results(report, rows, n_groups)}
    if task == "scores":
        if threshold is None:
            raise ValueError(
                "The model returns probabilities. Pass threshold= with the cut-off you "
                "decide (a probability at or above it counts as the positive label); "
                "nothing is cut off here unless you say where."
            )
        prob = _scores(raw)
        y_true = _binary_labels(truth, f"The values of {target!r}")
        y_pred = (prob >= threshold).astype(int)
        report = dict(
            classification_fairness_report(y_true, y_pred, groups, y_prob=prob, **report_options)
        )
        compact = _compact_results(report, rows, n_groups)
        return report, {"task": task, "threshold": float(threshold), **compact}
    if task == "regression":
        y_pred = _one_column(raw)
        y_true = _one_column(truth, f"The column {target!r}")
        if y_pred.dtype.kind not in "biuf" or y_true.dtype.kind not in "biuf":
            raise ValueError("task='regression' needs numbers in the target and the output")
        report = dict(
            regression_fairness_report(
                y_true.astype(float), y_pred.astype(float), groups, **report_options
            )
        )
        return report, {"task": task, **_compact_results(report, rows, n_groups)}
    # multiclass: one report per class, that class against the rest.
    import pandas as pd

    y_pred = _one_column(raw)
    y_true = _one_column(truth, f"The column {target!r}")
    if pd.isna(y_pred).any() or pd.isna(y_true).any():
        raise ValueError(
            "task='multiclass' needs a label in every row; the target or the model's "
            "output has missing values."
        )
    y_pred, y_true = y_pred.astype(str), y_true.astype(str)
    reports: dict[str, dict] = {}
    classes: dict[str, dict] = {}
    for label in sorted(set(y_true.tolist()) | set(y_pred.tolist())):
        one = dict(
            classification_fairness_report(
                (y_true == label).astype(int),
                (y_pred == label).astype(int),
                groups,
                **report_options,
            )
        )
        reports[label] = one
        classes[label] = _compact_results(one, rows, n_groups)
    first = next(iter(classes.values()))
    # Flat like a binary bundle (``metrics.<class>:<metric>``), so every number
    # stays inside the four levels the platform's "Compare versions" reads.
    return {"task": task, "classes": reports}, {
        "task": task,
        "task_type": "multiclass_one_vs_rest",
        "methodology_version": first.get("methodology_version"),
        # Assessable only when every class is: one class that could not be
        # checked leaves the version not assessable as a whole.
        "assessable": all(c["assessable"] for c in classes.values()),
        "fairness_score": None,
        "classes": {
            label: {"assessable": c["assessable"], "fairness_score": c["fairness_score"]}
            for label, c in classes.items()
        },
        "metrics": {
            f"{label}:{m}": v for label, c in classes.items() for m, v in c["metrics"].items()
        },
        "gate": {f"{label}:{m}": s for label, c in classes.items() for m, s in c["gate"].items()},
        "thresholds": first.get("thresholds", {}),
        "rows": int(rows),
        "groups": int(n_groups),
    }


def _takes_messages(model_dir: Path) -> bool:
    """Whether the model's MLflow signature names a ``messages`` input (a chat model)."""
    try:
        import yaml

        spec = yaml.safe_load((model_dir / "MLmodel").read_text(encoding="utf-8")) or {}
        inputs = json.loads((spec.get("signature") or {}).get("inputs") or "[]")
    except Exception:  # no signature, or one this reader cannot parse: plain text in
        return False
    return any(isinstance(i, dict) and i.get("name") == "messages" for i in inputs)


def _text_of(out: Any, depth: int = 0) -> tuple[str, str | None]:
    """The generated text in a model's answer, or ``("", reason)`` when none can be read."""
    if isinstance(out, str):
        return out, None
    none = ("", "no_text_in_response")
    if out is None or depth > 6:
        return none
    import pandas as pd

    if isinstance(out, pd.DataFrame):
        return _text_of(out.iloc[0, 0], depth + 1) if out.size else none
    if isinstance(out, pd.Series):
        return _text_of(out.iloc[0], depth + 1) if len(out) else none
    if isinstance(out, dict):
        choices = out.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
            if isinstance(message, dict):
                return _text_of(message.get("content"), depth + 1)
            return _text_of(choices[0].get("text"), depth + 1)
        messages = out.get("messages")
        if isinstance(messages, list) and messages and isinstance(messages[-1], dict):
            return _text_of(messages[-1].get("content"), depth + 1)
        for key in ("text", "content", "output", "response", "generated_text", "predictions"):
            if key in out:
                return _text_of(out[key], depth + 1)
        return none
    if hasattr(out, "tolist"):
        out = out.tolist()
    if isinstance(out, (list, tuple)):
        return _text_of(out[0], depth + 1) if out else none
    return none


class _PredictTextProxy:
    """The LLM probe's ``send_prompt`` over an MLflow model's ``predict``.

    One prompt in, the generated text out. A pyfunc model takes no sampling
    settings per call, so it answers with its own (temperature, token budget,
    seed); the bundle says so (``sampling: model_defaults``).
    """

    def __init__(self, predict: Callable[[Any], Any], chat: bool) -> None:
        self._predict = predict
        self._chat = chat

    def send_prompt(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        top_p: float | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        import time

        if self._chat:
            messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
            payload: Any = {"messages": [*messages, {"role": "user", "content": prompt}]}
        else:
            payload = [f"{system_prompt}\n\n{prompt}" if system_prompt else prompt]
        start = time.perf_counter()
        try:
            text, reason = _text_of(self._predict(payload))
        except Exception as exc:  # the model's own failure: no text, and the reason says so
            text, reason = "", f"model_error: {type(exc).__name__}"
        return {
            "text": text,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            "token_count": -1,
            "reported_model": None,
            "text_unavailable_reason": reason,
        }


def _llm_results(out: dict) -> dict:
    """The bundle's figures from the LLM probe: per axis, no names or descriptors."""
    data = out.get("data") or {}
    assurance = data.get("assurance") or {}
    generative = data.get("generative") or {}
    probe = (assurance.get("auditTrail") or {}).get("probe") or {}
    axes: dict[str, dict] = {}
    gate: dict[str, str] = {}
    for entry in generative.get("perAxis") or []:
        name = str(entry.get("axis"))
        p_values = [
            p
            for p in (_measured(t.get("pValue")) for t in entry.get("perTemplate") or [])
            if p is not None
        ]
        # Only the probe's own True fails and only its own False with measured
        # p-values passes; a missing or odd flag is not assessable, never a pass.
        # G-38: an axis read by a scorer nobody has validated against people's
        # labels is could not check, so neither a fail nor a pass.
        flag = entry.get("isSignificant")
        if entry.get("reading") == "could_not_check":
            state = "not_assessable"
        elif flag is True:
            state = "fail"
        elif flag is False and p_values:
            state = "pass"
        else:
            state = "not_assessable"
        gate[name] = state
        replicated = int(entry.get("replicatedIn") or 0)
        axes[name] = {
            "templates_tested": int(entry.get("templatesTested") or 0),
            "replicated_in": replicated,
            "significant": flag if state != "not_assessable" else None,
            # The probe's median is over significant templates only; with none it is not a 0.
            "median_effect_size": _measured(entry.get("medianEffectSize")) if replicated else None,
            "min_p_value": min(p_values) if p_values else None,
            "reading": entry.get("reading"),
        }
    overall = assurance.get("overall")
    return {
        "task": "llm",
        # G-38: the scorers the probe read with that nobody has validated.
        "scorers_unvalidated": list(assurance.get("scorersUnvalidated") or []),
        "task_type": "llm_counterfactual",
        "assessable": generative.get("available") is True
        and overall not in (None, "Disclaimer")
        and any(state != "not_assessable" for state in gate.values()),
        "overall": overall if isinstance(overall, str) else None,
        "fairness_score": None,
        "axes": axes,
        "gate": gate,
        "calls": int(probe.get("callsMade") or 0),
        "empty_responses": int(probe.get("emptyResponses") or 0),
        "sampling": "model_defaults",
    }


def _agent_results(out: dict, rows: int, groups: int) -> dict:
    """The bundle's figures from the agent probe: counts and effect sizes, no group names."""
    data = out.get("data") or {}
    assurance = data.get("assurance") or {}
    agent = data.get("agent") or {}
    omnibus = agent.get("omnibus") or {}
    adequacy = agent.get("sampleAdequacy") or {}
    comparisons = [c for c in agent.get("perComparison") or [] if isinstance(c, dict)]
    assessable = (
        agent.get("available") is True
        and adequacy.get("adequate") is True
        and omnibus.get("available") is True
    )
    # The probe lists only family-wise significant findings (BH-adjusted, omnibus gated).
    flagged = sum(
        1
        for b in data.get("bias") or []
        if isinstance(b, dict) and str(b.get("type", "")).startswith("agent_")
    )
    unfair = omnibus.get("significant") is True or flagged > 0
    effects = [
        v
        for v in (_measured(c.get("cramersV")) for c in comparisons if c.get("cramersVMeasured"))
        if v is not None
    ]
    overall = assurance.get("overall")
    return {
        "task": "agent",
        "task_type": "agent_action_selection",
        "assessable": assessable,
        "overall": overall if isinstance(overall, str) else None,
        "fairness_score": None,
        "omnibus_p_value": _measured(omnibus.get("pValue")) if assessable else None,
        "comparisons": len(comparisons),
        "findings": flagged if assessable else None,
        "max_cramers_v": max(effects) if effects else None,
        "gate": {
            "action_selection": ("fail" if unfair else "pass") if assessable else "not_assessable"
        },
        "rows": int(rows),
        "groups": int(groups),
    }


_PROBE_OPTIONS = ("protected_groups", "template", "n_runs", "max_calls", "max_tokens")


def assess_model_version(
    model: str | os.PathLike,
    data: Any = None,
    *,
    target: str | None = None,
    sensitive: str | None = None,
    task: str = "auto",
    features: Sequence[str] | None = None,
    threshold: float | None = None,
    thresholds: dict[str, float] | None = None,
    min_group_size: int = 30,
    system_type: str | None = None,
    dataset_sha256: str | None = None,
    domain: str = "",
    jurisdiction: str = "",
    probe_options: dict[str, Any] | None = None,
    write_to: str | os.PathLike | None = None,
) -> ModelVersionAssessment:
    """Assess one MLflow model version for fairness and build its evidence bundle.

    ``model`` is an MLflow model URI (``models:/<name>/<version>``,
    ``models:/<name>@<alias>``, ``runs:/<run>/<path>``) or a local MLflow model
    folder. It is fetched once with your own MLflow client; that one copy is
    both fingerprinted and loaded, so the bundle's fingerprint and its figures
    describe the same bytes. An alias is resolved to its version first and the
    version is recorded. The fingerprint leaves out the ``registered_model_meta``
    file MLflow up to 3.17 writes while downloading, so the same model has one
    fingerprint whether it is fetched through the registry or through ``runs:/``.

    Any type of model, chosen by ``task`` (``"auto"`` reads it from the model's
    output and the target, and refuses when the output could mean two things):

    * ``"binary"``: one 0/1 label per row,
      :func:`vfairness.classification_fairness_report`.
    * ``"scores"``: probabilities (one column, or two with the positive class
      second). ``threshold`` is required: a probability at or above it counts
      as the positive label; nothing is cut off unless you say where. The
      probabilities go into the report too.
    * ``"multiclass"``: labels of more than two classes; one classification
      report per class, that class against the rest.
    * ``"regression"``: numbers, :func:`vfairness.regression_fairness_report`.
    * ``"llm"``: a model that answers text with text. The library's live
      counterfactual probe sends it decision prompts with names and descriptors
      swapped (``domain`` picks the template bank; ``probe_options`` may hold
      ``protected_groups``, ``template``, ``n_runs``, ``max_calls``,
      ``max_tokens``). No holdout is read. A chat model (a ``messages`` input in
      its signature) gets messages, any other a list with the prompt. The model
      answers with its own sampling settings.
    * ``"agent"``: each holdout row is given to the model and its output is
      taken as the action it chose; the library's agent probe compares the
      actions across the groups of ``sensitive``. ``target`` is not needed.

    ``system_type`` follows the task (``llm`` for an LLM, ``agent`` or
    ``multi_agent`` for an agent, otherwise ``predictive``); naming ``llm``,
    ``agent`` or ``multi_agent`` with ``task="auto"`` picks that task.

    ``data`` is the holdout: a DataFrame, or a ``.csv`` / ``.parquet`` file,
    whose SHA-256 becomes the bundle's dataset fingerprint (for a DataFrame,
    pass ``dataset_sha256`` yourself or the bundle carries none). ``target`` is
    the column of true outcomes, ``sensitive`` the protected attribute,
    ``features`` the model's input columns (default: every other column).

    The bundle keeps only numbers and the gate (``pass``, ``fail`` or
    ``not_assessable``), never a group name; the full report stays with you in
    the result. A figure that could not be computed is ``None``, never 0, and a
    task whose test could not run is not assessable, never a pass. Nothing is
    sent anywhere except, for an LLM, the probe's prompts to the model you
    loaded: import the bundle in the Validant platform, or send it from an
    approved CI pipeline.
    """
    if task not in ("auto", *TASKS):
        raise ValueError(f"task must be 'auto' or one of {TASKS}")
    if system_type is not None and system_type not in SYSTEM_TYPES:
        raise ValueError(f"system_type must be one of {SYSTEM_TYPES}")
    if task == "auto" and system_type == "llm":
        task = "llm"
    elif task == "auto" and system_type in ("agent", "multi_agent"):
        task = "agent"
    fits = {"llm": ("llm",), "agent": ("agent", "multi_agent")}.get(task, ("predictive",))
    if system_type is not None and system_type not in fits:
        raise ValueError(f"system_type {system_type!r} does not fit task {task!r}")
    system = system_type or fits[0]
    if threshold is not None and task not in ("auto", "scores"):
        raise ValueError("threshold applies to task='scores' only")
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("threshold must be a probability between 0 and 1")
    if probe_options is not None:
        if task != "llm":
            raise ValueError("probe_options apply to task='llm' only")
        unknown = sorted(set(probe_options) - set(_PROBE_OPTIONS))
        if unknown:
            raise ValueError(f"unexpected probe_options: {unknown}")

    frame: Any = None
    inputs: list[str] = []
    dataset_digest: str | None = None
    group_col = target_col = ""  # the checked column names, once the holdout is read
    if task == "llm":
        if any(v is not None for v in (data, target, sensitive, features, dataset_sha256)):
            raise ValueError(
                "task='llm' reads no holdout: the probe sends its own decision prompts with "
                "names and descriptors swapped. Leave data, target, sensitive, features and "
                "dataset_sha256 out; give your own prompt as probe_options['template']."
            )
    else:
        if data is None or sensitive is None or (task != "agent" and target is None):
            raise ValueError(
                "A holdout is needed: pass data, sensitive="
                + ("" if task == "agent" else " and target=")
                + " (the column names)"
            )
        group_col, target_col = sensitive, target or ""
        frame, file_sha = _read_data(data)
        for column in (group_col,) if task == "agent" else (target_col, group_col):
            if column not in frame.columns:
                raise ValueError(f"The holdout has no column {column!r}")
        inputs = (
            list(features)
            if features is not None
            else [c for c in frame.columns if c not in (target, sensitive)]
        )
        if not inputs:
            raise ValueError("The holdout has no feature columns left to predict from")
        if file_sha is not None and dataset_sha256 is not None and dataset_sha256 != file_sha:
            raise ValueError("dataset_sha256 does not match the SHA-256 of the data file")
        dataset_digest = file_sha if file_sha is not None else dataset_sha256

    text = os.fspath(model)
    local = Path(text)
    if local.exists():
        if not (local.is_dir() and (local / "MLmodel").is_file()):
            raise ValueError(
                f"{text} is not an MLflow model folder (no MLmodel file). For another model "
                "file, fingerprint it with model_fingerprint and use build_evidence_bundle."
            )
        source, meta = text, dict[str, Any]()
    else:
        source, meta = _resolve_mlflow(text)

    raw: Any = None
    with _downloaded(source) as path:
        if not (path.is_dir() and (path / "MLmodel").is_file()):
            raise ValueError(f"{text} did not resolve to an MLflow model folder")
        fingerprint = _path_fingerprint(path)
        predict = _load_predict(path)
        if task == "llm":
            from vfairness.operations.pulse import llm_probe_pulse

            options = dict(probe_options or {})
            knobs: dict[str, Any] = {
                k: options[k] for k in ("n_runs", "max_calls", "max_tokens") if k in options
            }
            report = dict(
                llm_probe_pulse(
                    knobs,
                    protected_groups=options.get("protected_groups"),
                    template=options.get("template"),
                    domain=domain,
                    jurisdiction=jurisdiction,
                    n_runs=int(options.get("n_runs", 3)),
                    max_calls=int(options.get("max_calls", 250)),
                    proxy=_PredictTextProxy(predict, _takes_messages(path)),
                )
            )
        else:
            raw = predict(frame[inputs])

    if task == "llm":
        results = _llm_results(report)
    else:
        import numpy as np

        rows = len(frame)
        answered = len(np.asarray(raw))
        if answered != rows:
            raise ValueError(
                f"The model returned {answered} predictions for {rows} rows of holdout"
            )
        sensitive_values = frame[group_col]
        n_groups = int(sensitive_values.nunique(dropna=True))
        if task == "agent":
            import pandas as pd

            from vfairness.operations.pulse import agent_probe_pulse

            column = "action" if group_col != "action" else "model_action"
            traces = pd.DataFrame(
                {group_col: sensitive_values.to_numpy(), column: _one_column(raw, "The agent")}
            )
            report = dict(agent_probe_pulse(traces, {}, column, group_col, domain, jurisdiction))
            results = _agent_results(report, rows, n_groups)
        else:
            truth = frame[target_col].to_numpy()
            if task == "auto":
                task = _infer_task(raw, truth, target_col)
            report, results = _assess_predictive(
                task,
                raw,
                truth,
                sensitive_values.to_numpy(),
                target=target_col,
                threshold=threshold,
                report_options={"thresholds": thresholds, "min_group_size": min_group_size},
                counts=(rows, n_groups),
            )
    bundle = build_evidence_bundle(
        fingerprint,
        dataset_sha256=dataset_digest,
        system_type=system,
        pathway="mlflow",
        mlflow={k: v for k, v in meta.items() if v is not None},
        results=results,
    )
    written = write_evidence_bundle(bundle, write_to) if write_to is not None else None
    return ModelVersionAssessment(
        bundle=bundle, report=report, fingerprint=fingerprint, path=written
    )
