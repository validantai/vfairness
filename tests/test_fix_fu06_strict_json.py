"""FU-06 (2026-11-30): strict JSON at every ``to_dict`` boundary.

The rule decided 2026-11-29: a ``to_dict`` writes ``None`` for a number nobody
measured and KEEPS THE KEY; the object itself keeps its NaN; DataFrames keep
NaN. Before this file, a census of every public class under ``src/vfairness``
with a ``to_dict`` / ``as_dict`` / ``to_json`` / summary-dict method, each built
with its numbers unmeasured, found 111 of 145 writing a bare NaN, so
``json.dumps(obj.to_dict(), allow_nan=False)`` raised and a browser's
``JSON.parse`` refused the whole document.

ONE parametrised test covers the whole census. The census is recomputed here by
an AST scan at collection time, so a class added later is tested by default;
a class that cannot be built sensibly must be named in ``SKIP`` with its
reason, and a build failure that is not named there fails the test rather than
vanishing. Each case checks four things:

* the degenerate instance (every float NaN, one group, could-not-check) writes
  strict JSON;
* each unmeasured number comes out as ``None`` at the same place, key present;
* the object still holds its NaN afterwards (the boundary copies, it does not
  repair);
* a healthy control, the same class built with a measured 0.375 in every float
  slot, still carries 0.375 (a fix that nulled everything would fail here).
"""

from __future__ import annotations

import ast
import collections.abc as cabc
import dataclasses
import enum
import importlib
import json
import math
import typing
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

NAN = float("nan")
HEALTHY = 0.375
SRC = Path(__file__).resolve().parents[1] / "src" / "vfairness"
METHODS = ("to_dict", "as_dict", "to_json", "summary_dict", "to_summary_dict")
SUMMARIES = ("summary", "get_summary")

# Classes that are in the census but not built here, each with its reason.
SKIP: Dict[str, str] = {
    "vfairness.llm._base.SerializableMixin": (
        "a mixin with no fields of its own; its to_dict is exercised through every "
        "one of its result subclasses in this census"
    ),
}


# ---------------------------------------------------------------------------
# Census
# ---------------------------------------------------------------------------


def _census() -> List[Tuple[str, str]]:
    """(module, class) for every class with a dict/JSON method, own or inherited."""
    classes: Dict[str, dict] = {}
    for path in sorted(SRC.rglob("*.py")):
        module = ".".join(path.relative_to(SRC.parent).with_suffix("").parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ClassDef):
                continue
            own = set()
            for item in node.body:
                if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                returns = ast.unparse(item.returns) if item.returns else ""
                if item.name in METHODS or (item.name in SUMMARIES and "ict" in returns):
                    own.add(item.name)
            classes[f"{module}.{node.name}"] = {
                "module": module,
                "name": node.name,
                "bases": [ast.unparse(b).split(".")[-1] for b in node.bases],
                "own": own,
            }
    by_name: Dict[str, List[str]] = {}
    for key, info in classes.items():
        by_name.setdefault(info["name"], []).append(key)

    def has_method(key: str, seen: Tuple[str, ...] = ()) -> bool:
        info = classes[key]
        if info["own"]:
            return True
        return any(
            has_method(parent, seen + (key,))
            for base in info["bases"]
            for parent in by_name.get(base, [])
            if parent not in seen
        )

    return sorted((v["module"], v["name"]) for k, v in classes.items() if has_method(k))


CENSUS = _census()


# ---------------------------------------------------------------------------
# A generic builder: every float slot gets ``fill``; other required fields get a
# one-group stand-in of their annotated type.
# ---------------------------------------------------------------------------


def _floatish(tp: Any) -> bool:
    if tp in (float, np.floating, np.float64):
        return True
    if typing.get_origin(tp) is typing.Union:
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return any(_floatish(a) for a in args) and all(a is int or _floatish(a) for a in args)
    return False


def _stand_in(tp: Any, fill: float, depth: int = 0) -> Any:
    if depth > 6:
        return None
    if tp is typing.Any or tp is object or _floatish(tp):
        return fill
    if tp is bool:
        return False
    if tp is int:
        return 1
    if tp is str:
        return "x"
    if tp is type(None):
        return None
    if tp is datetime:
        return datetime(2026, 1, 1, tzinfo=timezone.utc)
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return list(tp)[0]
    if tp is np.ndarray:
        return np.array([fill, HEALTHY])
    if tp is pd.DataFrame:
        return pd.DataFrame({"a": [fill, HEALTHY]})
    if tp is pd.Series:
        return pd.Series([fill, HEALTHY])
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return _build_dataclass(tp, fill, depth=depth + 1)[0]
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin is typing.Union:
        non_none = [a for a in args if a is not type(None)]
        return _stand_in(non_none[0], fill, depth) if non_none else None
    if origin in (dict, cabc.Mapping) or tp is dict:
        value = _stand_in(args[1], fill, depth + 1) if args else fill
        return {"x": value}
    if origin is tuple:
        if args and args[-1] is not Ellipsis:
            return tuple(_stand_in(a, fill, depth + 1) for a in args)
        return (_stand_in(args[0], fill, depth + 1) if args else fill,)
    if origin in (list, set, frozenset, cabc.Sequence, cabc.Iterable) or tp in (list, tuple):
        return [_stand_in(args[0], fill, depth + 1) if args else fill]
    return None


def _carries_numbers(tp: Any, depth: int = 0) -> bool:
    """True when a container type can hold a float or a result dataclass."""
    if depth > 3:
        return False
    if _floatish(tp) or tp in (np.ndarray, pd.DataFrame, pd.Series):
        return True
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return True
    return any(_carries_numbers(a, depth + 1) for a in typing.get_args(tp) if a is not Ellipsis)


def _hints(cls: type) -> Dict[str, Any]:
    try:
        return typing.get_type_hints(cls)
    except Exception:  # noqa: BLE001 - an unresolvable hint is read as Any below
        return {}


def _build_dataclass(cls: type, fill: float, depth: int = 0, **overrides: Any):
    """An instance with ``fill`` in every float slot the constructor accepts.

    A constructor that refuses NaN in a slot is honest, not a defect: that slot
    simply cannot hold an unmeasured number. So when the all-NaN build is
    refused, each float slot is tried alone and only the accepted ones are kept,
    and when a container field (a dict of bounds, say) refuses NaN too, the
    containers are filled with a measured value and only the float slots keep
    the NaN. Returns ``(instance, names_of_filled_float_fields)``.
    """
    hints = _hints(cls)
    floats: List[str] = []
    required: Dict[str, Any] = {}
    optional: Dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if not f.init or f.name in overrides:
            continue
        tp = hints.get(f.name, f.type)
        defaulted = (
            f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING
        )
        if _floatish(tp):
            floats.append(f.name)
        elif not defaulted:
            required[f.name] = tp
        elif depth == 0 and _carries_numbers(tp):
            # A defaulted container of numbers (``decompositions=[]``) would
            # otherwise never be tested holding one.
            optional[f.name] = tp
    last_error: Optional[Exception] = None
    attempts = [(c, rich) for rich in (True, False) for c in dict.fromkeys((fill, HEALTHY))]
    for container_fill, rich in attempts:
        fields_to_fill = {**required, **(optional if rich else {})}
        base = {n: _stand_in(tp, container_fill, depth) for n, tp in fields_to_fill.items()}
        base.update(overrides)
        try:
            return cls(**base, **{n: fill for n in floats}), floats
        except Exception:  # noqa: BLE001 - narrowed slot by slot below
            pass
        accepted = []
        for name in floats:
            try:
                cls(**base, **{name: fill})
            except Exception:  # noqa: BLE001 - this slot refuses the value
                continue
            accepted.append(name)
        try:
            return cls(**base, **{n: fill for n in accepted}), accepted
        except Exception as exc:  # noqa: BLE001 - tried again with measured containers
            last_error = exc
    raise AssertionError(f"could not build {cls.__qualname__}: {last_error!r}")


# ---------------------------------------------------------------------------
# Hand-built cases: classes that are not dataclasses, or whose generic stand-in
# is not a value their to_dict can read. Each returns (obj, method, floats).
# ---------------------------------------------------------------------------


def _threshold_analysis_report(fill: float):
    from vfairness.post_processing.threshold_optimization.analyzer import ThresholdAnalysisReport

    obj, floats = _build_dataclass(ThresholdAnalysisReport, fill, feasible_regions={})
    obj.optimal_thresholds = {"demographic_parity": {"accuracy": fill}}
    return obj, "to_dict", floats


def _coverage_policy(fill: float):
    from vfairness.operations.cicd.coverage import CoveragePolicy

    # A policy REFUSES a non-finite bound at construction (ConfigurationError),
    # so it can never carry one; the degenerate case here is one attribute, one
    # metric, no intersection, and the check is that it still writes strict JSON.
    bound = HEALTHY if fill == HEALTHY else 0.1
    policy = CoveragePolicy("p", "1", ("g",), {"demographic_parity_difference": bound})
    return policy, "to_dict", []


def _policy_decision(fill: float):
    from vfairness.operations.cicd.coverage import CoverageItem, PolicyDecision
    from vfairness.operations.cicd.gate import IntersectionalGateDecision

    policy, _, _ = _coverage_policy(fill)
    item, _ = _build_dataclass(CoverageItem, fill)
    measurement, _ = _build_dataclass(IntersectionalGateDecision, fill)
    obj, floats = _build_dataclass(
        PolicyDecision, fill, policy=policy, items=[item], measurement=measurement
    )
    return obj, "to_dict", floats


def _report_card(fill: float):
    from vfairness.operations.cicd.gate import FairnessReportCard, GateDecision

    decision, _ = _build_dataclass(GateDecision, fill)
    return FairnessReportCard(decision, model_name="m"), "to_dict", []


def _adverse_action_reasons(fill: float):
    from vfairness.operations.reporting.compliance import AdverseActionReasons

    entries = [{"feature": "income", "contribution": fill, "reason_code": "R1"}]
    return AdverseActionReasons(entries, features_examined=1), "to_dict", []


def _feasible_thresholds(fill: float):
    from vfairness.post_processing.threshold_optimization.constraints import FeasibleThresholds

    return FeasibleThresholds({"a": [fill, HEALTHY]}), "to_dict", []


def _proxy_chain_result(fill: float):
    from vfairness.preprocessing.feature_engineering.correlation import ProxyChainResult

    chain = {"chain": ["zip", "income"], "strength": fill, "links": [fill, HEALTHY]}
    return ProxyChainResult([chain]), "to_dict", []


def _bias_monitor(fill: float):
    from vfairness.operations.cicd.monitor import BiasMonitor

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        monitor = BiasMonitor(baseline_metrics={"demographic_parity_difference": fill})
    return monitor, "get_summary", []


def _fairness_test_suite(fill: float):
    from vfairness.operations.cicd.testing import FairnessTestSuite

    suite = FairnessTestSuite(protected_attributes=["g"])
    if np.isnan(fill):
        # One group: the parity difference has nothing to compare against.
        groups = np.array(["a"] * 8)
    else:
        groups = np.array(["a", "b"] * 4)
    y = np.array([0, 1] * 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        suite.test_predictions(y, y, groups, attr_name="g", raise_on_failure=False)
    return suite, "get_summary", []


def _fairness_experiment(fill: float):
    from vfairness.operations.experimentation.experiment import ExperimentResult, FairnessExperiment

    frame = pd.DataFrame({"g": ["a", "a"], "y": [1.0, 1.0]})
    exp = FairnessExperiment(frame, frame, ["g"], "y")
    exp._result, _ = _build_dataclass(ExperimentResult, fill)
    return exp, "get_summary", []


def _metrics_store(fill: float):
    from vfairness.operations.reporting.store import MetricsStore

    return MetricsStore(), "get_summary", []


def _causal_graph(fill: float):
    from vfairness.operations.causal.graph import CausalFairnessGraph

    return CausalFairnessGraph(), "summary", []


def _scan_result(fill: float):
    from vfairness.evaluation.vfairness_metrics.discovery import _ScanResult

    # A list subclass, so no dataclass stand-in: one violation and the measured
    # disparities carry the number (to_dict added in G2-16, 2026-12-01).
    scan = _ScanResult([{"attribute": "g", "metric": "dpd", "disparity": fill}])
    scan.measured_disparities = [fill, HEALTHY]
    scan.not_assessable = ["h: one group"]
    return scan, "to_dict", []


def _text_numbers(fill: float):
    from vfairness.preprocessing.bias_detection._encoding import _numbers_held_as_text

    # Built through the reader itself (added in the G2-R3 proxy fix, 2026-12-01):
    # digits held as text, an absence marker and the unmeasured value spelled out.
    # 'nan' reads as an absence marker; 'inf' is not a number in any format, so the
    # column is not read. Either way the summary carries a format name and counts.
    texts = pd.Series(["1.5", "2.25", "3.75", "n/a", str(fill)] * 4)
    read = _numbers_held_as_text("x", texts)
    assert read is not None
    return read, "summary", []


HAND_BUILT: Dict[str, Callable[[float], Tuple[Any, str, List[str]]]] = {
    "vfairness.preprocessing.bias_detection._encoding._TextNumbers": _text_numbers,
    "vfairness.post_processing.threshold_optimization.analyzer.ThresholdAnalysisReport": (
        _threshold_analysis_report
    ),
    "vfairness.operations.cicd.coverage.CoveragePolicy": _coverage_policy,
    "vfairness.operations.cicd.coverage.PolicyDecision": _policy_decision,
    "vfairness.operations.cicd.gate.FairnessReportCard": _report_card,
    "vfairness.operations.reporting.compliance.AdverseActionReasons": _adverse_action_reasons,
    "vfairness.post_processing.threshold_optimization.constraints.FeasibleThresholds": (
        _feasible_thresholds
    ),
    "vfairness.preprocessing.feature_engineering.correlation.ProxyChainResult": _proxy_chain_result,
    "vfairness.operations.cicd.monitor.BiasMonitor": _bias_monitor,
    "vfairness.operations.cicd.testing.FairnessTestSuite": _fairness_test_suite,
    "vfairness.operations.experimentation.experiment.FairnessExperiment": _fairness_experiment,
    "vfairness.operations.reporting.store.MetricsStore": _metrics_store,
    "vfairness.operations.causal.graph.CausalFairnessGraph": _causal_graph,
    "vfairness.evaluation.vfairness_metrics.discovery._ScanResult": _scan_result,
}


def _make(qualname: str, module: str, name: str, fill: float):
    if qualname in HAND_BUILT:
        return HAND_BUILT[qualname](fill)
    cls = getattr(importlib.import_module(module), name)
    assert dataclasses.is_dataclass(cls), (
        f"{qualname} is not a dataclass: give it a builder in HAND_BUILT or a reasoned "
        "entry in SKIP"
    )
    obj, floats = _build_dataclass(cls, fill)
    for method in ("to_dict", "as_dict"):
        if callable(getattr(obj, method, None)):
            return obj, method, floats
    raise AssertionError(f"{qualname} has no to_dict / as_dict")


def _serialise(obj: Any, method: str) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(obj, method)()


# ---------------------------------------------------------------------------
# Comparison of a field's value with what the boundary wrote for it
# ---------------------------------------------------------------------------


def _is_nan(v: Any) -> bool:
    return isinstance(v, (float, np.floating)) and math.isnan(v)


def _mirror(src: Any, out: Any, path: str, problems: List[str], healthy: bool) -> None:
    """Walk ``src`` and ``out`` in step wherever their shapes still agree.

    A to_dict may reshape a field (rename, summarise, nest); where the shapes
    part, there is no honest correspondence and the walk stops. Where they agree,
    an unmeasured number must be None and a measured one must be unchanged.
    """
    if dataclasses.is_dataclass(src) and not isinstance(src, type) and isinstance(out, dict):
        for f in dataclasses.fields(src):
            if f.name in out:
                _mirror(getattr(src, f.name), out[f.name], f"{path}.{f.name}", problems, healthy)
        return
    if isinstance(src, dict) and isinstance(out, dict):
        for k, v in src.items():
            if k in out:
                _mirror(v, out[k], f"{path}.{k}", problems, healthy)
        return
    if isinstance(src, np.ndarray):
        src = src.tolist()
    if isinstance(src, (list, tuple)) and isinstance(out, (list, tuple)) and len(src) == len(out):
        for i, (a, b) in enumerate(zip(src, out)):
            _mirror(a, b, f"{path}[{i}]", problems, healthy)
        return
    if _is_nan(src) and not healthy and out is not None:
        problems.append(f"{path}: unmeasured number written as {out!r}, not None")
    if healthy and isinstance(src, float) and src == pytest.approx(HEALTHY):
        if not (isinstance(out, float) and out == pytest.approx(HEALTHY)):
            problems.append(f"{path}: measured {HEALTHY} written as {out!r}")


CASES = [(f"{m}.{n}", m, n) for m, n in CENSUS]


def test_census_is_the_one_measured_before_the_fix():
    """The scan still finds the classes it found on 2026-11-30, and more is fine.

    A scan that silently found nothing would make the parametrised test below
    pass vacuously; 145 is the count the AST census recorded that day.
    """
    assert len(CASES) >= 145
    assert set(SKIP) <= {q for q, _, _ in CASES}, "a SKIP entry names a class that no longer exists"


@pytest.mark.parametrize(
    "qualname,module,name", CASES, ids=[q[len("vfairness.") :] for q, _, _ in CASES]
)
def test_to_dict_is_strict_json_with_unmeasured_as_null(qualname, module, name):
    if qualname in SKIP:
        pytest.skip(SKIP[qualname])
    # Optional extras the CI installs; a missing one is not this test's subject.
    try:
        importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - CI installs every extra
        pytest.skip(f"optional dependency not installed: {exc}")

    obj, method, floats = _make(qualname, module, name, NAN)
    out = _serialise(obj, method)

    # 1. Strict JSON.
    try:
        json.dumps(out, allow_nan=False)
    except ValueError as exc:
        raise AssertionError(f"{qualname}.{method}() is not strict JSON: {exc}") from None

    # 2. Unmeasured is None at the same place, key present.
    problems: List[str] = []
    if isinstance(out, dict):
        for f in floats:
            assert f in out, f"{qualname}.{method}() dropped the key of unmeasured field {f!r}"
        if dataclasses.is_dataclass(obj):
            _mirror(obj, out, "$", problems, healthy=False)
    assert not problems, "\n".join(problems)

    # 3. The object keeps its NaN.
    for f in floats:
        assert _is_nan(getattr(obj, f)), f"{qualname}.{f} was changed on the object by {method}()"

    # 4. Healthy control: a measured number is still a number.
    good, method, good_floats = _make(qualname, module, name, HEALTHY)
    good_out = _serialise(good, method)
    json.dumps(good_out, allow_nan=False)
    if isinstance(good_out, dict) and dataclasses.is_dataclass(good):
        _mirror(good, good_out, "$", problems, healthy=True)
    assert not problems, "\n".join(problems)


# ---------------------------------------------------------------------------
# Callers that read a to_dict and broke when its NaN became None
# ---------------------------------------------------------------------------

DPD = "demographic_parity_difference"


def test_per_group_brier_decomposition_still_reads_an_undefined_skill_score():
    """It packed each group through ``BrierDecomposition.to_dict`` and ``float()``.

    A group whose labels are all one class has no climatology, so its skill score
    is undefined. ``float(None)`` raised where ``float(nan)`` had passed it
    through; the function now reads the object. The measured group is the control.
    """
    from vfairness.post_processing.calibration.metrics import per_group_brier_decomposition

    rng = np.random.default_rng(7)
    groups = np.array(["a"] * 60 + ["b"] * 60)
    y = np.r_[rng.integers(0, 2, 60), np.ones(60, dtype=int)]
    p = rng.uniform(0.05, 0.95, 120)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = per_group_brier_decomposition(y, p, groups)
    assert math.isnan(out["b"]["skill_score"])
    # Control, recomputed here: BSS = 1 - Brier / (base rate * (1 - base rate)).
    base = y[:60].mean()
    brier = float(np.mean((p[:60] - y[:60]) ** 2))
    assert out["a"]["brier_score"] == pytest.approx(brier)
    assert out["a"]["skill_score"] == pytest.approx(1 - brier / (base * (1 - base)))


@pytest.mark.parametrize("bounds", [(NAN, NAN), (0.1, 0.3)], ids=["unmeasured", "measured"])
def test_dashboard_error_bars_read_a_null_bound(bounds):
    """``_add_metrics_panel`` subtracted a bound read straight off the dict.

    ``StatisticalResult.to_dict`` now writes None for an unmeasured bound, and
    ``0.2 - None`` raised out of ``create_fairness_dashboard``. An unmeasured
    bound now gives a NaN error bar (none drawn), and a measured one is unchanged.
    """
    pytest.importorskip("plotly")
    from vfairness.evaluation.vfairness_metrics._statistics import IntervalType, StatisticalResult
    from vfairness.evaluation.vfairness_metrics.visualization import create_fairness_dashboard

    lower, upper = bounds
    ci = StatisticalResult(
        point_estimate=0.2,
        lower_bound=lower,
        upper_bound=upper,
        confidence_level=0.95,
        method="bootstrap",
        interval_type=IntervalType.CONFIDENCE,
    ).to_dict()
    report = {"metrics": {DPD: 0.2}, "thresholds_used": {DPD: 0.1}, "metrics_with_ci": {DPD: ci}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = create_fairness_dashboard(report)
    bars = [t.error_y for t in fig.data if getattr(t, "error_y", None) is not None]
    bars = [b for b in bars if b.array is not None]
    assert len(bars) == 1
    plus, minus = bars[0].array[0], bars[0].arrayminus[0]
    if math.isnan(lower):
        assert math.isnan(plus) and math.isnan(minus)
    else:
        assert plus == pytest.approx(upper - 0.2)
        assert minus == pytest.approx(0.2 - lower)


def test_configuration_fingerprint_tells_a_nan_margin_from_no_margin():
    """The policy path fingerprints the gate settings from their dict.

    A NaN ``allow_degradation_margin`` makes the gate refuse the requirement as
    could-not-check; None switches it off. The JSON boundary writes both as null,
    so fingerprinting the boundary form gave two different settings one
    fingerprint. It fingerprints the raw form; the boundary still writes null.
    """
    from vfairness.operations.cicd.coverage import _effective_configuration, _fingerprint
    from vfairness.operations.cicd.gate import GateConfig, HierarchicalGateConfig

    def settings(margin):
        return GateConfig(metrics=[DPD], thresholds={DPD: 0.1}, allow_degradation_margin=margin)

    nan_margin, no_margin, a_margin = settings(NAN), settings(None), settings(0.05)
    hier = HierarchicalGateConfig()
    prints = [
        _fingerprint(_effective_configuration(c, hier, None))
        for c in (nan_margin, no_margin, a_margin)
    ]
    assert len(set(prints)) == 3
    assert nan_margin.to_dict()["allow_degradation_margin"] is None
    assert a_margin.to_dict()["allow_degradation_margin"] == pytest.approx(0.05)
    json.dumps(nan_margin.to_dict(), allow_nan=False)


def test_run_metadata_writes_a_nan_parameter_as_null():
    """``RunMetadata.parameters`` is a plain dict, so the census builder leaves it
    empty. A caller-recorded NaN setting rides on every result through it."""
    from vfairness.llm._base import RunMetadata

    meta = RunMetadata(parameters={"threshold": np.float32("nan"), "alpha": 0.3, "n": np.int64(4)})
    out = meta.to_dict()
    json.dumps(out, allow_nan=False)
    assert "threshold" in out["parameters"] and out["parameters"]["threshold"] is None
    assert out["parameters"]["alpha"] == pytest.approx(0.3)
    assert out["parameters"]["n"] == 4 and isinstance(out["parameters"]["n"], int)
    assert math.isnan(meta.parameters["threshold"])


@pytest.mark.parametrize(
    "module,name",
    [
        ("vfairness.operations.experimentation.experiment", "ExperimentResult"),
        ("vfairness.operations.reporting.reports", "GeneratedReport"),
    ],
)
def test_a_nan_in_metadata_is_null_at_the_boundary(module, name):
    """These two already nulled their own numbers field by field; the free-form
    ``metadata`` dict went out raw, so a NaN recorded there (a rate, a setting)
    still broke strict JSON. The census builder leaves ``Dict[str, Any]`` empty,
    so it is filled here."""
    cls = getattr(importlib.import_module(module), name)
    obj, _ = _build_dataclass(cls, NAN, metadata={"rate": NAN, "seed": 3, "share": HEALTHY})
    out = obj.to_dict()
    json.dumps(out, allow_nan=False)
    assert "rate" in out["metadata"] and out["metadata"]["rate"] is None
    assert out["metadata"]["share"] == pytest.approx(HEALTHY)
    assert out["metadata"]["seed"] == 3
    assert math.isnan(obj.metadata["rate"])


# ---------------------------------------------------------------------------
# Re-audit R-01: the same boundaries reached through their real producers
# ---------------------------------------------------------------------------


def _bare_nan_paths(o: Any, path: str = "$"):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _bare_nan_paths(v, f"{path}.{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from _bare_nan_paths(v, f"{path}[{i}]")
    elif isinstance(o, float) and not math.isfinite(o):
        yield path


def _gate_data():
    rng = np.random.default_rng(0)
    n = 400
    sex = np.array(["f", "m"] * (n // 2))
    race = np.repeat(["x", "y"], n // 2)
    y = rng.integers(0, 2, n)
    return y, sex, race


def _gate_cases():
    from vfairness.operations.cicd.coverage import CoveragePolicy
    from vfairness.operations.cicd.gate import GateConfig, HierarchicalGateConfig, ModelFairnessGate

    y, sex, race = _gate_data()
    both = {"sex": sex, "race": race}
    policy = CoveragePolicy("p", "1", ("sex",), {DPD: 0.1})
    return {
        "flat NaN minimum": lambda: ModelFairnessGate(
            config=GateConfig(min_group_size=NAN)
        ).evaluate(y, y, sex),
        "flat NaN threshold": lambda: ModelFairnessGate(
            config=GateConfig(thresholds={DPD: NAN})
        ).evaluate(y, y, sex),
        "hierarchy NaN minimum": lambda: ModelFairnessGate().evaluate_hierarchical(
            y, y, both, hierarchical_config=HierarchicalGateConfig(min_group_size=NAN)
        ),
        "hierarchy NaN multiplier": lambda: ModelFairnessGate().evaluate_hierarchical(
            y,
            y,
            both,
            hierarchical_config=HierarchicalGateConfig(
                default_intersection_threshold_multiplier=NAN
            ),
        ),
        "policy NaN threshold": lambda: ModelFairnessGate(
            config=GateConfig(thresholds={DPD: NAN})
        ).evaluate_against_policy(policy, y, y, {"sex": sex}),
    }


@pytest.mark.parametrize("label", list(_gate_cases()))
def test_r01_a_nan_setting_reaches_every_gate_decision_as_null(label):
    """R-01 items 1 to 4: a NaN minimum, threshold or multiplier, which the gate
    carries on purpose and answers with could-not-check, went out of
    GateDecision / IntersectionalGateDecision / PolicyDecision.to_dict bare at
    ``evaluated_scope.min_group_size``, ``small_sample_vacuous_minimum``,
    ``levels[i].thresholds``, ``hierarchical_config`` and ``configuration``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decision = _gate_cases()[label]()
        out = decision.to_dict()
    assert list(_bare_nan_paths(out)) == []
    json.dumps(out, allow_nan=False)
    if label == "flat NaN minimum":
        assert out["evaluated_scope"]["min_group_size"] is None
        assert out["small_sample_vacuous_minimum"] is None
        assert math.isnan(decision.small_sample_vacuous_minimum)
    if label == "flat NaN threshold":
        assert out["evaluated_scope"]["levels"][0]["thresholds"][DPD] is None
    if label == "hierarchy NaN multiplier":
        assert out["hierarchical_config"]["default_intersection_threshold_multiplier"] is None
    if label == "policy NaN threshold":
        assert out["configuration"]["gate"]["thresholds"][DPD] is None
        # The object keeps the NaN its fingerprint was taken over.
        assert math.isnan(decision.configuration["gate"]["thresholds"][DPD])


def test_r01_blocking_metrics_none_is_not_written_as_an_empty_list():
    """None means every metric blocks; [] would publish the warn-only mode."""
    from vfairness.operations.cicd.gate import GateConfig

    assert GateConfig(blocking_metrics=None).to_dict()["blocking_metrics"] is None
    assert GateConfig(blocking_metrics=[]).to_dict()["blocking_metrics"] == []
    assert GateConfig(blocking_metrics=[DPD]).to_dict()["blocking_metrics"] == [DPD]


def test_r01_monitor_records_and_config_are_strict_json():
    """R-01 items 5 and 6: MonitoringResult.to_dict wrote a NaN metric (a group
    with no positives) bare, and MonitorConfig.to_dict a NaN
    ``min_samples_for_alert`` / ``window_size``, which get_summary carries."""
    from vfairness.operations.cicd.monitor import BiasMonitor, MonitorConfig

    g = np.array(["a"] * 200 + ["b"] * 200)
    yp = np.array([1] * 150 + [0] * 50 + [1] * 50 + [0] * 150)
    yt = yp.copy()
    yt[200:] = 0  # group b has no positives: equalized odds is undefined
    metrics = ["demographic_parity_difference", "equalized_odds_difference"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        monitor = BiasMonitor(
            baseline_metrics={m: 0.0 for m in metrics},
            drift_threshold=0.1,
            config=MonitorConfig(metrics_to_monitor=metrics),
        )
        result = monitor.log_batch(yp, yt, g, batch_id="nan")
    assert math.isnan(result.metrics["equalized_odds_difference"])
    out = result.to_dict()
    json.dumps(out, allow_nan=False)
    assert out["metrics"]["equalized_odds_difference"] is None
    # Control: the measured gap is still there, recomputed: 150/200 - 50/200.
    assert out["metrics"]["demographic_parity_difference"] == pytest.approx(0.5)

    config = MonitorConfig(min_samples_for_alert=NAN, window_size=NAN)
    cfg = config.to_dict()
    json.dumps(cfg, allow_nan=False)
    assert cfg["min_samples_for_alert"] is None and cfg["window_size"] is None
    assert math.isnan(config.window_size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # A NaN window cannot size the monitor's buffers (it refuses at
        # construction), so the summary is read with the NaN alert minimum alone.
        summary = BiasMonitor(
            baseline_metrics={metrics[0]: 0.0}, config=MonitorConfig(min_samples_for_alert=NAN)
        ).get_summary()
    json.dumps(summary, allow_nan=False)
    assert summary["config"]["min_samples_for_alert"] is None
    assert MonitorConfig(window_size=7).to_dict()["window_size"] == 7


def test_r01_an_unscored_alert_is_strict_json():
    """R-01 item 7: create_alert returns UNSCORED with a NaN priority for an
    ordinary event, and to_dict wrote it bare."""
    from vfairness.operations.monitoring.alerts import FairnessAlertPrioritizer

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alert = FairnessAlertPrioritizer().create_alert({"metric_name": "demographic_parity"})
    assert math.isnan(alert.priority_score)
    out = alert.to_dict()
    json.dumps(out, allow_nan=False)
    for key in ("priority_score", "drift_score", "mean_shift"):
        assert key in out and out[key] is None, key


@pytest.mark.parametrize(
    "verdict,path",
    [
        ({"groundedness": 0.9, "model_id": NAN}, ("model_id",)),
        (
            {"groundedness": 0.9, "truncated": {"answer": {"chars": NAN}}},
            ("truncated", "answer", "chars"),
        ),
    ],
    ids=["model_id", "truncated"],
)
def test_r06_a_rungs_nan_metadata_is_null_in_groundedness_to_dict(verdict, path):
    """R-06: a judge rung that returns a NaN ``model_id`` or a NaN inside
    ``truncated`` reached GroundednessResult.to_dict bare (to_json was already
    strict). The score itself is the control and stays measured."""
    from vfairness.validity.groundedness import GroundednessScorer

    class Rung:
        def judge_groundedness(self, *, answer, contexts, question, language):
            return dict(verdict)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = GroundednessScorer(judge=Rung()).score("ans", ["ctx"])
    out = result.to_dict()
    json.dumps(out, allow_nan=False)
    node = out
    for key in path[:-1]:
        node = node[key]
    assert path[-1] in node and node[path[-1]] is None
    assert out["value"] == pytest.approx(0.9)
