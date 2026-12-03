"""Fix wave P2-09: the top-level defects the second examiner proved, and residuals.

Each class pins one audit finding with the defect's own input, a healthy control
that proves real data is still measured, and expected values recomputed here
rather than copied from the output. The ASR size floor and the reference-data
geography filter are pinned beside their existing tests
(tests/test_audio_asr_disparity.py, tests/test_bias_stage5_reference_data.py).

1. calibration_curve, plot_reliability_diagram and the other binning entry
   points: any strategy other than exactly 'uniform' was binned by quantiles.
2. status / require_checked: a callable defined outside vfairness was reduced to
   its bare name, matched vfairness units and answered CHECKED.
3. CapabilityStatus.preview: the exact derivation was unpinned.
4. streaming_*: a None prediction raised a bare TypeError, and a NaN
   min_group_size switched the small-denominator disclosure off.
5. Residuals: get_palettes handed out the live registry, fleurs_references
   cached an error page as a load of 0 rows, SurfaceStatus.share answered
   impossible shares, and is_measured counted np.timedelta64 as a number.
"""

from __future__ import annotations

import importlib
import math
import warnings

import numpy as np
import pandas as pd
import pytest

import vfairness
from vfairness._triage import is_measured, measured_values
from vfairness.audio import fleurs_references
from vfairness.post_processing.calibration.methods import HistogramBinning
from vfairness.post_processing.calibration.metrics import (
    brier_score_decomposition,
    calibration_curve,
    ece_confidence_intervals,
    expected_calibration_error,
    maximum_calibration_error,
)
from vfairness.status import CapabilityStatus, SurfaceStatus
from vfairness.streaming import (
    stream_group_counts,
    streaming_demographic_parity,
    streaming_selection_rates,
)

status_mod = importlib.import_module("vfairness.status")


def _caught(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(w.message) for w in rec]


# ── 1. binning strategy ─────────────────────────────────────────────────────

_RNG = np.random.default_rng(0)
_Y = _RNG.integers(0, 2, 200)
_P = _RNG.random(200)
_G = np.array(["a", "b"] * 100)

_BAD_STRATEGIES = ["Uniform", "UNIFORM", "uniforn", " uniform", "Quantile", "", None]


def _ece_by_hand(y, p, bins):
    """ECE over a list of index arrays, one per bin."""
    n = len(y)
    return sum(len(b) / n * abs(y[b].mean() - p[b].mean()) for b in bins if len(b))


def _uniform_bins(p, k=10):
    idx = np.minimum((p * k).astype(int), k - 1)
    return [np.flatnonzero(idx == i) for i in range(k)]


def _quantile_bins(p, k=10):
    # 200 distinct scores: equal-count bins of 20, in score order.
    order = np.argsort(p)
    return list(order.reshape(k, -1))


class TestBinningStrategyIsValidated:
    """Measured before the fix: 'Uniform' gave ECE 0.229 (the quantile value)
    where 'uniform' gives 0.245, with no warning, on every binning entry point."""

    @pytest.mark.parametrize("strategy", _BAD_STRATEGIES)
    @pytest.mark.parametrize(
        "call",
        [
            lambda s: calibration_curve(_Y, _P, strategy=s),
            lambda s: expected_calibration_error(_Y, _P, strategy=s),
            lambda s: maximum_calibration_error(_Y, _P, strategy=s),
            lambda s: brier_score_decomposition(_Y, _P, strategy=s),
            lambda s: ece_confidence_intervals(_Y, _P, _G, strategy=s, n_bootstrap=20),
            lambda s: HistogramBinning(strategy=s),
        ],
        ids=["curve", "ece", "mce", "brier", "ece_ci", "histogram"],
    )
    def test_an_unknown_strategy_raises_naming_the_allowed_values(self, call, strategy):
        with pytest.raises(ValueError, match=r"'uniform', 'quantile'"):
            call(strategy)

    @pytest.mark.parametrize("strategy", ["Uniform", "uniforn", "quantiles"])
    def test_the_reliability_diagram_refuses_rather_than_captioning_another_method(self, strategy):
        pytest.importorskip("matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        with pytest.raises(ValueError, match="binning strategy"):
            vfairness.plot_reliability_diagram(_Y, _P, strategy=strategy, show_histogram=False)

    def test_control_both_real_strategies_measure_their_own_binning(self):
        uniform = _ece_by_hand(_Y, _P, _uniform_bins(_P))
        quantile = _ece_by_hand(_Y, _P, _quantile_bins(_P))
        assert abs(uniform - quantile) > 0.01  # the two methods really differ here
        assert calibration_curve(_Y, _P, strategy="uniform").overall_ece == pytest.approx(uniform)
        assert calibration_curve(_Y, _P, strategy="quantile").overall_ece == pytest.approx(quantile)
        assert expected_calibration_error(
            _Y, _P, strategy="uniform"
        ).overall_value == pytest.approx(uniform)
        assert expected_calibration_error(
            _Y, _P, strategy="quantile"
        ).overall_value == pytest.approx(quantile)
        assert HistogramBinning(strategy="quantile").fit(_Y, _P).bin_edges_[1] < 0.1

    def test_control_the_caption_carries_the_uniform_value(self):
        pytest.importorskip("matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        ax = vfairness.plot_reliability_diagram(_Y, _P, strategy="uniform", show_histogram=False)
        uniform = _ece_by_hand(_Y, _P, _uniform_bins(_P))
        assert [t.get_text() for t in ax.texts] == [f"ECE = {uniform:.3f}"]


# ── 2. status and require_checked on a callable from elsewhere ──────────────


def _ledger(**states):
    names = list(states)
    return {
        "states_by_unit": dict(states),
        "detail_by_unit": {n: 0 for n in names},
        "details": ["synthetic"],
        "preview_units": [],
        "counts": {},
        "evidence_dates": [],
        "library_version": "test",
    }


_DPD = vfairness.demographic_parity_difference
_DPD_NAME = f"{_DPD.__module__}.{_DPD.__qualname__}"


def demographic_parity_difference(y_true, y_pred, sensitive_features):  # noqa: D103
    """A user's own function that shares a vfairness name."""
    return 0.0


def fit():  # noqa: D103
    return None


@pytest.fixture
def ledger(monkeypatch):
    """A fixed ledger, so the answers do not move with each regeneration."""
    data = _ledger(
        **{
            _DPD_NAME: "CHECKED",
            "vfairness.evaluation.vfairness_metrics.analyzer.FairnessAnalyzer"
            ".demographic_parity_difference": "CHECKED",
            "vfairness.some.module.Model.fit": "CHECKED",
        }
    )
    monkeypatch.setattr(status_mod, "_cache", data)
    return data


class TestForeignCallablesAreNotChecked:
    """Measured before the fix: status(fairlearn's demographic_parity_difference)
    answered CHECKED over two vfairness units, a user's `def fit` CHECKED over
    35, and require_checked passed both."""

    @pytest.mark.parametrize(
        "obj",
        [demographic_parity_difference, fit, lambda: None, len],
        ids=["own_namesake", "own_fit", "lambda", "builtin_len"],
    )
    def test_a_callable_defined_elsewhere_is_not_checked_with_the_reason(self, ledger, obj):
        res = vfairness.status(obj)
        assert res.state == "NOT CHECKED" and res.checked is False
        assert res.units == ()
        assert "outside vfairness" in res.detail
        assert res.preview is True  # the beta stands behind none of it
        with pytest.raises(RuntimeError, match="not CHECKED"):
            vfairness.require_checked(obj)

    def test_a_real_foreign_library_function_is_not_checked(self, ledger):
        fairlearn = pytest.importorskip("fairlearn.metrics")
        res = vfairness.status(fairlearn.demographic_parity_difference)
        assert res.state == "NOT CHECKED" and res.name.startswith("fairlearn.")
        with pytest.raises(RuntimeError):
            vfairness.require_checked(fairlearn.demographic_parity_difference)

    def test_control_the_vfairness_callable_and_the_bare_name_still_resolve(self, ledger):
        own = vfairness.status(_DPD)
        assert own.state == "CHECKED" and own.units == (_DPD_NAME,)
        assert vfairness.require_checked(_DPD) is None
        # A STRING is a question about vfairness's own names, so its tail match
        # (both namesakes) is unchanged.
        assert len(vfairness.status("demographic_parity_difference").units) == 2
        assert vfairness.status("fit").units == ("vfairness.some.module.Model.fit",)

    def test_a_module_name_that_only_starts_with_vfairness_is_foreign(self, ledger):
        def f():
            return None

        f.__module__ = "vfairness_contrib.metrics"
        f.__qualname__ = "demographic_parity_difference"
        assert vfairness.status(f).state == "NOT CHECKED"
        assert vfairness.status(f).units == ()


# ── 3. CapabilityStatus.preview ─────────────────────────────────────────────


class TestPreviewDerivationIsExact:
    """Loosening `preview` to a case-insensitive match or to `scope != 'core'`
    left every earlier test green; these pin the exact derivation."""

    @pytest.mark.parametrize(
        "scope", ["Preview", "PREVIEW", " preview", "preview ", "experimental", "", None]
    )
    def test_anything_but_an_exact_scope_is_not_preview(self, scope):
        assert CapabilityStatus(name="x", state="CHECKED", detail="d", scope=scope).preview is False

    def test_control_the_exact_scopes(self):
        assert CapabilityStatus(name="x", state="CHECKED", detail="d").preview is False
        assert (
            CapabilityStatus(name="x", state="CHECKED", detail="d", scope="preview").preview is True
        )
        assert (
            CapabilityStatus(
                name="x", state="NOT CHECKED", detail="d", scope="outside vfairness"
            ).preview
            is True
        )


# ── 4. streaming ────────────────────────────────────────────────────────────


def _two_groups(none_at):
    sens = ["a"] * 50 + ["b"] * 50
    pred = [1] * 25 + [0] * 25 + [1] * 10 + [0] * 40
    pred[none_at] = None
    return pred, sens


class TestStreamingExcludesMissingPredictions:
    """Measured before the fix: a None prediction raised "'<' not supported
    between instances of 'int' and 'NoneType'" in all three entry points, while
    demographic_parity_difference excluded the row and measured 0.2898."""

    @pytest.mark.parametrize("none_at", [0, 30, 99])
    @pytest.mark.parametrize("chunk", [7, 100_000])
    @pytest.mark.parametrize("box", ["list", "object_array", "series"])
    def test_a_none_prediction_is_excluded_and_disclosed(self, none_at, chunk, box):
        pred, sens = _two_groups(none_at)
        if box == "object_array":
            pred = np.array(pred, dtype=object)
        elif box == "series":
            pred = pd.Series(pred, dtype=object)
        pos_a = 25 - (1 if none_at < 25 else 0)
        tot_a = 50 - (1 if none_at < 50 else 0)
        tot_b = 50 - (1 if none_at >= 50 else 0)
        expected = abs(pos_a / tot_a - 10 / tot_b)
        value, msgs = _caught(lambda: streaming_demographic_parity(pred, sens, chunk_size=chunk))
        assert value == pytest.approx(expected)
        assert any("1 of 100 rows" in m for m in msgs), msgs
        rates, msgs = _caught(lambda: streaming_selection_rates(pred, sens, chunk_size=chunk))
        assert rates["a"] == pytest.approx(pos_a / tot_a)
        assert rates["b"] == pytest.approx(10 / tot_b)
        assert any("1 of 100 rows" in m for m in msgs), msgs
        counts, _ = _caught(lambda: stream_group_counts(pred, sens, chunk_size=chunk))
        assert counts == {"a": (pos_a, tot_a), "b": (10, tot_b)}

    def test_the_streamed_value_matches_the_whole_array_metric(self):
        pred, sens = _two_groups(0)
        whole, _ = _caught(
            lambda: vfairness.demographic_parity_difference(
                np.zeros(100), np.array(pred, dtype=object), sens
            )
        )
        streamed, _ = _caught(lambda: streaming_demographic_parity(pred, sens))
        assert streamed == pytest.approx(whole)

    def test_control_complete_predictions_exclude_nothing(self):
        sens = ["a"] * 50 + ["b"] * 50
        pred = [1] * 25 + [0] * 25 + [1] * 10 + [0] * 40
        value, msgs = _caught(lambda: streaming_demographic_parity(pred, sens))
        assert value == pytest.approx(0.5 - 0.2)
        assert not any("excluded" in m for m in msgs), msgs

    def test_non_binary_predictions_still_raise(self):
        with pytest.raises(vfairness.exceptions.InvalidDataError):
            streaming_demographic_parity([1, 2, None, 0], ["a", "a", "b", "b"])


class TestSelectionRatesRefuseAnUnusableFloor:
    """Measured before the fix: min_group_size=nan returned {'c': 1.0} for a
    one-row group with no warning, because `tot < nan` is False for every group."""

    _SENS = ["a"] * 50 + ["b"] * 49 + ["c"]
    _PRED = [1, 0] * 25 + [1] * 10 + [0] * 39 + [1]

    @pytest.mark.parametrize("floor", [float("nan"), np.float64("nan"), None, float("inf")])
    def test_a_floor_that_is_not_a_number_is_named_and_every_size_disclosed(self, floor):
        rates, msgs = _caught(
            lambda: streaming_selection_rates(self._PRED, self._SENS, min_group_size=floor)
        )
        assert rates == pytest.approx({"a": 0.5, "b": 10 / 49, "c": 1.0})
        hit = [m for m in msgs if "not a usable size floor" in m]
        assert len(hit) == 1, msgs
        assert "'c' (n=1)" in hit[0] and "'a' (n=50)" in hit[0]

    def test_control_a_real_floor_names_only_the_small_group(self):
        _, msgs = _caught(
            lambda: streaming_selection_rates(self._PRED, self._SENS, min_group_size=30)
        )
        assert any("'c' (n=1)" in m and "'a'" not in m for m in msgs), msgs
        _, quiet = _caught(
            lambda: streaming_selection_rates(self._PRED, self._SENS, min_group_size=1)
        )
        assert quiet == []


# ── 5. residuals ────────────────────────────────────────────────────────────


class TestGetPalettesReturnsACopy:
    def test_editing_the_result_changes_no_later_call(self):
        before = vfairness.get_palettes()
        styles = vfairness.get_available_styles()
        first = next(iter(before))
        nested_key = next(iter(before[first]))
        edited = vfairness.get_palettes()
        edited["injected"] = {"primary": "#000000"}
        edited[first][nested_key] = "#000000"
        after = vfairness.get_palettes()
        assert after == before
        assert "injected" not in after
        assert vfairness.get_available_styles() == styles


_GOOD_TSV = (
    "1855\ta.wav\tErster Satz.\terster satz\te r s\t48000\tMALE\n"
    "1856\tb.wav\tZweiter Satz.\tzweiter satz\tz w e\t32000\tFEMALE\n"
)
_ERROR_PAGE = "<!DOCTYPE html><html><body>Access to this dataset is restricted</body></html>\n"


class TestFleursDoesNotCacheAnEmptyLoad:
    """Measured before the fix: an HTML access page came back 'loaded' with
    n_rows 0 and was cached, so a later good fetch was never made."""

    def test_an_error_page_is_refused_and_not_cached(self, tmp_path):
        calls = []

        def fetch(body):
            def _f(url, timeout):
                calls.append(url)
                return body.encode("utf-8")

            return _f

        bad = fleurs_references(
            "de_de", accept_licence=True, cache_dir=str(tmp_path), fetch=fetch(_ERROR_PAGE)
        )
        assert bad["status"] == "not_loaded" and "holds no FLEURS row" in bad["reason"]
        assert "rows" not in bad
        assert not (tmp_path / "de_de" / "test.tsv").exists()
        good = fleurs_references(
            "de_de", accept_licence=True, cache_dir=str(tmp_path), fetch=fetch(_GOOD_TSV)
        )
        assert len(calls) == 2
        assert good["status"] == "loaded" and good["n_rows"] == 2
        assert good["rows"][1]["duration_seconds"] == pytest.approx(2.0)

    def test_an_empty_file_already_in_the_cache_is_refused_and_removed(self, tmp_path):
        stale = tmp_path / "de_de" / "test.tsv"
        stale.parent.mkdir(parents=True)
        stale.write_text(_ERROR_PAGE, encoding="utf-8")
        res = fleurs_references(
            "de_de", accept_licence=True, cache_dir=str(tmp_path), fetch=lambda u, t: b""
        )
        assert res["status"] == "not_loaded" and "cached" in res["reason"]
        assert not stale.exists()


def _surface(total, counts):
    return SurfaceStatus(total=total, counts=counts, evidence_dates=(), library_version="t")


class TestShareRefusesAnImpossibleLedger:
    """Measured before the fix: 2.0, -0.5 and a bare NaN came back as shares."""

    @pytest.mark.parametrize(
        "total, counts",
        [
            (10, {"CHECKED": 20}),
            (10, {"CHECKED": -5, "NOT CHECKED": 15}),
            (10, {"CHECKED": 6, "NOT CHECKED": 6}),
            (float("nan"), {"CHECKED": 3}),
            (10, {"CHECKED": float("nan")}),
            (float("inf"), {"CHECKED": 3}),
        ],
    )
    def test_an_impossible_share_raises(self, total, counts):
        with pytest.raises(ValueError, match="could-not-answer"):
            _surface(total, counts).share("CHECKED")

    def test_control_a_consistent_and_an_under_tallied_ledger_still_answer(self):
        assert _surface(10, {"CHECKED": 6, "NOT CHECKED": 4}).share("checked") == pytest.approx(0.6)
        assert _surface(10, {"CHECKED": 6, "NOT CHECKED": 4}).share("FIX PENDING") == 0.0
        # Under-tallied: a state that IS in counts answers, as the docstring draws it.
        assert _surface(10, {"CHECKED": 6}).share("CHECKED") == pytest.approx(0.6)


class TestDurationsAreNotMeasurements:
    @pytest.mark.parametrize(
        "value", [np.timedelta64(5), np.timedelta64(5, "ns"), np.timedelta64(2, "D")]
    )
    def test_a_timedelta_is_not_measured(self, value):
        assert is_measured(value) is False
        assert measured_values([1.5, value]) == [1.5]

    def test_control_integers_and_floats_still_count(self):
        assert measured_values([np.int64(5), np.float32(0.5), 2]) == pytest.approx([5.0, 0.5, 2.0])
        assert not math.isnan(sum(measured_values([np.int8(3)])))
