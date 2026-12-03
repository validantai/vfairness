"""Exact evidence for gate tests whose subject is another rule (2026-11-16).

Since the gate reads its verdict off an interval, a bare number handed to
``evaluate_from_metrics`` is INCONCLUSIVE when it is inside its bound: a point
estimate alone is not evidence. Many tests use such a number as the APPROVED
control for a different rule (a baseline guard, a margin, a vacuous bound, the
direction of a ratio). For those tests the uncertainty is not the subject, so they
state it explicitly: the value is given with a zero-width interval, which is the
claim "this number is exact". Under that claim the three-state rule reduces to the
point comparison those tests were written against. It is never used by the tests
of the interval rule itself (``test_gate_three_state_interval_verdict.py``).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping

from vfairness._triage import is_measured
from vfairness.evaluation.vfairness_metrics._metric_direction import MetricInterval


def exact_intervals(metrics: Mapping[str, Any]) -> Dict[str, MetricInterval]:
    """A zero-width interval at every measured value; nothing for the others."""
    return {
        name: MetricInterval(float(v), float(v), float(v), float(v), method="exact (test evidence)")
        for name, v in metrics.items()
        if is_measured(v)
    }


def exact_evidence(metrics: Any) -> Dict[str, Any]:
    """Keyword arguments for ``evaluate_from_metrics``: the metrics and their exact intervals."""
    if not isinstance(metrics, Mapping):
        return {"metrics": metrics}
    return {"metrics": metrics, "intervals": exact_intervals(metrics)}
