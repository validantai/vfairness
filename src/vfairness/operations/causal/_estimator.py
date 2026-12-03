"""DoWhy's linear-regression estimator with the library's fits.

DoWhy's refuters refit an estimate through the estimator that made it (a copy,
fitted on the perturbed rows). The stress tests name this class to DoWhy (by its
module path, see ``refute._ESTIMATOR_METHOD``), so each refuter perturbs and
refits the very total effect the decomposition reports (see ``_contrasts``).
DoWhy is an optional dependency and imports this module itself. Every name here
starts with an underscore: nothing in this module is a public unit.
"""

from __future__ import annotations

from typing import Any, List, Optional

from ._contrasts import _fit_total

try:
    from dowhy.causal_estimator import CausalEstimate
    from dowhy.causal_estimators.linear_regression_estimator import (
        LinearRegressionEstimator as _Base,
    )
except ImportError:  # pragma: no cover - without DoWhy nothing names this class
    _Base = object  # type: ignore[assignment,misc]


class _PerGroupEstimator(_Base):  # type: ignore[misc,valid-type]
    """Fits the outcome within each group of the treatment, holding the backdoor set
    and the effect modifiers equal, and answers the mean over the rows of the
    outcome at one value minus at the other (see ``_contrasts._fit_total``)."""

    def fit(self, data: Any, effect_modifier_names: Optional[List[str]] = None, **_: Any) -> Any:
        self.reset_encoders()
        self._effect_modifier_names = [
            c for c in (effect_modifier_names or []) if c in data.columns
        ]
        self._effect_modifiers = None
        self._observed_common_causes_names = [
            c for c in self._target_estimand.get_adjustment_set() if c in data.columns
        ]
        self.symbolic_estimator = self.construct_symbolic_estimator(self._target_estimand)
        self._total = _fit_total(
            data,
            self._target_estimand.treatment_variable[0],
            self._target_estimand.outcome_variable[0],
            self._observed_common_causes_names + self._effect_modifier_names,
        )
        return self

    def estimate_effect(
        self,
        data: Any,
        treatment_value: Any = 1,
        control_value: Any = 0,
        target_units: Any = None,
        **_: Any,
    ) -> Any:
        self._target_units = target_units
        self._treatment_value = treatment_value
        self._control_value = control_value
        estimate = CausalEstimate(
            data=data,
            treatment_name=self._target_estimand.treatment_variable,
            outcome_name=self._target_estimand.outcome_variable,
            estimate=self._total.effect(treatment_value, control_value),
            control_value=control_value,
            treatment_value=treatment_value,
            target_estimand=self._target_estimand,
            realized_estimand_expr=self.symbolic_estimator,
        )
        estimate.add_estimator(self)
        return estimate
