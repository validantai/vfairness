"""Shared refit harness for the model-level readings (G-28, G-29).

Both :func:`~vfairness.evaluation.vfairness_metrics.multiplicity.alternative_model_probe`
and :func:`~vfairness.evaluation.vfairness_metrics.root_cause.disparity_root_cause`
refit a model class many times on parts of one frame and read group rates on
rows the fits never saw. This module holds what they share:

* :func:`_prepare_frame` codes a two-valued label (1 = favourable, declared or
  assumed, the disparity screen's rule), drops rows without a label or a group,
  and picks the feature columns. The protected attribute is never a feature.
* :func:`_make_learner` turns a scikit-learn estimator or a training callable
  into one ``fit(X, y, seed, params, columns) -> predict`` function. A bare
  estimator is wrapped with imputation, scaling and one-hot coding so mixed
  frames work; a ``Pipeline`` is used as given.
* :func:`_stratified_split` splits row indices by group and label, so every
  part holds every group in proportion.

Nothing here is public API; the two readings document the behaviour.
"""

from __future__ import annotations

import warnings
from itertools import product
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

#: ``fit(X, y, seed, params, columns)`` returns ``predict(X) -> 0/1 decisions``.
Learner = Callable[..., Callable[[pd.DataFrame], np.ndarray]]


def _prepare_frame(
    df: pd.DataFrame,
    *,
    label: str,
    protected_attribute: str,
    features: Optional[Sequence[str]],
    exclude: Optional[Sequence[str]],
    favourable_values: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Code the label and pick features; ``{"refusal": reason}`` when it cannot."""
    from vfairness.preprocessing.bias_detection.model_error import _coded

    if not isinstance(df, pd.DataFrame):
        return {"refusal": "the data must be a pandas DataFrame"}
    for col, role in ((label, "label"), (protected_attribute, "protected attribute")):
        if col not in df.columns:
            return {"refusal": f"the {role} column '{col}' is not in the data"}
    coded, fav, basis, refusal = _coded(df[label], label, favourable_values)
    if coded is None:
        return {"refusal": refusal}
    skipped: List[Dict[str, str]] = []
    leave = {label, protected_attribute, *(exclude or [])}
    if features is None:
        chosen = [c for c in df.columns if c not in leave]
    else:
        chosen = []
        for c in features:
            if c == protected_attribute:
                skipped.append(
                    {
                        "column": str(c),
                        "reason": "the protected attribute is never a model feature here",
                    }
                )
            elif c == label:
                skipped.append({"column": str(c), "reason": "the label is not a feature"})
            elif c not in df.columns:
                skipped.append({"column": str(c), "reason": "not in the data"})
            else:
                chosen.append(c)
    usable: List[str] = []
    for c in chosen:
        col = df[c]
        if col.notna().sum() == 0:
            skipped.append({"column": str(c), "reason": "every value is missing"})
        elif col.nunique(dropna=True) < 2:
            skipped.append({"column": str(c), "reason": "a single value carries no information"})
        else:
            usable.append(str(c))
    if not usable:
        return {"refusal": "no usable feature column is left to train a model on"}
    keep = ~np.isnan(coded) & df[protected_attribute].notna().to_numpy()
    frame = df.loc[keep, usable].reset_index(drop=True)
    y = coded[keep].astype(int)
    g = df.loc[keep, protected_attribute].astype(str).to_numpy()
    return {
        "X": frame,
        "y": y,
        "g": g,
        "favourable_value": getattr(fav, "item", lambda: fav)(),
        "direction_basis": basis,
        "features_used": usable,
        "features_skipped": skipped,
        "n_rows": int(len(df)),
        "n_rows_used": int(keep.sum()),
        "n_rows_dropped": int(len(df) - keep.sum()),
    }


def _wrap(estimator: Any, frame: pd.DataFrame) -> Any:
    """A bare estimator inside imputation, scaling and one-hot coding."""
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    est = clone(estimator)
    if isinstance(est, Pipeline):
        return est
    numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    categorical = [c for c in frame.columns if c not in numeric]
    parts = []
    if numeric:
        parts.append(
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric)
        )
    if categorical:
        parts.append(
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                categorical,
            )
        )
    return Pipeline([("prep", ColumnTransformer(parts)), ("model", est)])


def _as_object(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.copy()
    for c in x.columns:
        if not pd.api.types.is_numeric_dtype(x[c]):
            x[c] = x[c].astype("string").astype(object).where(x[c].notna(), np.nan)
    return x


def _make_learner(estimator: Any = None, train: Optional[Callable[..., Any]] = None) -> Learner:
    """One fitting function for an estimator or a training callable.

    ``train(X, y, seed=..., params=...)`` must return an object with
    ``predict(X)`` or a callable ``X -> decisions``; decisions are read as 1 for
    the favourable label (the label is coded that way before fitting).
    """
    if train is not None:

        def fit_callable(
            X: pd.DataFrame, y: np.ndarray, seed: int, params: Dict[str, Any], columns: List[str]
        ) -> Callable[[pd.DataFrame], np.ndarray]:
            model = train(X[columns], y, seed=seed, params=dict(params))
            pred = model.predict if hasattr(model, "predict") else model

            def predict(Z: pd.DataFrame) -> np.ndarray:
                return np.asarray(pred(Z[columns])).astype(float).ravel()

            return predict

        return fit_callable

    def fit_estimator(
        X: pd.DataFrame, y: np.ndarray, seed: int, params: Dict[str, Any], columns: List[str]
    ) -> Callable[[pd.DataFrame], np.ndarray]:
        frame = _as_object(X[columns])
        model = _wrap(estimator, frame)
        names = model.get_params(deep=True)
        settings: Dict[str, Any] = {}
        for k, v in params.items():
            key = k if k in names else f"model__{k}"
            settings[key] = v
        for key in ("random_state", "model__random_state"):
            if key in names:
                settings.setdefault(key, int(seed))
        model.set_params(**settings)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(frame, y)

        def predict(Z: pd.DataFrame) -> np.ndarray:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return np.asarray(model.predict(_as_object(Z[columns]))).astype(float).ravel()

        return predict

    return fit_estimator


def _grid(param_grid: Optional[Mapping[str, Sequence[Any]]]) -> List[Dict[str, Any]]:
    """Every combination of a small declared grid; ``[{}]`` when none is given."""
    if not param_grid:
        return [{}]
    keys = sorted(param_grid)
    return [dict(zip(keys, vals)) for vals in product(*(list(param_grid[k]) for k in keys))]


def _stratified_split(
    strata: np.ndarray, fractions: Sequence[float], seed: int
) -> List[np.ndarray]:
    """Row indices split by stratum into parts of the given fractions (sum 1)."""
    rng = np.random.default_rng(seed)
    parts: List[List[int]] = [[] for _ in fractions]
    cuts = np.cumsum(fractions)[:-1]
    for s in sorted(pd.unique(strata), key=str):
        idx = np.flatnonzero(strata == s)
        rng.shuffle(idx)
        bounds = [int(round(c * len(idx))) for c in cuts]
        for i, chunk in enumerate(np.split(idx, bounds)):
            parts[i].extend(chunk.tolist())
    return [np.sort(np.asarray(p, dtype=int)) for p in parts]


def _bootstrap_indices(strata: np.ndarray, n_bootstrap: int, seed: int) -> List[np.ndarray]:
    """Stratified bootstrap draws of row positions (every stratum keeps its size)."""
    rng = np.random.default_rng(seed)
    pools = [np.flatnonzero(strata == s) for s in sorted(pd.unique(strata), key=str)]
    out = []
    for _ in range(int(n_bootstrap)):
        out.append(np.concatenate([p[rng.integers(0, len(p), len(p))] for p in pools if len(p)]))
    return out
