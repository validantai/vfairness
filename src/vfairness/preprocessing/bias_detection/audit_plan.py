"""An audit plan declared before the data is read, and the run manifest (G-56).

A bias audit is only comparable with another, and only replayable, when the
choices that decide its findings were fixed beforehand and are recorded with
the result: which modules ran, at which significance level, under which
correction, from which minimum group size, against which reference groups and
favourable outcomes. :class:`AuditPlan` is that declaration. Passed as
``BiasDetector(config=AuditPlan(...))`` it is what the audit runs under, and
``full_audit`` echoes it, with its fingerprint, in the report's run manifest.

The manifest (``BiasAuditReport.metadata["run_manifest"]``) also carries the
library and method versions, a UTC timestamp, a SHA-256 of the input frame,
the seed, every threshold each module actually used, the benchmark source per
attribute and a content digest. The digest leaves the clock out, as
``xai.storage.audit_artifact.build_audit_artifact_bundle`` does, so the same
frame under the same plan and library gives the same digest on a rerun.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, fields
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from ...exceptions import ConfigurationError

#: The modules an audit plan can name, in report order. Kept equal to
#: ``detector.AUDIT_MODULES`` (pinned by a test); defined here so this module
#: does not import the detector.
PLAN_MODULES: Tuple[str, ...] = ("historical", "representation", "disparities", "proxies")

_CORRECTIONS = ("fdr_bh", "fdr", "benjamini_hochberg", "bonferroni", "none")
_SCOPES = ("module", "audit")


def _is_number(value: Any) -> bool:
    """A real number, Python or numpy; a bool is a switch, not a number."""
    return not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, float, np.integer, np.floating)
    )


def _plain(value: Any) -> Any:
    """A JSON-ready copy: tuples become lists, mapping keys become text.

    A non-finite float is written as null (G2 audit, 2026-12-01): a NaN the plan
    holds in ``favourable_values`` or ``label`` reached ``to_dict`` as a bare NaN,
    which strict JSON refuses. The plan object keeps the NaN.
    """
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _canonical_json(value: Any) -> str:
    """The canonical text a digest is taken over: sorted keys, no spaces."""
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), default=str)


def _frame_sha256(df: pd.DataFrame) -> str:
    """SHA-256 of a frame's content, stable across runs and processes.

    Covers the column names in order, each column's dtype, the index and every
    value, through ``pandas.util.hash_pandas_object`` (a keyed hash with a
    fixed key, so it does not change between processes as ``hash()`` does).
    Row order is part of the content: the audit's resampling depends on it.
    """
    h = hashlib.sha256()
    h.update(_canonical_json([str(c) for c in df.columns]).encode("utf-8"))
    h.update(_canonical_json([str(t) for t in df.dtypes]).encode("utf-8"))
    h.update(pd.util.hash_pandas_object(df.index, index=False).to_numpy().tobytes())
    for col in df.columns:
        values = pd.util.hash_pandas_object(df[col], index=False).to_numpy()
        h.update(values.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class AuditPlan:
    """The choices a bias audit runs under, declared before it runs (G-56).

    Pass it as ``BiasDetector(df, attrs, config=AuditPlan(...))``. Every field
    is forwarded by ``full_audit``; the report's run manifest echoes the plan
    and its :meth:`fingerprint`, so two reports can be checked to have run
    under the same plan. A value this plan does not set takes the detector's
    default, and that default is recorded in the manifest's plan too.

    Attributes:
        protected_attributes: The attributes the plan covers. When set, the
            detector refuses a different list (ConfigurationError), so a run
            cannot quietly cover other groups than were planned.
        modules: Which of the four modules run (default all four).
        intersections: Whether the intersections of the attributes are tested.
        include_quality_analysis: Whether missing-rate disparities are tested.
        alpha: The per-test significance level.
        correction: 'fdr_bh', 'bonferroni' or 'none'.
        correction_scope: 'module' (each module one family) or 'audit' (one
            Benjamini-Hochberg family over every test of the audit).
        min_group_size: The smallest group a comparison is read from.
        proxy_threshold: The association a proxy must reach.
        minimum_detectable_effect: The smallest rate difference the plan needs
            to be able to detect. Each comparison's own minimum detectable
            effect is reported against it.
        power: The power the minimum detectable effects are computed at.
        reference_groups: Per attribute, the group differences are taken
            against.
        favourable_values: Per outcome column, the favourable label.
        higher_is_favourable: Per continuous column, whether higher is better.
        use_default_benchmarks: Grade representation against the built-in US
            Census 2020 table where no benchmark is given.
        min_benchmark_coverage: Share of rows that must map onto a benchmark.
        seed: The seed of every resample and permutation in the audit.
        label: A free name for the plan (for example "credit plan v3").
    """

    protected_attributes: Optional[Tuple[str, ...]] = None
    modules: Tuple[str, ...] = PLAN_MODULES
    intersections: bool = True
    include_quality_analysis: bool = True
    alpha: float = 0.05
    correction: str = "fdr_bh"
    correction_scope: str = "module"
    min_group_size: int = 30
    proxy_threshold: float = 0.3
    minimum_detectable_effect: Optional[float] = None
    power: float = 0.8
    reference_groups: Optional[Dict[str, Any]] = field(default=None)
    favourable_values: Optional[Dict[str, Any]] = field(default=None)
    higher_is_favourable: Optional[Dict[str, bool]] = field(default=None)
    use_default_benchmarks: bool = False
    min_benchmark_coverage: Optional[float] = None
    seed: int = 0
    label: Optional[str] = None

    def __post_init__(self) -> None:
        def _set(name: str, value: Any) -> None:
            object.__setattr__(self, name, value)

        if self.protected_attributes is not None:
            _set("protected_attributes", tuple(str(a) for a in self.protected_attributes))
        mods = tuple(str(m) for m in self.modules)
        unknown = [m for m in mods if m not in PLAN_MODULES]
        if unknown or not mods:
            raise ConfigurationError(
                f"AuditPlan: modules={self.modules!r} must be a non-empty selection of "
                f"{PLAN_MODULES}"
            )
        _set("modules", tuple(m for m in PLAN_MODULES if m in mods))
        # The switches are booleans, not truthy values (P2 audit, 2026-11-29):
        # use_default_benchmarks="false" was accepted and the detector read
        # bool("false") as True, grading representation against the built-in
        # US Census table nobody chose; intersections="false" and
        # include_quality_analysis="no" were read as on the same way.
        for name in ("intersections", "include_quality_analysis", "use_default_benchmarks"):
            v = getattr(self, name)
            if not isinstance(v, (bool, np.bool_)):
                raise ConfigurationError(
                    f"AuditPlan: {name}={v!r} ({type(v).__name__}) must be True or False"
                )
            _set(name, bool(v))
        for name in ("alpha", "power"):
            v = getattr(self, name)
            # numpy floats are numbers: np.float32(0.05) was refused.
            if not _is_number(v) or not 0.0 < float(v) < 1.0:
                raise ConfigurationError(
                    f"AuditPlan: {name}={v!r} must lie strictly between 0 and 1"
                )
            _set(name, float(v))
        if str(self.correction) not in _CORRECTIONS:
            raise ConfigurationError(
                f"AuditPlan: correction={self.correction!r} must be one of {_CORRECTIONS}"
            )
        if str(self.correction_scope) not in _SCOPES:
            raise ConfigurationError(
                f"AuditPlan: correction_scope={self.correction_scope!r} must be one of {_SCOPES}"
            )
        mgs = self.min_group_size
        if isinstance(mgs, bool) or not isinstance(mgs, (int, np.integer)) or int(mgs) < 2:
            raise ConfigurationError(
                f"AuditPlan: min_group_size={mgs!r} must be an integer of at least 2"
            )
        _set("min_group_size", int(mgs))
        # numpy numbers are numbers here too (G2 audit, 2026-12-01): the P2-07 fix
        # stopped at alpha and power, so np.float32(0.3) was refused for the three
        # settings below. A NaN fails every range test and is refused.
        pt = self.proxy_threshold
        if not _is_number(pt) or not 0.0 <= float(pt) <= 1.0:
            raise ConfigurationError(f"AuditPlan: proxy_threshold={pt!r} must lie in [0, 1]")
        _set("proxy_threshold", float(pt))
        mde = self.minimum_detectable_effect
        if mde is not None:
            if not _is_number(mde) or not 0.0 < float(mde) <= 1.0:
                raise ConfigurationError(
                    f"AuditPlan: minimum_detectable_effect={mde!r} must be a rate "
                    "difference in (0, 1]"
                )
            _set("minimum_detectable_effect", float(mde))
        cov = self.min_benchmark_coverage
        if cov is not None:
            if not _is_number(cov) or not 0 <= float(cov) <= 1:
                raise ConfigurationError(
                    f"AuditPlan: min_benchmark_coverage={cov!r} must be a share between 0 and 1"
                )
            _set("min_benchmark_coverage", float(cov))
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise ConfigurationError(f"AuditPlan: seed={self.seed!r} must be an integer")
        _set("seed", int(self.seed))
        for name in ("reference_groups", "favourable_values", "higher_is_favourable"):
            v = getattr(self, name)
            if v is not None:
                if not isinstance(v, Mapping):
                    raise ConfigurationError(f"AuditPlan: {name} must be a mapping, got {v!r}")
                _set(name, dict(v))

    def to_dict(self) -> Dict[str, Any]:
        """The plan as plain strict-JSON data, every field present.

        An unset optional field is written as null, never omitted, and so is a
        non-finite number the plan holds (in ``favourable_values`` or ``label``).
        """
        return {f.name: _plain(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AuditPlan":
        """The plan :meth:`to_dict` wrote, read back.

        A key this version does not know raises ConfigurationError: a plan
        carrying a choice the detector cannot honour must not run as though
        it had been honoured.
        """
        known = {f.name for f in fields(cls)}
        extra = sorted(set(data) - known)
        if extra:
            raise ConfigurationError(
                f"AuditPlan.from_dict: unknown key(s) {extra}; this version reads {sorted(known)}"
            )
        kwargs = dict(data)
        for name in ("protected_attributes", "modules"):
            if kwargs.get(name) is not None:
                kwargs[name] = tuple(kwargs[name])
        return cls(**kwargs)

    def fingerprint(self) -> str:
        """SHA-256 of the canonical plan: equal plans, equal fingerprints."""
        return hashlib.sha256(_canonical_json(self.to_dict()).encode("utf-8")).hexdigest()

    def _config(self) -> Dict[str, Any]:
        """The settings in the shape ``BiasDetector`` reads from a config dict."""
        return {
            "alpha": self.alpha,
            "correction": self.correction,
            "correction_scope": self.correction_scope,
            "min_group_size": self.min_group_size,
            "proxy_threshold": self.proxy_threshold,
            "use_default_benchmarks": self.use_default_benchmarks,
            "min_benchmark_coverage": self.min_benchmark_coverage,
        }
