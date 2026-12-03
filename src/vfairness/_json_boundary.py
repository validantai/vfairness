"""The one rule for a number at a ``to_dict`` boundary: unmeasured is written as null.

FU-06, 2026-11-30. A result object keeps NaN for a number nobody could measure,
because its in-process readers test it with ``math.isfinite`` and NaN is what a
DataFrame holds. Its ``to_dict`` is the JSON boundary, and there NaN is wrong
twice: ``json.dumps`` writes the bare token ``NaN``, which is not JSON (a strict
parser and a browser's ``JSON.parse`` refuse the WHOLE document), and with
``allow_nan=False`` it refuses to write at all. So the one result that had
something to say, that a number could not be measured, was the one a consumer
could not read, and the cheapest local repair for whoever hit it was a ``0.0``.

Measured before this module, a census of every result class under
``src/vfairness`` built with its numbers unmeasured: 111 of 145 to_dicts wrote a
bare NaN somewhere. Several modules had grown a private copy of this rule for
one class each (``_strict_json`` in cicd.validator, ``_null_for_unmeasured`` in
calibration.analyzer, ``_json_safe`` in llm._base); this is the shared one, kept
outside any subpackage so a core module can import it without pulling in
``vfairness.llm``.

THE RULE (decided 2026-11-29): the KEY STAYS and holds ``None``, so "not
measured" is still distinguishable from a measured number and from an absent
field. A finite number is never altered, and nothing becomes ``0``, ``False`` or
``""``. The object itself is not touched: this returns a new structure.
"""

from __future__ import annotations

import datetime
import decimal
import enum
import fractions
import functools
import json
import typing
import uuid
from typing import Any, Callable, Dict, List, TypeVar

import numpy as np
import pandas as pd

_F = TypeVar("_F", bound=Callable[..., Any])


def _null_for_json(value: Any) -> Any:
    """Recursively replace every unmeasured number with ``None``, keys kept.

    Non-finite floats (NaN and both infinities, numpy or Python, 32 or 64 bit)
    and the pandas absence sentinels (``pd.NA``, ``pd.NaT``, ``np.ma.masked``)
    become ``None``. Numpy scalars become their plain Python equivalent, an
    ``np.bool_`` FIRST so a recorded yes/no never turns into a 1.0. An array
    becomes a list; a tuple stays a tuple and a list a list, so the shape an
    in-process reader compares against does not change. A string is never
    absent here: ``'nan'`` and ``'None'`` are things a caller may mean.

    The pandas containers and the other types leave as what JSON can hold, BY
    THESE RULES (G2-R3 re-audit, 2026-12-01, where noted):

    * a Series KEEPS ITS LABELS: a mapping of label to value, keys written by
      :func:`_json_key`. Only a Series on the default 0..n-1 index, whose
      position is its label, leaves as a list. A Series whose labels repeat
      leaves as ``[{"index": label, "value": value}, ...]``, so no row is
      merged into another. G2-R3: ``df.groupby(g).y.mean()`` in an alert's
      metadata left as ``[0.2, 0.9]``, the group names that give the numbers
      their meaning gone;
    * a DataFrame leaves as row records; one whose index is not the default
      0..n-1 carries it in each record under the index's name, or ``"index"``
      (``"level_<i>"`` per level of an unnamed MultiIndex level), so an indexed
      frame no longer loses its row labels;
    * an Index leaves as the list of its labels;
    * a Timestamp, datetime, date or datetime64 as ISO 8601 text, and a
      timedelta, ``pd.Timedelta`` or ``np.timedelta64`` as ISO 8601 duration
      text (``'P0DT0H1M30S'``), never as the integer count of nanoseconds an
      ``np.timedelta64`` also is (G2-R3: it raised TypeError);
    * a finite Decimal as the nearest float, which is what any JSON reader makes
      of a number; one beyond the float range as its exact text (G2-R3);
    * a ``pd.Interval`` as ``{"left", "right", "closed"}`` and a ``pd.Period``
      as its text; an Enum as its value; a UUID as its text; a Fraction as a
      float (G2-R3).

    Dict keys are written by :func:`_json_key`; when two keys would be written
    as one JSON text (two NaN codes, ``1`` and ``"1"``), every key after the
    first is suffixed ``" (2)"``, ``" (3)"``... so nothing is dropped in silence.
    G2-R2, 2026-12-01: ``DriftAlert.to_dict`` with a ``pd.Series``, a
    ``pd.Timestamp`` or an ``np.int64`` key in its metadata made ``json.dumps``
    raise TypeError, so the alert could not be written at all.
    """
    if isinstance(value, dict):
        return _null_for_json_mapping(value.items())
    if isinstance(value, pd.DataFrame):
        return _frame_records(value)
    if isinstance(value, pd.Series):
        return _series_json(value)
    if isinstance(value, pd.Index):
        return [_null_for_json(v) for v in value.tolist()]
    if isinstance(value, np.ndarray):
        # ``np.ma.masked`` is an ndarray subclass whose tolist() is None, so it
        # leaves through here as None rather than as the string '--'.
        listed = value.tolist()
        if not isinstance(listed, list):
            return _null_for_json(listed)
        return [_null_for_json(v) for v in listed]
    if isinstance(value, tuple):
        return tuple(_null_for_json(v) for v in value)
    if isinstance(value, (list, set, frozenset)):
        return [_null_for_json(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        # ``np.float32`` does not subclass ``float``, so it is named beside it;
        # without it a 32 bit NaN reaches the encoder untouched.
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.timedelta64):
        # Before np.integer: an np.timedelta64 IS an np.signedinteger, and
        # int() of it raised (G2-R3).
        return None if np.isnat(value) else pd.Timedelta(value).isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, enum.Enum):
        return _null_for_json(value.value)
    if value is None or isinstance(value, (str, bytes, int)):
        return value
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.datetime64) and np.isnat(value):
        return None
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        # pd.Timestamp is a datetime, so it leaves here too.
        return value.isoformat()
    if isinstance(value, datetime.timedelta):
        # pd.Timedelta is a timedelta, so it leaves here too.
        return pd.Timedelta(value).isoformat()
    if isinstance(value, decimal.Decimal):
        if not value.is_finite():
            return None
        as_float = float(value)
        return as_float if np.isfinite(as_float) else str(value)
    if isinstance(value, fractions.Fraction):
        return _null_for_json(float(value))
    if isinstance(value, pd.Interval):
        return {
            "left": _null_for_json(value.left),
            "right": _null_for_json(value.right),
            "closed": value.closed,
        }
    if isinstance(value, (pd.Period, uuid.UUID)):
        return str(value)
    return value


def _null_for_json_mapping(items: Any) -> Dict[Any, Any]:
    """A mapping's items as a dict JSON can write, no two keys written as one text."""
    out: Dict[Any, Any] = {}
    seen: Dict[str, int] = {}
    for k, v in items:
        key = _json_key(k)
        text = _key_text(key)
        if text in seen:
            seen[text] += 1
            key = f"{text} ({seen[text]})"
            while _key_text(key) in seen:
                seen[text] += 1
                key = f"{text} ({seen[text]})"
            seen[_key_text(key)] = 1
        else:
            seen[text] = 1
        out[key] = _null_for_json(v)
    return out


def _key_text(key: Any) -> str:
    """The text ``json.dumps`` writes for a key it accepts."""
    if key is None or isinstance(key, bool):
        return json.dumps(key)
    if isinstance(key, float):
        return float.__repr__(key)
    return str(key)


def _is_default_index(index: pd.Index) -> bool:
    """True for the 0..n-1 index pandas gives a container nobody labelled."""
    return isinstance(index, pd.RangeIndex) and index.start == 0 and index.step == 1


def _series_json(series: pd.Series) -> Any:
    """A Series with its labels: see :func:`_null_for_json`."""
    if _is_default_index(series.index):
        return [_null_for_json(v) for v in series.tolist()]
    if not series.index.is_unique:
        return [
            {"index": _null_for_json(k), "value": _null_for_json(v)}
            for k, v in zip(series.index.tolist(), series.tolist())
        ]
    return _null_for_json_mapping(zip(series.index.tolist(), series.tolist()))


def _frame_records(frame: pd.DataFrame) -> List[Any]:
    """A DataFrame as row records, its index kept as a field when it labels the rows."""
    records = [
        _null_for_json_mapping(zip(frame.columns.tolist(), row))
        for row in frame.itertuples(index=False, name=None)
    ]
    if _is_default_index(frame.index):
        return records
    index = frame.index
    names = list(index.names)
    if isinstance(index, pd.MultiIndex):
        fields = [n if n is not None else f"level_{i}" for i, n in enumerate(names)]
        labels = [list(t) for t in index.tolist()]
    else:
        fields = [names[0] if names[0] is not None else "index"]
        labels = [[v] for v in index.tolist()]
    taken = {_key_text(_json_key(c)) for c in frame.columns.tolist()}
    fields = [f if _key_text(_json_key(f)) not in taken else f"index:{f}" for f in fields]
    return [
        {**{_json_key(f): _null_for_json(v) for f, v in zip(fields, lab)}, **rec}
        for lab, rec in zip(labels, records)
    ]


def _json_key(key: Any) -> Any:
    """A dict key as JSON can write it, the same key in-process where it already was.

    ``json.dumps`` takes str, int, float, bool and None as keys. A numpy scalar key
    becomes its plain Python value, so ``np.int64(1)`` is written ``"1"`` and still
    looks up as ``1`` in process; a time key becomes ISO text. A key that is no
    finite number after that (a NaN group code) is written as its text, because a
    key names something and null would merge it with a None key.

    G2-R3, 2026-12-01: a tuple key (an intersectional cell, a MultiIndex label)
    is written as the JSON text of its parts in order, ``'["f", "black"]'``, and
    a frozenset key as that of its parts sorted by their text; a Decimal,
    Interval, Timedelta, Period or any other key json.dumps refuses is written as
    its text (a timedelta as ISO 8601 duration text). Each raised TypeError before.
    """
    if isinstance(key, np.timedelta64):
        return "NaT" if np.isnat(key) else pd.Timedelta(key).isoformat()
    if isinstance(key, np.generic) and not isinstance(key, str):
        key = key.item()
    if isinstance(key, (datetime.datetime, datetime.date, datetime.time)):
        return key.isoformat()
    if isinstance(key, datetime.timedelta):
        return pd.Timedelta(key).isoformat()
    if isinstance(key, float) and not np.isfinite(key):
        return str(key)
    if isinstance(key, tuple):
        return json.dumps([_json_part(k) for k in key], allow_nan=False)
    if isinstance(key, frozenset):
        return json.dumps(sorted((_json_part(k) for k in key), key=str), allow_nan=False)
    if key is None or isinstance(key, (str, int, float, bool)):
        return key
    if isinstance(key, enum.Enum):
        return _json_key(key.value)
    return str(key)


def _json_part(part: Any) -> Any:
    """One part of a tuple or frozenset key, as a JSON value."""
    key = _json_key(part)
    if isinstance(key, float) and not np.isfinite(key):
        return str(key)
    return key


def _json_boundary(method: _F) -> _F:
    """Decorate a ``to_dict`` so what it returns passes through :func:`_null_for_json`.

    A decorator rather than an edit of every return statement, so the rule is
    one visible line on each boundary and a method's own body (which still
    builds the dict from the NaN-holding object) is left as it was. The
    wrapped function keeps its name, qualified name and docstring.
    """

    @functools.wraps(method)
    def boundary(*args: Any, **kwargs: Any) -> Any:
        return _null_for_json(method(*args, **kwargs))

    return typing.cast(_F, boundary)
