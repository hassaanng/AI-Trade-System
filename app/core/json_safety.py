"""
Shared utilities for making pandas/numpy values safe to store in JSON
database columns.

Why this exists: numpy.float64 subclasses Python's built-in float, so
isinstance(val, float) correctly catches it — but numpy.int64 does NOT
subclass Python's built-in int. A naive `isinstance(val, (int, float))`
check (used to decide whether to convert a value before JSON-encoding it)
silently lets numpy.int64 values through untouched, and they crash
json.dumps with "Object of type int64 is not JSON serializable" the moment
that value ends up in a dict bound for a JSON database column.

This bit twice during this project's own development — once in the regime
detector's raw_features dict, once in the signal engine's indicator_snapshot
dict — both only surfacing once real market data (not synthetic test
fixtures) produced a column whose dtype was int64 instead of float64. Any
new code building a dict destined for a JSON/JSONB column should route
every value through to_json_safe() rather than re-deriving this logic.
"""
from typing import Any
import numpy as np
import pandas as pd


def to_json_safe(val: Any) -> Any:
    """
    Converts a single value read from a pandas row/Series into something
    Python's json module can actually serialize:
    - Any numpy scalar (np.generic covers int64, float64, bool_, etc.,
      regardless of whether it happens to subclass a Python builtin) is
      converted via .item() to its plain Python equivalent.
    - NaN becomes None (NaN is not valid JSON; None is).
    - Everything else passes through unchanged.
    """
    if val is None:
        return None
    if isinstance(val, np.generic):
        val = val.item()
    if isinstance(val, float) and pd.isna(val):
        return None
    return val


def dict_to_json_safe(d: dict) -> dict:
    """Applies to_json_safe() to every value in a flat dict. For nested
    dicts/lists, callers should apply to_json_safe() at the point where
    values are actually pulled from pandas, since this helper doesn't
    recurse — keeping it simple and predictable rather than guessing at
    arbitrary nesting."""
    return {k: to_json_safe(v) for k, v in d.items()}
