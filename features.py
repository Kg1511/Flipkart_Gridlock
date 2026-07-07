"""
features.py — Feature engineering for traffic demand prediction.

This module centralises all feature construction so that both the CLI
runner and the notebook share identical transformations.
"""
from __future__ import annotations

import math
from typing import List

import numpy as np
import pandas as pd

try:
    import pygeohash as pgh
except Exception:  # pragma: no cover
    pgh = None

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PEAK_HOURS: frozenset[int] = frozenset({7, 8, 9, 17, 18, 19})

NUMERIC_FEATURES: List[str] = [
    "day",
    "NumberofLanes",
    "Temperature",
    "hour",
    "minute",
    "time_of_day",
    "sin_time_of_day",
    "cos_time_of_day",
    "geo_lat",
    "geo_lon",
    "day_of_week",
    "is_peak_hour",
]

CATEGORICAL_FEATURES: List[str] = [
    "geohash",
    "geohash_2",
    "geohash_3",
    "geohash_4",
    "RoadType",
    "LargeVehicles",
    "Landmarks",
    "Weather",
]


# ---------------------------------------------------------------------------
# Timestamp parsing
# ---------------------------------------------------------------------------


def parse_timestamp_hm(value: object) -> tuple[int, int]:
    """Parse a timestamp string formatted as ``'H:M'`` into ``(hour, minute)``.

    Returns ``(0, 0)`` for ``None`` or ``NaN`` values instead of raising.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0, 0
    s = str(value).strip()
    if s == "":
        return 0, 0
    parts = s.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid timestamp format: {value!r}")
    hour = int(parts[0])
    minute = int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Out-of-range timestamp: {value!r}")
    return hour, minute


# ---------------------------------------------------------------------------
# Individual feature builders
# ---------------------------------------------------------------------------


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive time-based features from the ``timestamp`` column.

    New columns added:
    - ``hour``, ``minute``  — raw components
    - ``time_of_day``       — total minutes since midnight
    - ``sin_time_of_day``, ``cos_time_of_day`` — cyclic encoding
    - ``is_peak_hour``      — 1 during morning/evening rush hours
    """
    out = df.copy()
    hm = out["timestamp"].map(parse_timestamp_hm)
    out["hour"] = [h for h, _m in hm]
    out["minute"] = [m for _h, m in hm]
    out["time_of_day"] = out["hour"] * 60 + out["minute"]

    angle = 2.0 * np.pi * (out["time_of_day"] / 1440.0)
    out["sin_time_of_day"] = np.sin(angle)
    out["cos_time_of_day"] = np.cos(angle)

    # Peak hour flag (binary) — rush hours drive distinct demand patterns
    out["is_peak_hour"] = out["hour"].isin(PEAK_HOURS).astype(int)

    return out


def add_day_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive day-level features from the ``day`` column.

    New columns added:
    - ``day_of_week`` — proxy for weekday vs weekend (``day % 7``)
    """
    out = df.copy()
    out["day_of_week"] = out["day"] % 7
    return out


def add_geo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive spatial features from the ``geohash`` column.

    New columns added:
    - ``geohash_2``, ``geohash_3``, ``geohash_4`` — prefix-level clusters
    - ``geo_lat``, ``geo_lon``                     — decoded center coordinates
    """
    out = df.copy()
    geo = out["geohash"].astype(str)
    out["geohash_2"] = geo.str.slice(0, 2)
    out["geohash_3"] = geo.str.slice(0, 3)
    out["geohash_4"] = geo.str.slice(0, 4)

    # Decode geohash → approximate lat/lon using a lookup cache
    unique_geo = geo.unique().tolist()
    cache: dict[str, tuple[float, float]] = {}
    if pgh is not None:
        for g in unique_geo:
            try:
                lat, lon, _lat_err, _lon_err = pgh.decode_exactly(g)
                cache[g] = (float(lat), float(lon))
            except Exception:
                cache[g] = (np.nan, np.nan)
    else:
        for g in unique_geo:
            cache[g] = (np.nan, np.nan)

    coords = geo.map(cache)
    out["geo_lat"] = [lat for lat, _lon in coords]
    out["geo_lon"] = [lon for _lat, lon in coords]
    return out


# ---------------------------------------------------------------------------
# Composite entry point
# ---------------------------------------------------------------------------


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the full feature engineering pipeline to *df*.

    Applies in order:
    1. :func:`add_time_features`
    2. :func:`add_day_features`
    3. :func:`add_geo_features`
    """
    return add_geo_features(add_day_features(add_time_features(df)))
