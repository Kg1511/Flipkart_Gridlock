"""
tests/test_features.py — Unit tests for the features module.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from features import (
    PEAK_HOURS,
    add_day_features,
    add_features,
    add_geo_features,
    add_time_features,
    parse_timestamp_hm,
)


# ---------------------------------------------------------------------------
# parse_timestamp_hm
# ---------------------------------------------------------------------------


class TestParseTimestampHm:
    def test_basic_values(self):
        assert parse_timestamp_hm("0:0") == (0, 0)
        assert parse_timestamp_hm("2:15") == (2, 15)
        assert parse_timestamp_hm("23:59") == (23, 59)

    def test_strips_whitespace(self):
        assert parse_timestamp_hm(" 2:15 ") == (2, 15)
        assert parse_timestamp_hm("\t12:30\n") == (12, 30)

    def test_none_returns_zero(self):
        assert parse_timestamp_hm(None) == (0, 0)

    def test_nan_returns_zero(self):
        assert parse_timestamp_hm(float("nan")) == (0, 0)
        assert parse_timestamp_hm(math.nan) == (0, 0)

    def test_empty_string_returns_zero(self):
        assert parse_timestamp_hm("") == (0, 0)
        assert parse_timestamp_hm("   ") == (0, 0)

    def test_invalid_format_raises(self):
        with pytest.raises(ValueError, match="Invalid timestamp format"):
            parse_timestamp_hm("2")
        with pytest.raises(ValueError):
            parse_timestamp_hm("2:15:00")

    def test_out_of_range_raises(self):
        with pytest.raises(ValueError, match="Out-of-range timestamp"):
            parse_timestamp_hm("99:00")
        with pytest.raises(ValueError):
            parse_timestamp_hm("0:60")
        with pytest.raises(ValueError):
            parse_timestamp_hm("24:00")

    def test_midnight_edge(self):
        assert parse_timestamp_hm("0:00") == (0, 0)

    def test_last_minute_of_day(self):
        assert parse_timestamp_hm("23:59") == (23, 59)


# ---------------------------------------------------------------------------
# add_time_features
# ---------------------------------------------------------------------------


class TestAddTimeFeatures:
    def _make_df(self, timestamps):
        return pd.DataFrame({"timestamp": timestamps, "other_col": range(len(timestamps))})

    def test_hour_minute_columns_created(self):
        df = self._make_df(["8:30", "17:00"])
        out = add_time_features(df)
        assert "hour" in out.columns
        assert "minute" in out.columns
        assert out.loc[0, "hour"] == 8
        assert out.loc[0, "minute"] == 30

    def test_time_of_day_formula(self):
        df = self._make_df(["1:30"])
        out = add_time_features(df)
        assert out.loc[0, "time_of_day"] == 1 * 60 + 30

    def test_cyclic_features_range(self):
        df = self._make_df(["0:00", "12:00", "23:59"])
        out = add_time_features(df)
        for col in ("sin_time_of_day", "cos_time_of_day"):
            assert out[col].between(-1.0, 1.0).all(), f"{col} out of [-1, 1]"

    def test_peak_hour_flag(self):
        peak_timestamps = ["7:00", "8:30", "9:00", "17:00", "18:45", "19:00"]
        off_peak = ["10:00", "13:00", "22:00"]
        df = self._make_df(peak_timestamps + off_peak)
        out = add_time_features(df)
        assert out.loc[: len(peak_timestamps) - 1, "is_peak_hour"].eq(1).all()
        assert out.loc[len(peak_timestamps) :, "is_peak_hour"].eq(0).all()

    def test_original_df_not_mutated(self):
        df = self._make_df(["6:00"])
        _ = add_time_features(df)
        assert "hour" not in df.columns, "Input DataFrame was mutated"

    def test_preserves_other_columns(self):
        df = self._make_df(["6:00"])
        out = add_time_features(df)
        assert "other_col" in out.columns


# ---------------------------------------------------------------------------
# add_day_features
# ---------------------------------------------------------------------------


class TestAddDayFeatures:
    def test_day_of_week_mod7(self):
        df = pd.DataFrame({"day": [0, 1, 6, 7, 49]})
        out = add_day_features(df)
        expected = [0 % 7, 1 % 7, 6 % 7, 7 % 7, 49 % 7]
        assert out["day_of_week"].tolist() == expected

    def test_does_not_mutate_input(self):
        df = pd.DataFrame({"day": [5]})
        _ = add_day_features(df)
        assert "day_of_week" not in df.columns


# ---------------------------------------------------------------------------
# add_geo_features
# ---------------------------------------------------------------------------


class TestAddGeoFeatures:
    def _make_df(self, geohashes):
        return pd.DataFrame({"geohash": geohashes})

    def test_prefix_columns_created(self):
        df = self._make_df(["w3gv2f", "w3gv2e"])
        out = add_geo_features(df)
        assert "geohash_2" in out.columns
        assert "geohash_3" in out.columns
        assert "geohash_4" in out.columns

    def test_prefix_lengths(self):
        df = self._make_df(["w3gv2f"])
        out = add_geo_features(df)
        assert out.loc[0, "geohash_2"] == "w3"
        assert out.loc[0, "geohash_3"] == "w3g"
        assert out.loc[0, "geohash_4"] == "w3gv"

    def test_lat_lon_columns_present(self):
        df = self._make_df(["w3gv2f"])
        out = add_geo_features(df)
        assert "geo_lat" in out.columns
        assert "geo_lon" in out.columns

    def test_does_not_mutate_input(self):
        df = self._make_df(["w3gv2f"])
        _ = add_geo_features(df)
        assert "geohash_2" not in df.columns


# ---------------------------------------------------------------------------
# add_features (integration)
# ---------------------------------------------------------------------------


class TestAddFeatures:
    def _make_minimal_df(self):
        return pd.DataFrame(
            {
                "timestamp": ["8:00", "17:30", "0:00"],
                "day": [1, 7, 49],
                "geohash": ["w3gv2f", "w3gv2e", "w3gv2d"],
                "NumberofLanes": [2, 3, 4],
                "Temperature": [30.0, 25.0, None],
                "RoadType": ["Highway", "Street", None],
                "LargeVehicles": ["Yes", "No", "Yes"],
                "Landmarks": ["Mall", None, "School"],
                "Weather": ["Clear", "Rain", "Clear"],
                "demand": [0.3, 0.8, 0.1],
            }
        )

    def test_all_expected_columns_present(self):
        from features import NUMERIC_FEATURES, CATEGORICAL_FEATURES

        df = self._make_minimal_df()
        out = add_features(df)
        for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
            assert col in out.columns, f"Missing feature column: {col!r}"

    def test_row_count_preserved(self):
        df = self._make_minimal_df()
        out = add_features(df)
        assert len(out) == len(df)

    def test_original_columns_preserved(self):
        df = self._make_minimal_df()
        out = add_features(df)
        for col in df.columns:
            assert col in out.columns
