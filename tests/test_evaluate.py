"""
tests/test_evaluate.py — Unit tests for the evaluate module.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from evaluate import (
    clip_predictions,
    competition_score,
    evaluate,
    save_metrics,
)


# ---------------------------------------------------------------------------
# clip_predictions
# ---------------------------------------------------------------------------


class TestClipPredictions:
    def test_values_within_range_unchanged(self):
        arr = np.array([0.0, 0.5, 1.0])
        result = clip_predictions(arr)
        np.testing.assert_array_equal(result, arr)

    def test_values_below_zero_clipped(self):
        arr = np.array([-0.5, -1.0, -100.0])
        result = clip_predictions(arr)
        np.testing.assert_array_equal(result, np.zeros(3))

    def test_values_above_one_clipped(self):
        arr = np.array([1.5, 2.0, 100.0])
        result = clip_predictions(arr)
        np.testing.assert_array_equal(result, np.ones(3))

    def test_custom_bounds(self):
        arr = np.array([-5.0, 3.0, 15.0])
        result = clip_predictions(arr, low=0.0, high=10.0)
        expected = np.array([0.0, 3.0, 10.0])
        np.testing.assert_array_equal(result, expected)

    def test_returns_ndarray(self):
        arr = np.array([0.5])
        assert isinstance(clip_predictions(arr), np.ndarray)


# ---------------------------------------------------------------------------
# competition_score
# ---------------------------------------------------------------------------


class TestCompetitionScore:
    def test_perfect_prediction_gives_100(self):
        y = np.array([0.1, 0.5, 0.9])
        score = competition_score(y, y)
        assert math.isclose(score, 100.0, rel_tol=1e-6)

    def test_negative_r2_clamped_to_zero(self):
        y_true = np.array([0.1, 0.5, 0.9])
        # Predict the inverse — terrible predictions
        y_pred = np.array([0.9, 0.5, 0.1])
        score = competition_score(y_true, y_pred)
        # R² could be negative; score should be clipped to 0
        assert score >= 0.0

    def test_score_is_float(self):
        y = np.array([0.2, 0.4, 0.6])
        assert isinstance(competition_score(y, y), float)


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------


class TestEvaluate:
    def setup_method(self):
        self.y_true = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        self.y_pred = np.array([0.12, 0.28, 0.52, 0.68, 0.88])

    def test_returns_expected_keys(self):
        result = evaluate(self.y_true, self.y_pred)
        for key in ("r2", "score", "mae", "rmse", "max_error"):
            assert key in result, f"Missing key: {key!r}"

    def test_prefix_applied_to_keys(self):
        result = evaluate(self.y_true, self.y_pred, prefix="val_")
        for key in ("val_r2", "val_score", "val_mae", "val_rmse", "val_max_error"):
            assert key in result

    def test_perfect_predictions(self):
        result = evaluate(self.y_true, self.y_true)
        assert math.isclose(result["r2"], 1.0, rel_tol=1e-6)
        assert math.isclose(result["mae"], 0.0, abs_tol=1e-9)

    def test_score_is_nonnegative(self):
        result = evaluate(self.y_true, self.y_pred)
        assert result["score"] >= 0.0

    def test_rmse_non_negative(self):
        result = evaluate(self.y_true, self.y_pred)
        assert result["rmse"] >= 0.0


# ---------------------------------------------------------------------------
# save_metrics
# ---------------------------------------------------------------------------


class TestSaveMetrics:
    def test_writes_json(self, tmp_path):
        metrics = {"r2": 0.73, "score": 73.0}
        out = tmp_path / "metrics.json"
        save_metrics(metrics, path=out)
        assert out.exists()
        loaded = json.loads(out.read_text(encoding="utf-8"))
        assert loaded == metrics

    def test_creates_parent_dirs(self, tmp_path):
        metrics = {"r2": 0.5}
        deep_path = tmp_path / "a" / "b" / "c" / "metrics.json"
        save_metrics(metrics, path=deep_path)
        assert deep_path.exists()
