"""
evaluate.py — Evaluation utilities for the traffic demand model.

Provides scoring helpers that mirror the competition metric so that
local validation results are directly comparable to the leaderboard.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------


def competition_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return the Flipkart Grid competition score: ``max(0, 100 * R²)``.

    Parameters
    ----------
    y_true:
        Ground-truth demand values.
    y_pred:
        Predicted demand values (should already be clipped to ``[0, 1]``).
    """
    r2 = r2_score(y_true, y_pred)
    return float(max(0.0, 100.0 * r2))


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    prefix: str = "",
) -> dict[str, float]:
    """Compute a comprehensive set of regression metrics.

    Parameters
    ----------
    y_true:
        Ground-truth demand values.
    y_pred:
        Predicted demand values.
    prefix:
        Optional string prepended to every metric key (e.g. ``"val_"``).

    Returns
    -------
    dict
        Keys: ``r2``, ``score``, ``mae``, ``rmse``, ``max_error``.
    """
    r2 = float(r2_score(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    max_err = float(np.max(np.abs(y_true - y_pred)))

    metrics = {
        "r2": r2,
        "score": max(0.0, 100.0 * r2),
        "mae": mae,
        "rmse": rmse,
        "max_error": max_err,
    }
    if prefix:
        metrics = {f"{prefix}{k}": v for k, v in metrics.items()}
    return metrics


# ---------------------------------------------------------------------------
# Prediction utilities
# ---------------------------------------------------------------------------


def clip_predictions(
    pred: np.ndarray,
    low: float = 0.0,
    high: float = 1.0,
) -> np.ndarray:
    """Clip predictions to ``[low, high]``.

    The competition target is always in ``[0, 1]``, so clipping prevents
    out-of-range predictions from hurting the R² score.
    """
    return np.clip(pred, low, high)


# ---------------------------------------------------------------------------
# Logging / persistence
# ---------------------------------------------------------------------------


def print_metrics(metrics: dict[str, float], title: str = "Metrics") -> None:
    """Pretty-print a metrics dict to stdout."""
    width = max(len(k) for k in metrics) + 2
    print(f"\n{'─' * (width + 12)}")
    print(f"  {title}")
    print(f"{'─' * (width + 12)}")
    for k, v in metrics.items():
        print(f"  {k:<{width}} {v:.6f}")
    print(f"{'─' * (width + 12)}\n")


def save_metrics(
    metrics: dict[str, float],
    path: Path | str = "artifacts/metrics.json",
) -> None:
    """Write *metrics* to a JSON file, creating parent dirs as needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved metrics → {out_path}")
