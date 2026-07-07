"""
model_config.py — Hyperparameter configuration for the traffic demand model.

Centralises all tuneable knobs so that the CLI, notebook, and any future
grid-search script share a single source of truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
from pathlib import Path


@dataclass
class ModelConfig:
    """All hyperparameters for the HistGradientBoostingRegressor pipeline.

    Attributes
    ----------
    seed:
        Global random seed (reproducibility).
    learning_rate:
        Step size shrinkage for gradient boosting.
    max_depth:
        Maximum depth of individual trees (``None`` for unlimited).
    max_iter:
        Number of boosting rounds.
    l2_regularization:
        L2 penalty on leaf values.
    max_leaf_nodes:
        Maximum number of leaves per tree.
    min_samples_leaf:
        Minimum samples required in a leaf node.
    holdout_day:
        Day index held out for local validation.
    clip_low:
        Lower bound for prediction clipping.
    clip_high:
        Upper bound for prediction clipping.
    """

    seed: int = 42
    learning_rate: float = 0.08
    max_depth: int = 10
    max_iter: int = 600
    l2_regularization: float = 0.0
    max_leaf_nodes: int = 128
    min_samples_leaf: int = 20
    holdout_day: int = 49
    clip_low: float = 0.0
    clip_high: float = 1.0

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a plain :class:`dict` representation."""
        return asdict(self)

    def to_json(self, path: Path | str) -> None:
        """Serialise the config to a JSON file at *path*."""
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2), encoding="utf-8"
        )

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        """Construct a :class:`ModelConfig` from a plain :class:`dict`."""
        # Only pass keys that are known fields to avoid TypeError
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_json(cls, path: Path | str) -> "ModelConfig":
        """Load a :class:`ModelConfig` from a JSON file at *path*."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_best_params(cls, path: Path | str = "artifacts/best_params.json") -> "ModelConfig":
        """Convenience loader that merges ``best_params.json`` with defaults."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Default config (matches tuned best params)
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = ModelConfig()
