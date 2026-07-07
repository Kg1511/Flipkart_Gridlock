"""
tests/test_model_config.py — Unit tests for ModelConfig dataclass.
"""
from __future__ import annotations

import json

import pytest

from model_config import DEFAULT_CONFIG, ModelConfig


class TestModelConfig:
    def test_defaults(self):
        cfg = ModelConfig()
        assert cfg.seed == 42
        assert cfg.learning_rate == 0.08
        assert cfg.max_iter == 600
        assert cfg.max_leaf_nodes == 128
        assert cfg.min_samples_leaf == 20
        assert cfg.clip_low == 0.0
        assert cfg.clip_high == 1.0

    def test_to_dict_contains_all_fields(self):
        cfg = ModelConfig()
        d = cfg.to_dict()
        for field in (
            "seed", "learning_rate", "max_depth", "max_iter",
            "l2_regularization", "max_leaf_nodes", "min_samples_leaf",
            "holdout_day", "clip_low", "clip_high",
        ):
            assert field in d, f"Missing key {field!r} in to_dict()"

    def test_from_dict_roundtrip(self):
        cfg = ModelConfig(learning_rate=0.05, max_iter=300)
        cfg2 = ModelConfig.from_dict(cfg.to_dict())
        assert cfg2.learning_rate == 0.05
        assert cfg2.max_iter == 300

    def test_from_dict_ignores_unknown_keys(self):
        data = {"learning_rate": 0.1, "unknown_key": "garbage"}
        cfg = ModelConfig.from_dict(data)
        assert cfg.learning_rate == 0.1

    def test_to_json_and_from_json(self, tmp_path):
        cfg = ModelConfig(max_iter=1000, seed=7)
        path = tmp_path / "config.json"
        cfg.to_json(path)
        assert path.exists()
        cfg2 = ModelConfig.from_json(path)
        assert cfg2.max_iter == 1000
        assert cfg2.seed == 7

    def test_default_config_singleton(self):
        assert isinstance(DEFAULT_CONFIG, ModelConfig)
        assert DEFAULT_CONFIG.seed == 42

    def test_custom_values(self):
        cfg = ModelConfig(learning_rate=0.01, max_depth=5, max_iter=200)
        assert cfg.learning_rate == 0.01
        assert cfg.max_depth == 5
        assert cfg.max_iter == 200
