"""Tests for configuration loading."""

import argparse
import tempfile
from pathlib import Path

import yaml

from src.utils.config_loader import load_config, merge_args_with_config


def test_load_config():
    """Should load a YAML config file."""
    config = {"training": {"lr": 1e-5}, "model": "test"}

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config, f)
        path = f.name

    loaded = load_config(path)
    assert loaded["training"]["lr"] == 1e-5
    assert loaded["model"] == "test"

    Path(path).unlink()


def test_merge_args_with_config():
    """CLI args should take precedence over config values."""
    args = argparse.Namespace(lr=None, model="cli-model", batch_size=None)
    config = {"lr": 1e-5, "model": "config-model", "batch_size": 32}

    merged = merge_args_with_config(args, config)

    assert merged.lr == 1e-5  # From config (CLI was None)
    assert merged.model == "cli-model"  # CLI takes precedence
    assert merged.batch_size == 32  # From config (CLI was None)
