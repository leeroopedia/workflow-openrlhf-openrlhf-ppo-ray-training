"""
Configuration loading and argument merging utilities.

Supports loading training configurations from YAML files and merging
them with command-line arguments (CLI args take precedence).
"""

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary of configuration values.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        config = yaml.safe_load(f)

    logger.info("Loaded config from %s", config_path)
    return config


def merge_args_with_config(
    args: argparse.Namespace,
    config: Dict[str, Any],
) -> argparse.Namespace:
    """Merge YAML config into argparse namespace.

    CLI arguments take precedence over config file values.
    Nested config keys are flattened: config["training"]["lr"] -> args.lr

    Args:
        args: Parsed CLI arguments.
        config: Configuration dictionary from YAML.

    Returns:
        Updated argparse namespace with merged values.
    """
    flat_config = _flatten_dict(config)

    for key, value in flat_config.items():
        # Only set if the arg was not explicitly provided on CLI
        if not hasattr(args, key) or getattr(args, key) is None:
            setattr(args, key, value)

    return args


def _flatten_dict(
    d: Dict[str, Any],
    parent_key: str = "",
    sep: str = "_",
) -> Dict[str, Any]:
    """Flatten a nested dictionary.

    Args:
        d: Nested dictionary.
        parent_key: Prefix for nested keys.
        sep: Separator between nested key levels.

    Returns:
        Flat dictionary with concatenated keys.
    """
    items = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.update(_flatten_dict(v, new_key, sep))
        else:
            items[new_key] = v
    return items
