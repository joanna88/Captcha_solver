#!/usr/bin/env python3

"""Utilities for loading project configuration from ``config.json``."""

import json
from functools import lru_cache
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.json"


@lru_cache(maxsize=1)
def load_config(config_path=CONFIG_PATH):
    """Load the project configuration.

    :param config_path: Path
        path to the configuration file
    :return: dict
        parsed configuration dictionary
    """

    with Path(config_path).open("r", encoding="utf-8") as file_handle:
        return json.load(file_handle)