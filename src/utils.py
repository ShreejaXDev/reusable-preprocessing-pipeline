"""Shared helpers for configuration and file system tasks."""

import json
from pathlib import Path
from typing import Dict


def load_config(path: str) -> Dict[str, object]:
    """Load a JSON config file and return a dict."""
    with open(path, "r", encoding="utf-8") as file_handle:
        return json.load(file_handle)


def ensure_dir(path: Path) -> None:
    """Create a directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)
