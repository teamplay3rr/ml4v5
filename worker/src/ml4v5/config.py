"""Settings shared by the modules: the env file, and the OCR interpreter of the analysis image.

The env file (ML4V5_ENV_FILE, default worker/.env) is loaded into os.environ when the package is imported;
variables already set in the environment win. See .env.example for the names.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = Path(os.environ.get("ML4V5_ENV_FILE") or ROOT / ".env")


def load_env(path: Path = ENV_FILE) -> None:
    """KEY=value lines of the env file into os.environ (no overwrite). Values are never printed."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        if k and k not in os.environ:
            os.environ[k] = v.strip().strip('"').strip("'")


# PaddleOCR lives in its own environment inside the analysis image (scripts/cloud.py sets ML4V5_OCR_PYTHON).
OCR_PYTHON = Path(os.environ.get("ML4V5_OCR_PYTHON") or sys.executable)
