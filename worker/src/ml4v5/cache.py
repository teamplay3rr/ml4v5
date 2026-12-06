"""The per-match detection cache (data/analysis/<name>/dets.json.gz) and a forward video reader.

analyze.py writes the cache once: every processed frame with shot score, alignment warp and
every YOLO robot detection inside the field (field position, box, plate colour, appearance, foot pixel).
Everything after it (YOLO tracker, SAM 2, plates, stacks) reads it. Same format as ml4v5.retrack's.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import cv2
import numpy as np

from .jsonio import write_json_gz


def save_cache(path: Path, frames: list[dict]) -> None:
    # atomic, so a killed write never leaves a truncated cache that makes the match unretryable; gzip level 6
    # instead of the default 9 is much faster for a slightly larger file, same JSON inside
    write_json_gz(path, frames)


def overhead_min(adir: Path) -> float:
    """The match's overhead-shot threshold: data/analysis/<m>/settings.json {"overhead_min": x} if present
    (a fixed camera whose shot scores sit below the default), else VEX_OVERHEAD_MIN / 0.85.
    analyze only reads the environment: run it with VEX_OVERHEAD_MIN=x for such a match."""
    from .shots import OVERHEAD_MIN
    f = adir / "settings.json"
    return float(json.loads(f.read_text()).get("overhead_min", OVERHEAD_MIN)) if f.exists() else OVERHEAD_MIN


def load_cache(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


class Video:
    """Forward-only frame reader: seeking decodes from the previous keyframe every time (slow), so
    short gaps are decoded forward and only long jumps seek."""

    def __init__(self, path: Path):
        self.cap = cv2.VideoCapture(str(path))
        self.pos = -1

    def read(self, i: int) -> np.ndarray | None:
        if i <= self.pos or i - self.pos > 90:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            self.pos = i - 1
        while self.pos < i - 1:
            self.cap.grab()
            self.pos += 1
        ok, img = self.cap.read()
        self.pos += 1
        return img if ok else None

    def release(self) -> None:
        self.cap.release()

