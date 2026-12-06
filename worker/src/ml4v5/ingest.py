"""Video ingest: YouTube link -> one match clip, 720p / 30 fps / H.264.

Input is YouTube links only.
For a livestream VOD the match start timestamp is supplied with the link; the clip is cut
START - 3 s .. START + 2:10 (15 s auto + 1:45 driver + ~5 s settle + margin).
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


MATCH_SECONDS = 15 + 105
PRE_ROLL = 3.0
POST_ROLL = 10.0

_YT = re.compile(r"^(https?://)?(www\.|m\.)?(youtube\.com/(watch\?v=|live/|shorts/)|youtu\.be/)[\w-]{11}")


def is_youtube_url(url: str) -> bool:
    return bool(_YT.match(url.strip()))


def parse_timestamp(ts: str | float | int) -> float:
    """'1:02:03', '62:03', '3723', 3723 -> seconds."""
    if isinstance(ts, (int, float)):
        return float(ts)
    parts = [float(p) for p in ts.strip().split(":")]
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"bad timestamp: {ts!r}")
    secs = 0.0
    for p in parts:
        secs = secs * 60 + p
    return secs


@dataclass
class Clip:
    path: Path
    start_in_source: float   # seconds into the source video where the clip begins
    title: str
    fps: float
    width: int
    height: int


def normalize(src: Path, dst: Path, height: int = 720, fps: int = 30) -> None:
    from ml4v5.media import ffmpeg
    subprocess.run(
        [ffmpeg(), "-y", "-loglevel", "error", "-i", str(src),
         "-vf", f"scale=-2:{height},fps={fps}", "-an",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-movflags", "+faststart", str(dst)],
        check=True,
    )


def probe(path: Path) -> tuple[int, int, float]:
    """(width, height, fps) from ffprobe, or from OpenCV when ffprobe is not installed."""
    from ml4v5.media import probe_size
    got = probe_size(path)
    if got is not None:
        return got
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    finally:
        cap.release()
    return w, h, float(fps)
