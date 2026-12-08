"""Video ingest helpers: timestamps ('1:02:03'), the 720p / 30 fps / H.264 match clip, and its size and frame rate."""
from __future__ import annotations

import subprocess
from pathlib import Path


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
