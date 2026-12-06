"""ffmpeg / ffprobe in the analysis image: the ones on PATH (apt), else the ffmpeg bundled with imageio-ffmpeg."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def find(name: str = "ffmpeg") -> Path | None:
    """The ffmpeg/ffprobe to use, or None."""
    w = shutil.which(name)
    if w:
        return Path(w)
    if name == "ffmpeg":
        try:
            import imageio_ffmpeg
            p = Path(imageio_ffmpeg.get_ffmpeg_exe())
            if p.is_file():
                return p
        except Exception:
            pass
    return None


def ffmpeg() -> str:
    p = find("ffmpeg")
    if p is None:
        raise SystemExit("ffmpeg not found in the analysis image")
    return str(p)


def ffprobe() -> str | None:
    p = find("ffprobe")
    return str(p) if p else None


def probe_size(path: Path) -> tuple[int, int, float] | None:
    """(width, height, fps) from ffprobe, or None when ffprobe is missing / fails."""
    exe = ffprobe()
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "-v", "error", "-select_streams", "v:0",
                              "-show_entries", "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(path)],
                             check=True, capture_output=True, text=True).stdout.strip()
        w, h, rate = out.split(",")[:3]
        num, den = rate.split("/")
        return int(w), int(h), float(num) / float(den)
    except Exception:
        return None
