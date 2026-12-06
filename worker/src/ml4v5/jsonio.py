"""Atomic JSON writes for the analysis results.

Writing with ``Path.write_text`` directly can leave a truncated file after a crash, a full disk or a killed
process in the middle of the write. A truncated ``tracks.json`` cannot be resumed (the next run dies reading it).
Writing to a temporary file in the same folder and then ``os.replace``-ing it is atomic on Windows and POSIX:
readers see either the old file or the new one.

Also here:
- ``write_json_gz``: the same for the gzipped detection cache, at gzip level 6.
- a unique temporary name per write and a short retry of ``os.replace`` on Windows sharing errors.
- ``commit_files`` / ``recover_commit``: several files replaced together, so a crash cannot leave one of
  them updated and the other not (ml4v5.confirm).
- ``safe_name``: an analysis name that is a plain folder name.
- ``folder_lock``: one process at a time on a match folder.
"""
from __future__ import annotations

import contextlib
import gzip
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

GZIP_LEVEL = 6          # much faster than level 9 for a slightly larger file
REPLACE_TRIES = 10
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")      # = upload.KEY_RE = the site's match_key check
COMMIT = "_commit.json"
PENDING = ".pending"


def _dumps(obj: Any, compact: bool, indent: int) -> str:
    return json.dumps(obj, separators=(",", ":")) if compact else json.dumps(obj, indent=indent)


def _replace(src: Path, dst: Path) -> None:
    """os.replace, retried briefly: on Windows it fails while another process (a local server
    streaming the file, a virus scanner) has the target open."""
    for i in range(REPLACE_TRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == REPLACE_TRIES - 1:
                raise
            time.sleep(0.05 * (i + 1))


def _tmp_for(p: Path) -> Path:
    """A unique temporary file next to ``p`` (two writers of the same file never share one)."""
    fd, name = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=p.parent)
    os.close(fd)
    return Path(name)


def write_bytes_atomic(path: Path | str, data: bytes) -> None:
    p = Path(path)
    tmp = _tmp_for(p)
    try:
        tmp.write_bytes(data)
        _replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_json(path: Path | str, obj: Any, *, compact: bool = True, indent: int = 1) -> None:
    """Write ``obj`` to ``path`` so that the file is never seen half-written."""
    write_bytes_atomic(path, _dumps(obj, compact, indent).encode("utf-8"))


def write_json_gz(path: Path | str, obj: Any, *, level: int = GZIP_LEVEL) -> None:
    """Compact JSON, gzipped, written atomically (the detection cache dets.json.gz)."""
    p = Path(path)
    tmp = _tmp_for(p)
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=level) as f:
            json.dump(obj, f, separators=(",", ":"))
        _replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


# ---- several files at once (ml4v5.confirm: names_confirmed.json + states.json + tracks.json) -------------

def commit_files(folder: Path | str, files: dict[str, tuple[Any, bool]]) -> None:
    """Replace several JSON files of one folder as a unit: {file name: (obj, compact)}.

    Every new file is written in full first (``<name>.pending``), then a marker lists them, then they are moved
    into place and the marker removed. A crash before the marker leaves the old files (the stray .pending files
    are discarded by ``recover_commit``); a crash after it is finished by ``recover_commit``.
    """
    folder = Path(folder)
    recover_commit(folder)
    for name, (obj, compact) in files.items():
        write_json(folder / (name + PENDING), obj, compact=compact)
    write_json(folder / COMMIT, {"files": list(files)})
    recover_commit(folder)


def recover_commit(folder: Path | str) -> list[str]:
    """Finish an interrupted ``commit_files`` (or drop one that never reached its marker); returns the files moved."""
    folder = Path(folder)
    marker = folder / COMMIT
    moved = []
    if marker.exists():
        try:
            names = json.loads(marker.read_text(encoding="utf-8")).get("files") or []
        except ValueError:          # the marker is written atomically; be safe anyway
            names = []
        for name in names:
            src = folder / (name + PENDING)
            if src.exists():
                _replace(src, folder / name)
                moved.append(name)
        marker.unlink(missing_ok=True)
    for stray in folder.glob("*" + PENDING):
        stray.unlink(missing_ok=True)
    return moved


# ---- names and locks -----------------------------------------------------------------------------------------

def safe_name(name: str) -> str:
    """``name`` if it is a plain analysis folder name (letters, digits, _ and -; no path parts), else ValueError."""
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ValueError(f"{name!r} is not a valid match name (letters, digits, _ and - only)")
    return name


class Busy(RuntimeError):
    """Another process holds the match folder's lock."""


def _lock(f) -> None:
    if os.name == "nt":
        import msvcrt
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(f) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


@contextlib.contextmanager
def folder_lock(folder: Path | str, wait_s: float = 0.0, poll_s: float = 0.5) -> Iterator[None]:
    """Exclusive lock on ``folder/.lock`` across processes (msvcrt on Windows, fcntl elsewhere).

    The OS releases it when the process dies, so a crash never leaves a stale lock behind. Raises ``Busy`` when
    another process still holds it after ``wait_s`` seconds.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f = open(folder / ".lock", "a+b")
    try:
        deadline = time.monotonic() + wait_s
        while True:
            try:
                _lock(f)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise Busy(f"{folder.name} is being updated by another run") from None
                time.sleep(poll_s)
        try:
            yield
        finally:
            _unlock(f)
    finally:
        f.close()
