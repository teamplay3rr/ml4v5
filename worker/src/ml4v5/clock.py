"""Match clock -> auto start and driver start (seconds into the clip). Pure Python, no OCR here.

The OCR itself is scripts/clock_ocr.py (PaddleOCR), which returns raw reads [(t, text, conf), ...] of the overlay clock; this module turns them into start times.

Broadcast clock model (RobotEvents/VEX overlays): the clock shows
ceil(seconds remaining) as m:ss. Auto counts 0:15 -> 0:00, driver 1:45 -> 0:00. 0:15 / 1:45 are also shown
as a static clock BEFORE the period starts and 0:00 after it ends, so those values say nothing about the
start and are skipped. Every other read c at video time t means remaining in (c-1, c], i.e.
    period start in (t - L - 1 + c, t - L + c]      (L = 15 or 105)
The start is the point covered by the most of these intervals (robust to OCR misreads).
"""
from __future__ import annotations

import re

AUTO_S, DRIVER_S = 15, 105
# OCR confusions inside a clock string
_FIX = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "|": "1", "i": "1",
                      "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2", ";": ":", ".": ":", ",": ":", "'": ":"})
_CLOCK = re.compile(r"^(\d)?:(\d{2})$")
_BARE = re.compile(r"^(\d)(\d{2})$")         # colon not read: "145" -> 1:45


def parse_clock(text: str, allow_bare: bool = False) -> int | None:
    """'1:45' -> 105, '0:09' -> 9, ':09' -> 9, '0.09' -> 9; '145' -> 105 only with allow_bare
    (used inside the located clock box). None for anything else (team numbers, scores, 2:30...)."""
    s = re.sub(r"\s+", "", str(text)).translate(_FIX)
    m = _CLOCK.match(s)
    if not m and allow_bare:
        m = _BARE.match(s)
    if not m:
        return None
    mins, secs = int(m.group(1) or 0), int(m.group(2))
    if secs >= 60:
        return None
    v = mins * 60 + secs
    return v if v <= DRIVER_S else None


def _best_point(intervals: list[tuple[float, float]]) -> tuple[float, float, int]:
    """Half-open intervals (lo, hi]: the region covered by the most intervals -> (lo, hi, count)."""
    ev = sorted([(lo, 1) for lo, hi in intervals] + [(hi, -1) for lo, hi in intervals], key=lambda e: (e[0], e[1]))
    best, cur, region = 0, 0, (0.0, 0.0)
    for i, (x, d) in enumerate(ev):
        cur += d
        if d == 1 and cur > best:
            nxt = next((e[0] for e in ev[i + 1:] if e[1] == -1), x)
            best, region = cur, (x, nxt)
    return region[0], region[1], best


def solve_period(reads: list[tuple[float, int]], length: int, tol: float = 0.3) -> dict | None:
    """reads = (t, displayed seconds) of ONE period. -> {start, lo, hi, support, n, agree}.
    tol widens each interval: broadcast clocks tick slightly unevenly against the video's frame times
    (two consecutive changes can be more than 1 s apart)."""
    use = [(t, c) for t, c in reads if 0 < c < length]
    if not use:
        return None
    iv = [(t - length - 1 + c - tol, t - length + c + tol) for t, c in use]
    lo, hi, k = _best_point(iv)
    return {"start": round((lo + hi) / 2, 2), "lo": round(lo, 2), "hi": round(hi, 2), "support": k, "n": len(use),
            "agree": round(k / len(use), 2)}


def find_starts(reads: list[tuple[float, str, float]], min_conf: float = 0.6, min_support: int = 4,
                min_agree: float = 0.6, allow_bare: bool = True) -> dict:
    """Raw OCR reads -> {"start", "driver_start", "confident", "auto": {...}, "driver": {...}, "why": [...]}.

    Driver first: values 0:16..1:44 only occur in driver. Auto = values 0:01..0:14 read before the driver
    start (later ones are the end of driver)."""
    vals = sorted((t, v) for t, txt, cf in reads if cf >= min_conf
                  for v in [parse_clock(txt, allow_bare)] if v is not None)
    why = []
    drv = solve_period([(t, v) for t, v in vals if AUTO_S < v < DRIVER_S], DRIVER_S)
    cut = drv["start"] - 1 if drv else (min((t for t, v in vals if AUTO_S < v < DRIVER_S), default=None))
    auto_reads = [(t, v) for t, v in vals if v < AUTO_S and (cut is None or t < cut)]
    auto = solve_period(auto_reads, AUTO_S)
    out = {"auto": auto, "driver": drv, "n_reads": len(reads), "n_clock": len(vals)}
    for name, r in (("auto", auto), ("driver", drv)):
        if r is None:
            why.append(f"{name}: no clock reads")
        elif r["support"] < min_support:
            why.append(f"{name}: only {r['support']} reads agree")
        elif r["agree"] < min_agree:
            why.append(f"{name}: reads disagree ({r['support']}/{r['n']} agree)")
        elif r["hi"] - r["lo"] > 1.7:
            why.append(f"{name}: start not pinned to 1 s ({r['lo']}..{r['hi']})")
    s = max(0.0, auto["start"]) if auto else None
    d = drv["start"] if drv else None
    if s is not None and d is not None and d < s + AUTO_S - 0.5:
        why.append(f"driver start {d} is before the end of auto ({s} + 15)")
    out.update({"start": None if s is None else round(s, 1), "driver_start": None if d is None else round(d, 1),
                "confident": not why, "why": why})
    return out
