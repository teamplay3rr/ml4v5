"""Check the start names against the number plates (src/ml4v5/platenames.py).

  python scripts/plate_names.py <match> [--run sam2_pure_rp_looks] [--step 0.5] [--model models/v6_sam.onnx]

Reads data/analysis/<match>/{tracks.json,dets.json.gz,<run>.json} and the video; takes the plates analyze.py
stored (old caches without "plates": runs YOLO) on a frame every `step` s, reads the sharpest ones and writes
data/analysis/<match>/plate_names.json:
  {"run", "start_names": [..4], "names": [..4], "swapped": [red, blue], "votes": [...]}.
"swapped" is null for an alliance whose plates cannot be read: its start names are kept, unverified.
The tracking result itself is not changed (evaluation against the answer keys uses the start names).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ml4v5 import platenames as pn  # noqa: E402

MAX_CROPS, APART = 40, 1.4   # per robot: at most this many crops, this many seconds apart
PLATE_CONF = .35


def collect(video: Path, frames: dict[int, tuple[float, dict, list | None]], step: float, det) -> dict[int, list]:
    """Plate crops per robot: (sharpness, t, crop)."""
    crops: dict[int, list] = {i: [] for i in range(4)}
    cap = cv2.VideoCapture(str(video))
    last, end = -1e9, max(frames)
    for k in range(end + 1):
        if not cap.grab():
            break
        if k not in frames or frames[k][0] - last < step - 1e-6:
            continue
        last, boxes, plates = frames[k]
        if plates == []:
            continue                                  # nothing to read: don't decode the frame
        img = cap.retrieve()[1]
        if plates is None:
            d = det(img)
            plates = [(det.names[int(c)], s, b) for b, c, s in zip(d.xyxy, d.cls, d.conf) if det.names[int(c)].startswith("plate")]
        for name, s, b in plates:
            if s < PLATE_CONF:
                continue
            i = pn.owner(b, name.endswith("red"), boxes)
            if i is None:
                continue
            x0, y0, x1, y1 = (int(v) for v in b)
            crop = img[max(y0 - pn.PAD, 0):y1 + pn.PAD, max(x0 - pn.PAD, 0):x1 + pn.PAD].copy()
            sharp = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() * crop.shape[0] * crop.shape[1]
            crops[i].append((sharp, last, crop))
    return crops


def spread(crops: list) -> list:
    """The sharpest crops, spread over time."""
    out: list = []
    for c in sorted(crops, key=lambda c: -c[0]):
        if len(out) < MAX_CROPS and all(abs(c[1] - o[1]) > APART for o in out):
            out.append(c)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("match")
    ap.add_argument("--run", default="sam2_pure_rp_looks")
    ap.add_argument("--step", type=float, default=.5)
    ap.add_argument("--model", type=Path, default=ROOT / "models/v6_sam.onnx")
    a = ap.parse_args()
    from ml4v5.detect import Detector
    folder = ROOT / "data/analysis" / a.match
    meta = json.loads((folder / "tracks.json").read_text())["meta"]
    res = json.loads((folder / f"{a.run}.json").read_text())
    with gzip.open(folder / "dets.json.gz", "rt") as f:
        dets = json.load(f)
    stored = any(f.get("plates") is not None for f in dets)
    frames = {}
    for k, f in res["frames"].items():
        d = dets[int(k)]
        plates = [(p["c"], p["conf"], p["box"]) for p in d.get("plates") or []] if stored else None
        frames[d["i"]] = (d["t"], {int(i): v["bbox"] for i, v in f.items() if v.get("bbox")}, plates)
    teams = [o["team"] for o in sorted(res["objects"], key=lambda o: o["id"])]
    t0 = time.time()
    crops = collect(ROOT / meta["video"], frames, a.step, None if stored else Detector(a.model))
    t1 = time.time()
    reader, votes, swapped, names = pn.PlateReader(), [], [], list(teams)
    for base in (0, 2):
        pair, mine = teams[base:base + 2], []
        todo = [spread(crops[base]), spread(crops[base + 1])]
        for n in range(MAX_CROPS):
            for r in (0, 1):
                if n < len(todo[r]) and not pn.settled(mine):
                    fits = reader.fits(todo[r][n][2], pair)
                    v = pn.vote(fits)
                    if v is not None:
                        mine.append((r, v))
                        votes.append({"t": round(todo[r][n][1], 2), "start_name": pair[r], "reads": pair[v], "fit": round(max(fits), 2)})
        s = pn.decide(mine)
        swapped.append(s)
        if s:
            names[base], names[base + 1] = names[base + 1], names[base]
        same = sum(r == v for r, v in mine)
        print(f"{a.match} {'/'.join(pair)}: {same} votes as named, {len(mine) - same} swapped -> "
              f"{ {None: 'unreadable, not checked', False: 'names right', True: 'SWAPPED'}[s]}")
    (folder / "plate_names.json").write_text(json.dumps(
        {"run": a.run, "start_names": teams, "names": names, "swapped": swapped, "votes": votes}, indent=1))
    print(f"   {'stored plates' if stored else 'YOLO'} {t1 - t0:.0f} s, reading {time.time() - t1:.0f} s")


if __name__ == "__main__":
    main()
