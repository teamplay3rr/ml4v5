"""Plate-name check (ml4v5.platenames) as a step of ml4v5.tracking.

The SAM 2 run keeps the start names; plate crops of each robot (plate boxes stored by analyze, else
YOLO) are scored against the alliance's two team numbers by a CTC text recogniser, and each alliance is either kept,
swapped, or left unchecked (unreadable). The recogniser is the PP-OCRv4 model in models/ch_PP-OCRv4_rec_infer.onnx
(from the rapidocr-onnxruntime 1.4.4 wheel), so rapidocr-onnxruntime and its second copy of onnxruntime are not needed.

  check(d, res, video) -> {"start_names", "names": [4 names in object order], "swapped": [red, blue], "votes": [...]}
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import cv2

from . import platenames as pn

ROOT = Path(__file__).resolve().parents[2]
REC_MODEL = ROOT / "models" / "ch_PP-OCRv4_rec_infer.onnx"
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


def check(d: Path, res: dict, video: Path, step: float = 0.5) -> dict:
    """The plate check for one match folder d and its SAM 2 result res (sam2_pure<tag>.json)."""
    with gzip.open(d / "dets.json.gz", "rt") as f:
        dets = json.load(f)
    stored = any(f.get("plates") is not None for f in dets)
    frames = {}
    for k, f in res["frames"].items():
        x = dets[int(k)]
        plates = [(p["c"], p["conf"], p["box"]) for p in x.get("plates") or []] if stored else None
        frames[x["i"]] = (x["t"], {int(i): v["bbox"] for i, v in f.items() if v.get("bbox")}, plates)
    teams = [o["team"] for o in sorted(res["objects"], key=lambda o: o["id"])]
    det = None
    if not stored:
        from .detect import Detector
        det = Detector(ROOT / "models" / "v6_sam.onnx")
    crops = collect(video, frames, step, det)
    reader, votes, swapped, names = pn.PlateReader(REC_MODEL), [], [], list(teams)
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
                        votes.append({"t": round(todo[r][n][1], 2), "start_name": pair[r], "reads": pair[v],
                                      "fit": round(max(fits), 2)})
        sw = pn.decide(mine)
        swapped.append(sw)
        if sw:
            names[base], names[base + 1] = names[base + 1], names[base]
    return {"start_names": teams, "names": names, "swapped": swapped, "votes": votes, "plates_stored": stored}
