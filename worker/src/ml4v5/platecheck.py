"""Plate-name check (scripts/plate_names.py + ml4v5.platenames) as a step of ml4v5.tracking.

The SAM 2 run keeps the start names; plate crops of each robot (plate boxes stored by analyze, else
YOLO) are scored against the alliance's two team numbers by a CTC text recogniser, and each alliance is either kept,
swapped, or left unchecked (unreadable). Same algorithm and constants as the script; the recogniser is the PP-OCRv4
model in models/ch_PP-OCRv4_rec_infer.onnx (from the rapidocr-onnxruntime 1.4.4 wheel), so rapidocr-onnxruntime and
its second copy of onnxruntime are not needed.

  check(d, res, teams) -> {"names": [4 names in object order], "swapped": [red, blue], "votes": [...]}
"""
from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

from . import platenames as pn

ROOT = Path(__file__).resolve().parents[2]
REC_MODEL = ROOT / "models" / "ch_PP-OCRv4_rec_infer.onnx"
_script = None


def _plate_names_script():
    """scripts/plate_names.py (collect, spread, MAX_CROPS) without running it."""
    global _script
    if _script is None:
        spec = importlib.util.spec_from_file_location("plate_names_script", ROOT / "scripts" / "plate_names.py")
        assert spec is not None and spec.loader is not None
        _script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_script)
    return _script


def available() -> bool:
    return REC_MODEL.exists()


def check(d: Path, res: dict, video: Path, step: float = 0.5) -> dict:
    """scripts/plate_names.py's main() for one match folder d and its SAM 2 result res (sam2_pure<tag>.json)."""
    s = _plate_names_script()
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
    crops = s.collect(video, frames, step, det)
    reader, votes, swapped, names = pn.PlateReader(REC_MODEL), [], [], list(teams)
    for base in (0, 2):
        pair, mine = teams[base:base + 2], []
        todo = [s.spread(crops[base]), s.spread(crops[base + 1])]
        for n in range(s.MAX_CROPS):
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
