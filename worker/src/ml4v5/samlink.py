"""Join SAM 2 tracklets (data/analysis/<m>/sam2.json.gz) with the cached YOLO detections.

* each YOLO robot detection that SAM 2 also has gets "sam": tracklet id (box IoU match)
* SAM 2 outlines with no YOLO detection become extra detections (src "sam2", lower confidence):
  SAM 2 keeps following a robot through frames where the detector misses it
* alliance per tracklet from ALL plate reads it collected over its life; when the votes are clear,
  every sighting of that tracklet gets the colour (most sightings have no plate read). Mixed votes
  mean the tracklet probably jumped robots: it gets no colour and no continuity trust.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .autocal import ground_center
from .shots import to_reference
from .track import ROBOT_HALF_MM

SAM_MIN_VOTES = 4
SAM_MAJORITY = 0.8
SAM_DET_CONF = 0.3
FLIP_RUN = 3          # consecutive other-colour plate reads that mean the tracklet is on another robot
import os as _os  # noqa: E402
SAM_EXTRA = _os.environ.get("VEX_SAM_EXTRA", "1") == "1"      # add outline-only detections
SAM_COLOUR = _os.environ.get("VEX_SAM_COLOUR", "1") == "1"    # share piece colour with unread sightings


def _iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def link_sam2(frames: list[dict], adir: Path, H: np.ndarray) -> dict:
    p = adir / "sam2.json.gz"
    if not p.exists():
        return {"sam2": "absent"}
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        sam = json.load(fh)
    areas = [(d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) for f in frames for d in (f["dets"] or []) if d.get("box")]
    med = float(np.median(areas)) if areas else 0.0
    matched = added = 0
    for k, f in enumerate(frames):
        rec = sam["frames"].get(str(k))
        if not rec or f["dets"] is None or not f.get("w"):
            continue
        tids = list(rec)
        dets = f["dets"]
        C = np.ones((len(tids), max(1, len(dets))))
        for a, tid in enumerate(tids):
            for b, d in enumerate(dets):
                if d.get("box"):
                    C[a, b] = 1.0 - _iou(rec[tid]["bbox"], d["box"])
        used_t = set()
        if dets:
            for a, b in zip(*linear_sum_assignment(C)):
                if C[a, b] <= 0.6:                       # IoU >= 0.4
                    dets[b]["sam"] = tids[a]; used_t.add(tids[a]); matched += 1
        warp = np.array(f["w"]).reshape(2, 3)
        for tid in (tids if SAM_EXTRA else []):
            if tid in used_t:
                continue
            bb = rec[tid]["bbox"]
            area = (bb[2] - bb[0]) * (bb[3] - bb[1])
            if med and not (0.35 * med <= area <= 2.5 * med):
                continue                                  # not robot-sized: probably a bad outline
            if any(d.get("box") and _iou(bb, d["box"]) > 0.2 for d in dets):
                continue                                  # overlaps a robot YOLO already has
            ft = np.array([[(bb[0] + bb[2]) / 2, bb[3]]], float)
            xy = ground_center(H, to_reference(warp, ft), ROBOT_HALF_MM)[0]
            if np.abs(xy).max() > 1800 + 300:
                continue
            dets.append({"xy": [round(float(xy[0]), 1), round(float(xy[1]), 1)], "conf": SAM_DET_CONF, "ally": None,
                         "hist": None, "px": [round(float(ft[0, 0]), 1), round(float(ft[0, 1]), 1)],
                         "box": [float(v) for v in bb], "sam": tid, "src": "sam2"})
            added += 1
    # alliance per tracklet from its plate reads. SAM 2 can jump to another robot (crowds, and
    # re-prompts can pick the wrong box): cut every tracklet into pieces wherever it is re-prompted
    # (the SAM 2 run logs them) and wherever its plate colour clearly flips, so each piece is one robot
    reads: dict[str, list] = {}
    for f in frames:
        for d in f["dets"] or []:
            if d.get("sam") and d.get("ally") and not d.get("ally_src"):
                reads.setdefault(d["sam"], []).append((f["t"], d["ally"]))
    cuts: dict[str, list] = {}
    for tid, ev in (sam.get("reprompts") or {}).items():
        cuts.setdefault(tid, []).extend(float(t) for t in ev)
    for tid, v in reads.items():
        v.sort()
        cur = None
        i = 0
        while i < len(v):
            if cur is None:
                head = [c for _, c in v[i:i + 5]]
                cur = max(set(head), key=head.count); i += 1; continue
            if v[i][1] != cur:
                j = i
                while j < len(v) and v[j][1] != cur:
                    j += 1
                if j - i >= FLIP_RUN:                     # a run of the other colour: it's another robot now
                    last_own = v[i - 1][0] if i > 0 else v[i][0]
                    cuts.setdefault(tid, []).append((last_own + v[i][0]) / 2)
                    cur = v[i][1]
                i = j
            else:
                i += 1
    cuts = {k: sorted(set(c)) for k, c in cuts.items()}

    def piece(tid: str, t: float) -> str:
        n = int(np.searchsorted(cuts.get(tid, []), t))
        return f"{tid}.{n}"

    for f in frames:
        for d in f["dets"] or []:
            if d.get("sam"):
                d["sam"] = piece(d["sam"], f["t"])
    votes: dict[str, list] = {}
    for f in frames:
        for d in f["dets"] or []:
            if d.get("sam") and d.get("ally") and not d.get("ally_src"):
                votes.setdefault(d["sam"], []).append(d["ally"])
    colour, mixed = {}, set()
    for tid, v in votes.items():
        r = v.count("red") / len(v)
        if len(v) >= SAM_MIN_VOTES and max(r, 1 - r) >= SAM_MAJORITY:
            colour[tid] = "red" if r >= SAM_MAJORITY else "blue"
        elif len(v) >= SAM_MIN_VOTES:
            mixed.add(tid)
    coloured = 0
    for f in frames:
        for d in f["dets"] or []:
            tid = d.get("sam")
            if tid in mixed:
                d["sam"] = None                           # don't trust a tracklet that changed colour
            elif SAM_COLOUR and tid in colour and not d.get("ally"):
                d["ally"], d["ally_src"] = colour[tid], "sam2"
                coloured += 1
    return {"sam2_linked": matched, "sam2_extra_dets": added, "sam2_tracklets": len(sam["tracklets"]),
            "sam2_pieces": len(votes) + sum(1 for _ in []), "sam2_cuts": sum(len(c) for c in cuts.values()),
            "sam2_coloured_tracklets": len(colour), "sam2_mixed_tracklets": len(mixed), "sam2_coloured_dets": coloured,
            "sam2_run": sam.get("stats", {})}
