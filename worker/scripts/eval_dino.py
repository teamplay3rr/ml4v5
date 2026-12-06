"""DINOv2 appearance features for telling robots apart: crop preparation (prep) and gallery scoring (scores),
used by scripts/sam2_pure.py --looks in the SAM 2 stage.

  scripts/eval_dino.py <match> [--trust 60] [--gallery 20] [--models dinov2_vits14,dinov2_vitb14] [--judge sam2_pure_rp]
      reports how well the features separate one match's robots (a gallery of clean crops per robot from the first
      --gallery s, matched against every clean crop up to --trust s; --judge compares with a SAM 2 result).
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
ALLIANCE = ["red", "red", "blue", "blue"]
MATE = {0: 1, 1: 0, 2: 3, 3: 2}


def iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def prep(img, box, pad=0.05):
    x0, y0, x1, y1 = [float(v) for v in box]
    px, py = pad * (x1 - x0), pad * (y1 - y0)
    H, W = img.shape[:2]
    c = img[int(max(0, y0 - py)):int(min(H, y1 + py)), int(max(0, x0 - px)):int(min(W, x1 + px))]
    if c.shape[0] < 8 or c.shape[1] < 8:
        return None
    s = SIZE / max(c.shape[:2])
    r = cv2.resize(c, (max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((SIZE, SIZE, 3), 127, np.uint8)
    y, x = (SIZE - r.shape[0]) // 2, (SIZE - r.shape[1]) // 2
    canvas[y:y + r.shape[0], x:x + r.shape[1]] = r
    return ((canvas[:, :, ::-1].astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


def yolo_sightings(frames, states, t0, t1, every=2):
    """(cache k, video frame, t, robot, box) for clean YOLO boxes the tracker named."""
    out = []
    for k, f in enumerate(frames):
        if k % every or not (t0 <= f["t"] < t1) or not f["dets"]:
            continue
        st = states.get(f["i"])
        if not st:
            continue
        boxes = [d["box"] for d in f["dets"] if d.get("box")]
        for rid, r in enumerate(st["robots"]):
            if not r["obs"] or r["x"] is None:
                continue
            for d in f["dets"]:
                if d.get("box") and abs(r["x"] - d["xy"][0]) < 1 and abs(r["y"] - d["xy"][1]) < 1:
                    if all(iou(d["box"], b) == 0 for b in boxes if b is not d["box"]):
                        out.append((k, f["i"], f["t"], rid, d["box"]))
    return out


def sam_sightings(frames, res, t0, t1, every=2):
    out = []
    for ks, rec in res["frames"].items():
        k = int(ks)
        f = frames[k]
        if k % every or not (t0 <= f["t"] < t1):
            continue
        bx = {int(r): v["bbox"] for r, v in rec.items()}
        for r, b in bx.items():
            if all(iou(b, o) < 0.05 for q, o in bx.items() if q != r):
                out.append((k, f["i"], f["t"], r, b))
    return out


def embed(model, video, sights, batch=64):
    """One L2-normalised DINOv2 CLS feature per sighting."""
    cap = cv2.VideoCapture(str(video))
    by_frame: dict[int, list[int]] = {}
    for j, s in enumerate(sights):
        by_frame.setdefault(s[1], []).append(j)
    xs, idx = [], []
    pos = -1
    for i in sorted(by_frame):
        if i != pos + 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = cap.read()
        pos = i
        if not ok:
            continue
        for j in by_frame[i]:
            x = prep(img, sights[j][4])
            if x is not None:
                xs.append(x)
                idx.append(j)
    feats = np.zeros((len(sights), model.embed_dim), np.float32)
    keep = np.zeros(len(sights), bool)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for b in range(0, len(xs), batch):
            e = model(torch.from_numpy(np.stack(xs[b:b + batch])).cuda()).float()
            e = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
            feats[idx[b:b + batch]] = e
    keep[idx] = True
    return feats, keep


def scores(q, gal, glab, topk=5):
    """q: (n, d); per robot the mean of its top-k cosine similarities -> (n, 4)."""
    sim = q @ gal.T
    out = np.full((len(q), 4), -1.0, np.float32)
    for r in range(4):
        s = sim[:, glab == r]
        if s.shape[1]:
            k = min(topk, s.shape[1])
            out[:, r] = np.sort(s, axis=1)[:, -k:].mean(1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--trust", type=float, default=60.0, help="the YOLO tracker's names are right before this time (s)")
    ap.add_argument("--gallery", type=float, default=20.0, help="reference crops: this many s after the start")
    ap.add_argument("--models", default="dinov2_vits14,dinov2_vitb14")
    ap.add_argument("--judge", default=None, help="e.g. sam2_pure_rp: compare with the tracker after --trust")
    a = ap.parse_args()
    adir = ROOT / "data" / "analysis" / a.name
    with gzip.open(adir / "dets.json.gz", "rt", encoding="utf-8") as fh:
        frames = json.load(fh)
    meta = json.loads((adir / "tracks.json").read_text())["meta"]
    states = {s["i"]: s for s in json.loads((adir / "states.json").read_text())}
    teams, t_start, video = meta["teams"], meta["start"], ROOT / meta["video"]
    g1 = t_start + a.gallery
    gal_s = yolo_sightings(frames, states, t_start, g1)
    test_s = yolo_sightings(frames, states, g1 + 5, a.trust)
    print(f"{a.name}: teams {teams}; gallery {len(gal_s)} crops ({t_start:.0f}-{g1:.0f}s), test {len(test_s)} crops ({g1 + 5:.0f}-{a.trust:.0f}s)")
    judge = None
    if a.judge:
        judge = {"sam": sam_sightings(frames, json.loads((adir / f"{a.judge}.json").read_text()), a.trust, 1e9),
                 "yolo": yolo_sightings(frames, states, a.trust, 1e9)}
        full_gal = yolo_sightings(frames, states, t_start, a.trust)
    for mname in a.models.split(","):
        model = torch.hub.load("facebookresearch/dinov2", mname, verbose=False).cuda().eval()
        t0 = time.time()
        G, gk = embed(model, video, gal_s)
        T, tk = embed(model, video, test_s)
        glab = np.array([s[3] for s in gal_s])[gk]
        tlab = np.array([s[3] for s in test_s])[tk]
        tt = np.array([s[2] for s in test_s])[tk]
        sc = scores(T[tk], G[gk], glab)
        all4 = (sc.argmax(1) == tlab)
        mate = np.array([sc[n, r] > sc[n, MATE[r]] for n, r in enumerate(tlab)])
        # 1 s votes: average the scores of one robot's crops in each second
        v4, vm = [], []
        for r in range(4):
            for sec in np.unique(np.floor(tt[tlab == r])):
                m = (tlab == r) & (np.floor(tt) == sec)
                s = sc[m].mean(0)
                v4.append(s.argmax() == r)
                vm.append(s[r] > s[MATE[r]])
        print(f"  {mname}: per crop  right of 4 {100 * all4.mean():5.1f}%  vs alliance mate {100 * mate.mean():5.1f}% | "
              f"1 s vote  right of 4 {100 * np.mean(v4):5.1f}%  vs mate {100 * np.mean(vm):5.1f}%  ({time.time() - t0:.0f}s)")
        for r in range(4):
            m = tlab == r
            print(f"      {teams[r]:7s} vs mate {teams[MATE[r]]:7s}: {100 * mate[m].mean():5.1f}% of {m.sum()} crops")
        if judge:
            FG, fk = embed(model, video, full_gal)
            flab = np.array([s[3] for s in full_gal])[fk]
            print(f"    judge after {a.trust:.0f}s (gallery: all {fk.sum()} clean crops before), DINOv2 agrees with the name:")
            res = {}
            for src, ss in judge.items():
                E, ek = embed(model, video, ss)
                lab = np.array([s[3] for s in ss])[ek]
                tm = np.array([s[2] for s in ss])[ek]
                s2 = scores(E[ek], FG[fk], flab)
                res[src] = (lab, tm, s2)
            print("      window   " + "  ".join(f"{'sam':>4s}/{'yolo':<4s} {teams[r]:<7s}" for r in range(4)))
            for w0 in np.arange(a.trust, meta["t_end"], 5.0):
                cells = []
                for r in range(4):
                    c = []
                    for src in ("sam", "yolo"):
                        lab, tm, s2 = res[src]
                        m = (lab == r) & (tm >= w0) & (tm < w0 + 5)
                        if m.sum() < 3:
                            c.append("  - ")
                            continue
                        s = s2[m].mean(0)
                        c.append(" ok " if s[r] > s[MATE[r]] else "MATE")
                    cells.append(f"{c[0]}/{c[1]}        ")
                print(f"      {w0:5.0f}-{w0 + 5:<4.0f} " + "  ".join(cells))
            for src in ("sam", "yolo"):
                lab, tm, s2 = res[src]
                ok = np.array([s2[n, r] > s2[n, MATE[r]] for n, r in enumerate(lab)])
                print(f"      {src}: DINOv2 prefers the given name over the alliance mate on {100 * ok.mean():.1f}% of {len(ok)} crops")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
