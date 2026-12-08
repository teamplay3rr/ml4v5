"""Pure SAM 2 tracking: YOLO only names the 4 robots once, then SAM 2 alone follows them to the end
of the match (no YOLO health checks, no re-prompts) - the baseline for "how far does SAM 2 get
by itself". The SAM 2 stage of the cloud run (scripts/cloud.py), in the image with torch + sam2.

  scripts/sam2_pure.py <analysis name> [--size 1024] [--stride 1] [--chunk 200]
      [--non-overlap none|out|mem [--reprompt] --tag _nomem]

Needs data/analysis/<name>/ from `python -m ml4v5.analyze` (YOLO boxes in dets.json.gz + the
YOLO tracker's states.json for the names). Writes data/analysis/<name>/sam2_pure.json:
{"seed": {...}, "objects": [{"id", "team", "alliance"}], "frames": {cache index: {id: {"bbox", "area"}}}}
and overlay JPEGs (mask outlines + names) in data/sam2/<name>_pure/overlay/ for scripts/sam2_pure_post.py.
"""
from __future__ import annotations

import argparse
import gzip
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"tiny": ("sam2.1_hiera_tiny.pt", "t"), "small": ("sam2.1_hiera_small.pt", "s"),
          "base_plus": ("sam2.1_hiera_base_plus.pt", "b+"), "large": ("sam2.1_hiera_large.pt", "l")}
# checkpoints: https://dl.fbaipublicfiles.com/segment_anything_2/092824/<file> -> models/sam2/
ALLIANCE = ["red", "red", "blue", "blue"]
COL = [(50, 50, 235), (150, 150, 255), (235, 120, 30), (255, 210, 150)]   # BGR per robot (R1 R2 B1 B2)
CARRY_S = 2.0            # a robot whose mask vanished longer ago than this isn't carried into the next chunk
# --reprompt (with --non-overlap mem): a robot squeezed out by the one-object-per-pixel rule shrinks
# to a sliver instead of finding its robot again; give it a free YOLO box instead
SHRINK = 0.35            # mask below this x its usual size (slow average over healthy frames) = squeezed out / lost
BAD_FRAMES = 2           # ... for this many frames in a row
REF_EMA = 0.97           # usual size: average over ~2 s of healthy frames (robots look bigger near the camera)
GATE_PX, GATE_PX_S = 120, 500   # the YOLO box must be within this of where the robot was last healthy (+ per second lost)
REPROMPT_COOLDOWN_S = 0.5
# --strict (with --reprompt): two more ways a mask counts as lost
#  - off a robot: for OFF_S its mask has matched no YOLO box while some YOLO box is matched by no mask
#    (it slid onto a pole / a person's leg and kept a "healthy" size there)
#  - wrong plate: PLATE_N plate reads of the other alliance on its box within PLATE_WIN_S and none of its own
#    (a blue robot's mask that took over a red robot)
# and three rules for picking its new box (so a red and a blue robot that crash don't swap names)
#  - a "wrong plate" robot never gets back the box it sits on (it would re-take it while that frame's plate is unread)
#  - its thief: an other-alliance robot whose own box showed more of this alliance's plates than its own in the
#    window is re-prompted together with it, so the two can swap boxes
#  - a jump further than GATE_PX needs the box's plate read as the robot's own alliance
OFF_S = 1.5
PLATE_N, PLATE_WIN_S = 3, 3.0
# (1) one plate read is enough for "wrong plate" when the squeezed robot of the other alliance sits against it
# (a blue mask can take a red robot while the red mask shrinks to a sliver beside it); (2) the "swap" partner
# is only the nearest other-alliance robot that looks involved (so a bystander touching another robot isn't
# swapped); (3) wrong plate also when the other alliance's reads outnumber its own 3:1; (4) a robot bad
# for HIDE_FRAMES in a row (lost, a sliver riding another robot, off the field) isn't written to the output
HIDE_FRAMES = 15
THIEF_PX = 250
# (5) bloated: the mask also took a goal on the floor - its box > BLOAT x the YOLO box it holds,
# that YOLO box inside it, for BLOAT_S -> re-prompt from the YOLO box
BLOAT, BLOAT_S = 2.0, 1.0
# --looks (with --reprompt): partners can't be told apart by plate colour, and when two touch SAM 2 may
# carry their names off on the wrong robots. Each robot keeps DINOv2 crops of
# itself from clean frames (touching nobody); when two partners touch, their last LOOK_PRE crops (within
# LOOK_PRE_S s) are frozen; once apart, their first LOOK_POST crops are compared with them:
#   d = [sim(A, B before) + sim(B, A before)] - [sim(A, A before) + sim(B, B before)]
# d > LOOK_SWAP_D and neither robot clearly against it (each side > LOOK_SIDE) -> swap their names (re-prompt
# each on the other's box). A fixed start-of-match gallery doesn't work (robots look different after auto).
LOOK_EVERY = 3                      # a crop every 3rd frame (~0.2 s)
LOOK_NEAR_PX, LOOK_CLEAN_PX = 15, 4
LOOK_PRE, LOOK_PRE_S, LOOK_POST, LOOK_POST_S = 10, 20.0, 4, 4.0
LOOK_SWAP_D, LOOK_SIDE = 0.10, -0.05
# Piles: when PILE_N+ robots touch (masks within
# PILE_PX, chained), a YOLO box covers several robots and its plate can't be pinned on one of them - the plate
# and thief rules would re-prompt names onto the wrong robots there. In a pile and for PILE_HOLD_S after it,
# plate reads aren't recorded and only "small/lost" re-prompts happen.
PILE_N, PILE_PX, PILE_HOLD_S = 3, 15, 1.0
# --looks also vets re-prompt boxes: a box whose crop looks more like the robot's partner than like itself
# (by LOOK_VETO, both galleries >= 3 crops) isn't given to it.
LOOK_VETO = 0.05
DINO_SIZE = 224                     # DINOv2 input: crop padded to a square, ImageNet mean / std
DINO_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
DINO_STD = np.array([0.229, 0.224, 0.225], np.float32)
# --veto-all (default on): ... more like ANY of the other 3 robots (a red robot's plate can show inside a blue
# robot's YOLO box, so the plate gate alone would let it through).
# --cross-swap (default on): the after-contact swap check (LOOK_SWAP_D) for every pair, not only partners.
# Split: a mask can leave a piece on a goal it drove past and keep it (box from the goal to the robot) while
# its area barely grows, so "bloated" doesn't fire. A second mask piece of SPLIT_MIN_PX+ more than
# SPLIT_GAP_PX away from the main (largest) piece for SPLIT_S -> re-prompt on the main piece's box.
SPLIT_GAP_PX, SPLIT_MIN_PX, SPLIT_S, SPLIT_DS = 60, 400, 1.0, 4
# Plate leaks: next to another robot one plate lands in both padded YOLO boxes
# (analyze gives a plate to every box it is in), so a correct robot can read the other alliance's colour, be
# called "wrong plate", denied its own box and hidden for seconds.
# --show-wrong-plate (default on): a robot hidden while "wrong plate" is still written to the output. Nothing
# else changes (looks and the keeper see it hidden as before, re-prompts identical), so no cascade.
# --veto-max-s (default VETO_MAX_S): a robot vetoed that long in a row gets its box anyway - its own gallery is
# probably stale.
# --plate-iso (off by default): the main "wrong plate" rule counts only plate reads taken while the robot
# stands alone (its mask
# PLATE_CLEAR_PX+ from every other mask, its YOLO box touching no other box). A "wrong plate" read in contact
# can be needed to win back a robot whose body was taken.
PLATE_CLEAR_PX = 10
VETO_MAX_S = 3.0
# --off-field (default on): a robot hidden behind the scoreboard graphic can slide onto a person outside the
# field. If every YOLO box has an owner, "off a robot" never fires: the mask counts as healthy, moves its last
# place there and fills its gallery with the person - and when the real robot comes out the veto keeps it away.
# "off the field": no YOLO box under the mask for OFF_S and its foot > OFF_FIELD_MM outside the walls. It is
# bad and hidden at once, and its crops since it last sat on a YOLO box leave the gallery (Looks.forget_drifted).
FIELD_HALF_MM, OFF_FIELD_MM, FIELD_FIT_MM = 1829.0, 300.0, 60.0
# --plate-looks: "wrong plate" (and its thief's "swap") doesn't count while the robot's own box looks like itself by
# more than LOOK_VETO - next to another robot plates leak, and robots on their own bodies were exchanged.
# --snap (output only): a mask (almost) inside a YOLO box that no other mask shares is written as that box - SAM 2
# sometimes keeps only a part of the robot.
# Both default on.
SNAP_INSIDE, SNAP_OTHER, SNAP_GROW = 0.9, 0.2, 6.0


def box_iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def field_map(frames: list[dict]) -> np.ndarray | None:
    """Box foot px -> field mm, fitted to the cache's own detections (px, xy); None if they don't fit one map."""
    pts = [(d["px"], d["xy"]) for f in frames for d in f["dets"] or [] if d.get("px")]
    if len(pts) < 50:
        return None
    px, xy = (np.array([p[i] for p in pts], np.float64) for i in (0, 1))
    H, _ = cv2.findHomography(px, xy, cv2.RANSAC, 30.0)
    if H is None:
        return None
    err = np.linalg.norm(cv2.perspectiveTransform(px[None], H)[0] - xy, axis=1)
    return H if float(np.median(err)) <= FIELD_FIT_MM else None


def outside_mm(H: np.ndarray, box) -> float:
    """How far the box's foot lies outside the field walls, mm (negative = inside)."""
    xy = cv2.perspectiveTransform(np.array([[[(box[0] + box[2]) / 2, box[3]]]], np.float64), H)[0, 0]
    return float(np.abs(xy).max()) - FIELD_HALF_MM


def snap_boxes(rec: dict[str, dict], dets: list[dict] | None, alliance: list[str]) -> dict[str, dict]:
    """rec with the boxes of masks that fill only a part of their YOLO box replaced by that box (--snap)."""
    out = dict(rec)
    for r, s in rec.items():
        b, fits = s["bbox"], []
        for d in dets or []:
            y = d.get("box")
            if not y or d["conf"] < 0.35 or frac_inside(b, y) < SNAP_INSIDE:
                continue
            if d.get("ally") and d["ally"] != alliance[int(r)]:
                continue
            if any(q != r and max(frac_inside(o["bbox"], y), box_iou(o["bbox"], y)) > SNAP_OTHER for q, o in rec.items()):
                continue
            if (y[2] - y[0]) * (y[3] - y[1]) > SNAP_GROW * max((b[2] - b[0]) * (b[3] - b[1]), 1):
                continue
            fits.append(y)
        if len(fits) == 1:
            y = fits[0]
            box = [round(v) for v in (min(b[0], y[0]), min(b[1], y[1]), max(b[2], y[2]), max(b[3], y[3]))]
            if box != list(b):
                out[r] = {**s, "bbox": box, "mask_bbox": b}
    return out


def find_seed(frames: list[dict], states: dict, meta: dict) -> tuple[int, dict[int, list]] | None:
    """First frame after auto starts with 4 clean YOLO boxes that the YOLO tracker named all 4."""
    for k, f in enumerate(frames):
        if f["t"] < meta["start"] or not f["dets"]:
            continue
        bx = [d for d in f["dets"] if d.get("box") and d["conf"] >= 0.4]
        if len(bx) != 4 or any(box_iou(p["box"], q["box"]) > 0 for i, p in enumerate(bx) for q in bx[i + 1:]):
            continue
        st = states.get(f["i"])
        if not st:
            continue
        named = {}
        for rid, r in enumerate(st["robots"]):
            for d in bx:
                if r["obs"] and r["x"] is not None and abs(r["x"] - d["xy"][0]) < 1 and abs(r["y"] - d["xy"][1]) < 1:
                    named[rid] = d["box"]
        if len(named) == 4:
            return k, named
    return None


def summarize(masks: torch.Tensor) -> list[dict | None]:
    """bbox + area of each mask in (n, H, W) bool, on the GPU (one small copy back instead of n full masks)."""
    n, H, W = masks.shape
    rows, cols = masks.any(2), masks.any(1)
    ah, aw = torch.arange(H, device=masks.device), torch.arange(W, device=masks.device)
    st = torch.stack([masks.flatten(1).sum(1),
                      torch.where(cols, aw, W).min(1).values, torch.where(rows, ah, H).min(1).values,
                      torch.where(cols, aw, -1).max(1).values, torch.where(rows, ah, -1).max(1).values], 1).tolist()
    return [None if a < 30 else {"bbox": [x0, y0, x1, y1], "area": a} for a, x0, y0, x1, y1 in st]


def split_parts(masks: torch.Tensor) -> list[list | None]:
    """Per mask: the main (largest) piece's box if another piece of SPLIT_MIN_PX+ lies more than SPLIT_GAP_PX
    from it, else None. Works on a SPLIT_DS-times smaller copy (one small transfer per frame)."""
    s = SPLIT_DS
    small = torch.nn.functional.max_pool2d(masks[:, None].float(), s, s)[:, 0].to(torch.uint8).cpu().numpy()
    out = []
    for m in small:
        n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        comps = [st[i] for i in range(1, n) if st[i][4] * s * s >= SPLIT_MIN_PX]
        if len(comps) < 2:
            out.append(None)
            continue
        main = max(comps, key=lambda c: c[4])
        mb = [main[0] * s, main[1] * s, (main[0] + main[2]) * s, (main[1] + main[3]) * s]
        far = False
        for c in comps:
            if c is main:
                continue
            cb = [c[0] * s, c[1] * s, (c[0] + c[2]) * s, (c[1] + c[3]) * s]
            gap = max(cb[0] - mb[2], mb[0] - cb[2], cb[1] - mb[3], mb[1] - cb[3])
            far = far or gap > SPLIT_GAP_PX
        out.append(mb if far else None)
    return out


class Prefetch:
    """Decodes the frames SAM 2 will need, in order, on a background thread (one sequential pass over the
    video instead of a seek per frame), at most AHEAD frames ahead of the oldest one still wanted."""
    AHEAD = 600
    MAX_BAD = 30        # failed reads in a row before the video counts as unreadable

    def __init__(self, path: str, want: list[int]):
        self.want, self.got, self.low = want, {}, 0
        self.err, self.n_bad = None, 0
        self.cv = threading.Condition()
        self.th = threading.Thread(target=self._run, args=(path,), daemon=True)
        self.th.start()

    def _run(self, path: str) -> None:
        # The capture is released, a failed read is counted (a run of
        # MAX_BAD failed reads in a row = the video is truncated/unreadable -> error instead of black frames that
        # SAM 2 would silently track as "lost"), and an exception here is handed to get() instead of hanging it.
        cap, pos, bad = cv2.VideoCapture(path), 0, 0
        try:
            for n, i in enumerate(self.want):
                with self.cv:
                    self.cv.wait_for(lambda: n - self.low < self.AHEAD)
                if i < pos or i - pos > 300:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    pos = i
                while pos < i:
                    cap.grab()
                    pos += 1
                ok, img = cap.read()
                pos += 1
                bad = 0 if ok else bad + 1
                self.n_bad += 0 if ok else 1
                if bad > self.MAX_BAD:
                    raise RuntimeError(f"video unreadable from frame {i} ({bad} reads failed in a row): {path}")
                with self.cv:
                    self.got[n] = img if ok else np.zeros((720, 1280, 3), np.uint8)
                    self.cv.notify_all()
        except BaseException as e:
            with self.cv:
                self.err = e
                self.cv.notify_all()
        finally:
            cap.release()
            if self.n_bad:
                print(f"Prefetch: {self.n_bad} frame(s) could not be read (black frames used)", flush=True)

    def get(self, n: int) -> np.ndarray:
        with self.cv:
            self.cv.wait_for(lambda: n in self.got or self.err is not None)
            if n not in self.got:
                raise RuntimeError("frame reader failed") from self.err
            return self.got[n]

    def release_before(self, n: int) -> None:
        with self.cv:
            for j in [j for j in self.got if j < n]:
                del self.got[j]
            self.low = n
            self.cv.notify_all()


class FrameStack:
    """A chunk's frames for SAM 2's inference state: uint8 BGR on the GPU, resized + normalised when the model
    asks for a frame (replaces writing JPEGs and init_state reading them back)."""

    def __init__(self, imgs: list[np.ndarray], size: int, device):
        self.raw = torch.from_numpy(np.stack(imgs)).to(device)
        self.size, self.h, self.w = size, imgs[0].shape[0], imgs[0].shape[1]
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]

    def __len__(self) -> int:
        return self.raw.shape[0]

    def __getitem__(self, i: int) -> torch.Tensor:
        x = self.raw[i].flip(-1).permute(2, 0, 1).float().div_(255)[None]
        x = torch.nn.functional.interpolate(x, (self.size, self.size), mode="bicubic", antialias=True, align_corners=False)[0]
        return (x - self.mean) / self.std


def draw_overlay(path: str, img: np.ndarray, masks: dict[int, np.ndarray], rec: dict, teams: list[str], prompts: list[dict], title: str) -> None:
    for rid, m in masks.items():
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, COL[rid], 2)
        x0, y0 = rec[str(rid)]["bbox"][:2]
        cv2.putText(img, teams[rid], (x0, max(15, y0 - 6)), 0, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, teams[rid], (x0, max(15, y0 - 6)), 0, 0.6, COL[rid], 2, cv2.LINE_AA)
    for e in prompts:
        x0, y0, x1, y1 = e["box"]
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 3)
        cv2.putText(img, f"re-prompt {teams[e['robot']]} ({e.get('why', '')})", (x0, y1 + 18), 0, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, title, (12, 30), 0, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def frac_inside(a, b) -> float:
    """Share of box a that lies inside box b."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1])
    return inter / area if area > 0 else 0.0


class Keeper:
    """Watches each robot's mask size; when one has been squeezed out / lost for BAD_FRAMES, picks a
    YOLO box nobody healthy holds (right alliance if its plate was read, near where it was last
    healthy) to re-prompt it with."""

    def __init__(self, alliance: list[str], strict: bool = False):
        self.alliance = alliance
        self.strict = strict
        self.on_t: dict[int, float] = {}                       # last time the mask sat on a YOLO box
        self.plates: dict[int, list[tuple[float, bool, bool]]] = {}  # (t, plate colour == own alliance, read alone)
        self.plate_iso = False
        self.plate_looks = False                        # --plate-looks
        self.field: np.ndarray | None = None            # --off-field: field_map()
        self.veto_max_s, self.veto_since = 0.0, {}      # --veto-max-s: a veto streak longer than this is ignored
        self.why: dict[int, str] = {}
        self.ref: dict[int, float] = {}
        self.last: dict[int, tuple[list, float]] = {}
        self.nbad: dict[int, int] = {}
        self.cur: dict[int, dict | None] = {}
        self.last_prompt: dict[int, float] = {}
        self.log: list[dict] = []
        self.forced: dict[int, list] = {}                      # robot -> box to re-prompt on next frame (Looks)
        self.bloat_t: dict[int, float] = {}                    # since when the mask is much bigger than its YOLO box
        self.pile_t: dict[int, float] = {}                     # last time the robot was in a pile (PILE_N+ touching)
        self.judge = None                                      # Looks.judge(img, robot, boxes) -> per box: like partner - like itself
        self.vetoes: list[dict] = []
        self.split_t: dict[int, float] = {}                    # since when the mask has a far second piece
        self.forced_why: dict[int, str] = {}

    def swap_names(self, a: int, b: int) -> None:
        """Looks found a and b on each other's robots: swap what the keeper knows of them too."""
        for d in (self.ref, self.last, self.nbad, self.plates, self.on_t):
            va, vb = d.get(a), d.get(b)
            for r, v in ((a, vb), (b, va)):
                if v is None:
                    d.pop(r, None)
                else:
                    d[r] = v

    def _pile(self, t: float, rec: dict[int, dict | None]) -> None:
        """Mark robots in a chain of PILE_N+ touching masks (a lost robot counts at its last healthy box for 1 s)."""
        bx = {r: s["bbox"] for r, s in rec.items() if s is not None}
        for r, (b, ts) in self.last.items():
            if r not in bx and t - ts <= 1.0:
                bx[r] = b
        seen = set()
        for r0 in bx:
            if r0 in seen:
                continue
            comp, todo = {r0}, [r0]
            while todo:
                r = todo.pop()
                for q in bx:
                    if q not in comp and near(bx[r], bx[q], PILE_PX):
                        comp.add(q)
                        todo.append(q)
            seen |= comp
            if len(comp) >= PILE_N:
                for r in comp:
                    self.pile_t[r] = t

    def piled(self, t: float, rid: int) -> bool:
        return t - self.pile_t.get(rid, -1e9) <= PILE_HOLD_S

    def _is_itself(self, img, rid: int, rec: dict[int, dict | None]) -> bool:
        """--plate-looks: the box it has now looks clearly more like itself than like any other robot."""
        if not self.plate_looks or self.judge is None or img is None or rec.get(rid) is None:
            return False
        v = self.judge(img, rid, [rec[rid]["bbox"]])
        return bool(v) and v[0] is not None and v[0] < -LOOK_VETO

    def _strict_bad(self, t: float, rec: dict[int, dict | None], dets: list[dict] | None, img=None) -> dict[int, str]:
        self._pile(t, rec)
        boxes = [d for d in (dets or []) if d.get("box") and d["conf"] >= 0.35]
        on: dict[int, int] = {}
        for rid, s in rec.items():
            if s is None:
                continue
            self.on_t.setdefault(rid, t)
            sc = [(max(box_iou(s["bbox"], d["box"]), frac_inside(s["bbox"], d["box"]) - 0.5), j) for j, d in enumerate(boxes)]
            best = max(sc, default=(0.0, -1))
            if best[0] > 0.3:
                on[rid] = best[1]
        unclaimed = any(j not in on.values() for j in range(len(boxes)))
        bad = {}
        for rid, s in rec.items():
            if s is None:
                continue
            if rid in on:
                self.on_t[rid] = t
                d = boxes[on[rid]]
                if d.get("ally") and box_iou(s["bbox"], d["box"]) > 0.5 and not self.piled(t, rid):
                    alone = (all(o is None or not near(s["bbox"], o["bbox"], PLATE_CLEAR_PX) for q, o in rec.items() if q != rid)
                             and all(e is d or (box_iou(d["box"], e["box"]) < 0.05 and not near(d["box"], e["box"], 0))
                                     for e in boxes))
                    self.plates.setdefault(rid, []).append((t, d["ally"] == self.alliance[rid], alone))
                mb, yb = s["bbox"], d["box"]
                if (mb[2] - mb[0]) * (mb[3] - mb[1]) > BLOAT * (yb[2] - yb[0]) * (yb[3] - yb[1]) and frac_inside(yb, mb) > 0.8:
                    self.bloat_t.setdefault(rid, t)
                else:
                    self.bloat_t.pop(rid, None)
            self.plates[rid] = [x for x in self.plates.get(rid, []) if t - x[0] <= PLATE_WIN_S]
            pl = [ok for _, ok, _ in self.plates[rid]]
            pl_alone = [ok for _, ok, alone in self.plates[rid] if alone or not self.plate_iso]
            if (self.field is not None and dets is not None and t - self.on_t[rid] >= OFF_S
                    and outside_mm(self.field, s["bbox"]) > OFF_FIELD_MM):
                bad[rid] = "off the field"
                continue
            if self.piled(t, rid):
                continue                          # in a pile: only "small/lost" (update)
            if unclaimed and t - self.on_t[rid] >= OFF_S:
                bad[rid] = "off a robot"
            elif pl_alone.count(False) >= PLATE_N and pl_alone.count(False) >= 3 * pl_alone.count(True):
                bad[rid] = "wrong plate"
            elif pl.count(False) >= 1 and pl.count(True) == 0 and any(self._squeezed_by(q, rid, rec) for q in rec):
                bad[rid] = "wrong plate"          # took the body of the squeezed robot beside it
            elif rid in self.bloat_t and t - self.bloat_t[rid] >= BLOAT_S:
                bad[rid] = "bloated"
        for rid in [r for r, why in bad.items() if why == "wrong plate" and self._is_itself(img, r, rec)]:
            del bad[rid]
        for rid in [r for r, why in bad.items() if why == "wrong plate"]:
            cands = []
            for q in rec:
                if q in bad or rec[q] is None or self.alliance[q] == self.alliance[rid] or self.piled(t, q):
                    continue
                pq = [ok for tt, ok, _ in self.plates.get(q, []) if t - tt <= PLATE_WIN_S]
                if self._squeezed_by(q, rid, rec) or (pq.count(False) >= 1 and pq.count(False) >= pq.count(True)):
                    a, b = rec[q]["bbox"], rec[rid]["bbox"]
                    dist = float(np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2))
                    if dist <= THIEF_PX:
                        cands.append((dist, q))
            if cands and not self._is_itself(img, min(cands)[1], rec):
                bad[min(cands)[1]] = "swap"
        return bad

    def _squeezed_by(self, q: int, rid: int, rec: dict) -> bool:
        """q (other alliance than rid) is squeezed to a sliver against rid's mask."""
        sq, sr, ref = rec.get(q), rec.get(rid), self.ref.get(q)
        return (q != rid and sq is not None and sr is not None and ref is not None and self.alliance[q] != self.alliance[rid]
                and sq["area"] < SHRINK * ref and near(sq["bbox"], sr["bbox"], 10))

    def hidden(self) -> list[int]:
        return [r for r in range(len(self.alliance)) if self.nbad.get(r, 0) >= HIDE_FRAMES
                or (self.nbad.get(r, 0) and self.why.get(r) == "off the field")]

    def update(self, t: float, rec: dict[int, dict | None], dets: list[dict] | None = None,
               parts: dict[int, list | None] | None = None, img: np.ndarray | None = None) -> None:
        strict_bad = self._strict_bad(t, rec, dets, img) if self.strict else {}
        for rid in range(len(self.alliance)):
            s = rec.get(rid)
            ref = self.ref.get(rid)
            self.cur[rid] = s
            self.why[rid] = strict_bad.get(rid, "small/lost")
            if s is not None and rid not in strict_bad and (ref is None or s["area"] >= SHRINK * ref):
                self.ref[rid] = s["area"] if ref is None else REF_EMA * ref + (1 - REF_EMA) * s["area"]
                self.last[rid] = (s["bbox"], t)
                self.nbad[rid] = 0
            else:
                self.nbad[rid] = self.nbad.get(rid, 0) + 1
            if not self.strict or parts is None:
                continue
            main = parts.get(rid) if s is not None else None
            if main is None:
                self.split_t.pop(rid, None)
            elif (t - self.split_t.setdefault(rid, t) >= SPLIT_S and rid not in self.forced
                  and t - self.last_prompt.get(rid, -1e9) >= REPROMPT_COOLDOWN_S):
                self.forced[rid], self.forced_why[rid] = main, "split"
                self.split_t.pop(rid, None)

    def choose(self, t: float, dets: list[dict] | None, only: set | None = None, dry: bool = False,
               img: np.ndarray | None = None) -> dict[int, list]:
        got: dict[int, list] = {}
        if self.forced and not dry:
            for r in [r for r in self.forced if only is None or r in only]:
                got[r] = self.forced.pop(r)
                self.last_prompt[r] = t
                self.on_t[r], self.plates[r] = t, []
                self.bloat_t.pop(r, None)
                self.log.append({"t": round(t, 2), "robot": r, "why": self.forced_why.pop(r, "looks"), "box": [round(v) for v in got[r]],
                                 "lost_s": 0.0, "dist_px": 0})
        want = [r for r in range(len(self.alliance)) if self.nbad.get(r, 0) >= BAD_FRAMES and r in self.last
                and (only is None or r in only) and r not in got
                and t - self.last_prompt.get(r, -1e9) >= REPROMPT_COOLDOWN_S]
        if not dry:
            for r in [r for r in self.veto_since if r not in want]:
                self.veto_since.pop(r, None)
        if not want or not dets:
            return got
        held = [self.cur[r]["bbox"] for r in range(len(self.alliance)) if r not in want and self.cur.get(r)]
        free = [d for d in dets if d.get("box") and d["conf"] >= 0.35
                and all(box_iou(d["box"], b) < 0.2 and frac_inside(d["box"], b) < 0.5 for b in held)]
        pairs = []
        for r in want:
            (b, t_seen) = self.last[r]
            c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            gate = GATE_PX + GATE_PX_S * (t - t_seen)
            mine = self.cur.get(r)["bbox"] if self.cur.get(r) and self.why.get(r) in ("wrong plate", "swap") else None
            for j, d in enumerate(free):
                if d.get("ally") and d["ally"] != self.alliance[r]:
                    continue
                if mine is not None and (box_iou(d["box"], mine) > 0.3 or frac_inside(d["box"], mine) > 0.6):
                    continue        # the box it is wrongly sitting on
                dist = float(np.linalg.norm(np.array([(d["box"][0] + d["box"][2]) / 2, (d["box"][1] + d["box"][3]) / 2]) - c))
                if self.strict and dist > GATE_PX and d.get("ally") != self.alliance[r]:
                    continue        # far jump without its own plate seen
                if dist <= gate:
                    pairs.append((dist, r, j))
        if self.judge is not None and img is not None and pairs and not dry:
            veto = set()
            for r in {r for _, r, _ in pairs}:
                if self.veto_max_s and t - self.veto_since.setdefault(r, t) > self.veto_max_s:
                    continue                  # vetoed for too long: its own gallery is probably stale - let it in
                js = [j for _, q, j in pairs if q == r]
                v = self.judge(img, r, [free[j]["box"] for j in js])
                for j, x in zip(js, v or []):
                    if x is not None and x > LOOK_VETO:
                        veto.add((r, j))
                        self.vetoes.append({"t": round(t, 2), "robot": r, "box": [round(q) for q in free[j]["box"]], "partner_minus_self": round(x, 3)})
            pairs = [p for p in pairs if (p[1], p[2]) not in veto]
            for r in [r for r in self.veto_since if r not in {q for q, _ in veto}]:
                self.veto_since.pop(r, None)  # not vetoed this frame: the streak is over
        used = set()
        for dist, r, j in sorted(pairs):
            if r in got or j in used:
                continue
            got[r], _ = free[j]["box"], used.add(j)
            if dry:
                continue
            self.last_prompt[r] = t
            self.on_t[r], self.plates[r] = t, []
            self.bloat_t.pop(r, None)
            self.ref.pop(r, None)     # learn its size afresh: a size learnt from a blob it had ridden would make
            self.nbad[r] = 0          # its real (smaller) body count as "small" and stay hidden
            self.log.append({"t": round(t, 2), "robot": r, "why": self.why.get(r, "small/lost"), "box": [round(v) for v in free[j]["box"]],
                             "lost_s": round(t - self.last[r][1], 2), "dist_px": round(dist)})
        return got


def near(a, b, g: float) -> bool:
    return not (a[2] + g < b[0] or b[2] + g < a[0] or a[3] + g < b[1] or b[3] + g < a[1])


def dino_prep(img, box, pad=0.05):
    """A robot's box (+pad) as a DINOv2 input tensor (3, DINO_SIZE, DINO_SIZE); None for a crop under 8 px."""
    x0, y0, x1, y1 = [float(v) for v in box]
    px, py = pad * (x1 - x0), pad * (y1 - y0)
    H, W = img.shape[:2]
    c = img[int(max(0, y0 - py)):int(min(H, y1 + py)), int(max(0, x0 - px)):int(min(W, x1 + px))]
    if c.shape[0] < 8 or c.shape[1] < 8:
        return None
    s = DINO_SIZE / max(c.shape[:2])
    r = cv2.resize(c, (max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((DINO_SIZE, DINO_SIZE, 3), 127, np.uint8)
    y, x = (DINO_SIZE - r.shape[0]) // 2, (DINO_SIZE - r.shape[1]) // 2
    canvas[y:y + r.shape[0], x:x + r.shape[1]] = r
    return ((canvas[:, :, ::-1].astype(np.float32) / 255.0 - DINO_MEAN) / DINO_STD).transpose(2, 0, 1)


class Looks:
    """--looks: partner swap check by appearance around each contact (see LOOK_* above)."""

    def __init__(self, alliance: list[str], keeper: Keeper):
        self.prep, self.keeper = dino_prep, keeper
        self.alliance, self.veto_all = alliance, False
        self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).cuda().eval()
        self.pairs = [tuple(r for r in range(len(alliance)) if alliance[r] == a) for a in dict.fromkeys(alliance)]
        self.hist: dict[int, list[tuple[float, np.ndarray]]] = {r: [] for r in range(len(alliance))}
        self.cpairs = list(self.pairs)        # pairs checked for a swap after contact (--cross-swap: all 6)
        self.st = {p: {"state": "free"} for p in self.pairs}
        self.n = 0
        self.log: list[dict] = []

    def _embed(self, img: np.ndarray, boxes: dict[int, list]) -> dict[int, np.ndarray]:
        xs = {r: self.prep(img, b) for r, b in boxes.items()}
        xs = {r: x for r, x in xs.items() if x is not None}
        if not xs:
            return {}
        with torch.autocast("cuda", dtype=torch.float16):
            e = self.model(torch.from_numpy(np.stack(list(xs.values()))).cuda()).float()
        e = torch.nn.functional.normalize(e, dim=1).cpu().numpy()
        return dict(zip(xs, e))

    @staticmethod
    def _sim(q: list, g: list) -> float:
        """mean over q of the mean of its 5 best cosine similarities in g."""
        sim = np.array(q) @ np.array(g).T
        return float(np.sort(sim, axis=1)[:, -min(5, sim.shape[1]):].mean())

    def _gallery(self, q: int) -> list:
        S = self.st[next(p for p in self.pairs if q in p)]
        return S["pre"][q] if S["state"] != "free" else [e for _, e in self.hist[q][-LOOK_PRE:]]

    def judge(self, img: np.ndarray, r: int, boxes: list[list]) -> list[float | None] | None:
        """Keeper re-prompt veto: per box, sim(crop, partner's gallery) - sim(crop, r's gallery) (--veto-all: the
        most alike of the other 3 robots instead of only the partner). Galleries: the crops frozen when the pair
        started touching if it is touching now, else the latest clean crops."""
        pair = next(p for p in self.pairs if r in p)
        others = [q for q in range(len(self.alliance)) if q != r] if self.veto_all else [pair[0] if pair[1] == r else pair[1]]
        gal = {q: self._gallery(q) for q in [r, *others]}
        others = [q for q in others if len(gal[q]) >= 3]
        if len(gal[r]) < 3 or not others:
            return None
        e = self._embed(img, dict(enumerate(boxes)))
        return [max(self._sim([e[j]], gal[q]) for q in others) - self._sim([e[j]], gal[r]) if j in e else None
                for j in range(len(boxes))]

    def forget_drifted(self) -> None:
        """Robots "off the field": drop the crops taken since they last sat on a YOLO box (they show something
        else), also from the crops frozen for a contact that began since."""
        for r, why in self.keeper.why.items():
            if why != "off the field" or not self.keeper.nbad.get(r):
                continue
            t_on = self.keeper.on_t[r]
            self.hist[r] = [(tt, e) for tt, e in self.hist[r] if tt <= t_on]
            for pair, S in self.st.items():
                if r in pair and S["state"] != "free" and S["t0"] > t_on:
                    S["pre"][r] = [e for _, e in self.hist[r][-LOOK_PRE:]]

    def step(self, t: float, overhead: bool, img: np.ndarray, rec: dict) -> None:
        box = {int(r): v["bbox"] for r, v in rec.items() if v["area"] > 300}
        self.forget_drifted()
        self.n += 1
        if overhead and self.n % LOOK_EVERY == 0:
            clean = {r: b for r, b in box.items() if all(not near(b, o, LOOK_CLEAN_PX) for q, o in box.items() if q != r)}
            for r, e in self._embed(img, clean).items():
                self.hist[r].append((t, e))
                self.hist[r] = [(tt, ee) for tt, ee in self.hist[r] if t - tt <= LOOK_PRE_S]
        prompted = {e["robot"] for e in self.keeper.log if abs(e["t"] - t) < 1e-6}
        for a, b in self.cpairs:
            S = self.st[(a, b)]
            touching = a not in box or b not in box or near(box[a], box[b], LOOK_NEAR_PX) or bool(prompted & {a, b})
            if touching:
                if S["state"] == "free":
                    S.update(state="contact", t0=t, pre={r: [e for _, e in self.hist[r][-LOOK_PRE:]] for r in (a, b)})
                elif S["state"] == "post":
                    S["state"] = "contact"            # touching again: keep the crops from before the first touch
                continue
            if S["state"] == "contact":
                S.update(state="post", t1=t)
            if S["state"] != "post":
                continue
            post = {r: [e for tt, e in self.hist[r] if tt >= S["t1"]][:LOOK_POST] for r in (a, b)}
            if min(len(post[a]), len(post[b])) < LOOK_POST and t - S["t1"] < LOOK_POST_S:
                continue
            S["state"] = "free"
            pre = S["pre"]
            if S["t1"] - S["t0"] < 0.3 or min(len(pre[a]), len(pre[b])) < 3 or min(len(post[a]), len(post[b])) < 2:
                continue
            da = self._sim(post[a], pre[b]) - self._sim(post[a], pre[a])
            db = self._sim(post[b], pre[a]) - self._sim(post[b], pre[b])
            swap = da + db > LOOK_SWAP_D and min(da, db) > LOOK_SIDE
            self.log.append({"t0": round(S["t0"], 2), "t1": round(S["t1"], 2), "t": round(t, 2), "robots": [a, b],
                             "d": round(da + db, 3), "da": round(da, 3), "db": round(db, 3), "swap": swap})
            if swap and a in box and b in box:
                self.keeper.forced.update({a: box[b], b: box[a]})
                self.keeper.swap_names(a, b)
                ha = [(tt, e) for tt, e in self.hist[a] if tt >= S["t1"]]     # crops since they parted: the other robot's
                hb = [(tt, e) for tt, e in self.hist[b] if tt >= S["t1"]]
                self.hist[a] = [(tt, e) for tt, e in self.hist[a] if tt < S["t1"]] + hb
                self.hist[b] = [(tt, e) for tt, e in self.hist[b] if tt < S["t1"]] + ha
                print(f"  looks: t={t:.1f}s swap robots {a} and {b} (contact {S['t0']:.1f}-{S['t1']:.1f}s, d {da + db:+.3f})", flush=True)


def box_prompt(pred, st, box) -> dict:
    """A box prompt in the form add_new_points_or_box builds (corner points labelled 2 and 3)."""
    pts = torch.tensor([[[box[0], box[1]], [box[2], box[3]]]], dtype=torch.float32)
    pts = pts / torch.tensor([st["video_width"], st["video_height"]], dtype=torch.float32) * pred.image_size
    return {"point_coords": pts.to(st["device"]), "point_labels": torch.tensor([[2, 3]], dtype=torch.int32, device=st["device"])}


def propagate_exclusive(pred, st, reprompt=None):
    """SAM2VideoPredictor.propagate_in_video (this sam2 version tracks each object on its own,
    batch 1, so ++model.non_overlap_masks_for_mem_enc never fires), plus: once all objects have a
    mask for the frame, every pixel goes to the highest-scoring object and the objects that lost
    pixels get their memory re-encoded from the trimmed mask - the next frames track from that.
    reprompt(fi) -> {obj id: box}: start those objects afresh from a box on frame fi (a new
    conditioning frame, no old memory; its sliver frames are dropped from memory)."""
    pred.propagate_in_video_preflight(st)
    obj_ids = st["obj_ids"]
    n = pred._get_obj_num(st)
    hi = (pred.image_size, pred.image_size)
    for fi in range(st["num_frames"]):
        masks, outs = [], []
        fresh = reprompt(fi) if reprompt and fi > 0 else {}
        for oi in range(n):
            od = st["output_dict_per_obj"][oi]
            if obj_ids[oi] in fresh and fi not in od["cond_frame_outputs"]:
                for f in range(fi - 1, -1, -1):           # its recent sliver frames: out of memory
                    if od["non_cond_frame_outputs"].pop(f, None) is None or f < fi - 30:
                        break
                out, m = pred._run_single_frame_inference(
                    inference_state=st, output_dict=od, frame_idx=fi, batch_size=1, is_init_cond_frame=True,
                    point_inputs=box_prompt(pred, st, fresh[obj_ids[oi]]), mask_inputs=None, reverse=False, run_mem_encoder=True)
                od["cond_frame_outputs"][fi] = out
                outs.append(out)
            elif fi in od["cond_frame_outputs"]:
                out = od["cond_frame_outputs"][fi]
                m = out["pred_masks"].to(st["device"], non_blocking=True)
                outs.append(None)                     # prompt frame: leave its memory alone
            else:
                out, m = pred._run_single_frame_inference(
                    inference_state=st, output_dict=od, frame_idx=fi, batch_size=1, is_init_cond_frame=False,
                    point_inputs=None, mask_inputs=None, reverse=False, run_mem_encoder=True)
                od["non_cond_frame_outputs"][fi] = out
                outs.append(out)
            st["frames_tracked_per_obj"][oi][fi] = {"reverse": False}
            masks.append(m)
        allm = torch.cat(masks, 0)
        if n > 1:
            excl = pred._apply_non_overlapping_constraints(allm)
            for oi, out in enumerate(outs):
                if out is None or not bool(((allm[oi] > 0) & (excl[oi] <= 0)).any()):
                    continue                          # nothing taken away from this object
                hr = torch.nn.functional.interpolate(excl[oi:oi + 1].float(), size=hi, mode="bilinear", align_corners=False)
                feats, pos = pred._run_memory_encoder(st, fi, 1, hr, out["object_score_logits"], False)
                out["maskmem_features"], out["maskmem_pos_enc"] = feats, pos
                out["pred_masks"] = excl[oi:oi + 1].to(st["storage_device"], non_blocking=True)
            allm = excl
        _, video_res = pred._get_orig_video_res_output(st, allm)
        yield fi, obj_ids, video_res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=1, help="every Nth cache frame (the cache is ~15 fps)")
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--non-overlap", choices=["none", "out", "mem"], default="none",
                    help="one object per pixel: out = SAM 2's own option (output masks only), "
                         "mem = also re-encode the trimmed masks into memory (propagate_exclusive)")
    ap.add_argument("--reprompt", action="store_true",
                    help="with --non-overlap mem: a robot squeezed to a sliver / lost gets a free YOLO box again (Keeper)")
    ap.add_argument("--model", choices=list(MODELS), default="tiny")
    ap.add_argument("--no-overlay", action="store_true", help="skip the overlay JPEGs (results JSON only)")
    ap.add_argument("--looks", action="store_true",
                    help="with --reprompt: DINOv2 check after partners touch, swaps their names if each looks like the other")
    ap.add_argument("--veto-all", action=argparse.BooleanOptionalAction, default=True,
                    help="--looks re-prompt veto against all 3 other robots, not only the partner (default on)")
    ap.add_argument("--cross-swap", action=argparse.BooleanOptionalAction, default=True,
                    help="--looks swap check after contact for every pair of robots, not only partners (default on)")
    ap.add_argument("--veto-max-s", type=float, default=VETO_MAX_S,
                    help="--looks: ignore the re-prompt veto for a robot vetoed this long in a row (0 = never)")
    ap.add_argument("--show-wrong-plate", action=argparse.BooleanOptionalAction, default=True,
                    help="--strict: still output a robot hidden while 'wrong plate' (tracking unchanged, output only; default on)")
    ap.add_argument("--off-field", action=argparse.BooleanOptionalAction, default=True,
                    help="--strict: a mask on no YOLO box for 1.5 s and outside the field walls is bad, hidden and out of the gallery (default on)")
    ap.add_argument("--plate-looks", action=argparse.BooleanOptionalAction, default=True,
                    help="--strict --looks: no 'wrong plate' / 'swap' for a robot whose own box looks like itself (default on)")
    ap.add_argument("--snap", action=argparse.BooleanOptionalAction, default=True,
                    help="--strict: write a mask that fills only a part of its YOLO box as that box (output only; default on)")
    ap.add_argument("--plate-iso", action="store_true", help="--strict: 'wrong plate' only from plates read while alone")
    ap.add_argument("--strict", action="store_true",
                    help="with --reprompt: also re-prompt a mask that sits on no YOLO box for 1.5 s while a box "
                         "is free, or whose box shows the other alliance's plate")
    ap.add_argument("--tag", default="", help="suffix for the outputs (sam2_pure<tag>.json, <name>_pure<tag>/)")
    a = ap.parse_args()
    if a.reprompt and a.non_overlap != "mem":
        raise SystemExit("--reprompt needs --non-overlap mem")
    if a.looks and not a.reprompt:
        raise SystemExit("--looks needs --reprompt")
    adir = ROOT / "data" / "analysis" / a.name
    with gzip.open(adir / "dets.json.gz", "rt", encoding="utf-8") as fh:
        frames = json.load(fh)
    meta = json.loads((adir / "tracks.json").read_text())["meta"]
    states = {s["i"]: s for s in json.loads((adir / "states.json").read_text())}
    seed = find_seed(frames, states, meta)
    if seed is None:
        raise SystemExit("no frame with 4 clean, named YOLO boxes")
    k0, boxes = seed
    teams = meta["teams"]
    idxs = [k for k in range(k0, len(frames)) if frames[k]["t"] <= meta["t_end"]][::a.stride]
    print(f"seed at t={frames[k0]['t']:.2f}s, {len(idxs)} frames to {frames[idxs[-1]]['t']:.1f}s", flush=True)

    import sam2.sam2_video_predictor as svp
    from sam2.build_sam import build_sam2_video_predictor
    # init_state(video_path=<FrameStack>): frames come from memory, not a JPEG folder
    svp.load_video_frames = lambda video_path, **kw: (video_path, video_path.h, video_path.w)
    over = [] if a.size == 1024 else [f"++model.image_size={a.size}"]
    if a.non_overlap in ("out", "mem"):
        over.append("++model.non_overlap_masks=true")
    ckpt, cfg = MODELS[a.model]
    dev = torch.device("cuda")
    pred = build_sam2_video_predictor(f"configs/sam2.1/sam2.1_hiera_{cfg}.yaml", str(ROOT / "models" / "sam2" / ckpt), device=dev, hydra_overrides_extra=over)
    work = ROOT / "data" / "sam2" / f"{a.name}_pure{a.tag}"
    (work / "overlay").mkdir(parents=True, exist_ok=True)
    for p in (work / "overlay").glob("*.jpg"):
        p.unlink()
    out: dict = {}
    carry: dict[int, tuple[torch.Tensor, float]] = {}      # robot id -> (last mask, time seen)
    t_start = time.perf_counter()
    tm = {"read": 0.0, "init": 0.0, "track": 0.0, "keeper+overlay": 0.0}
    n_out = 0
    keeper = Keeper(ALLIANCE, strict=a.strict) if a.reprompt else None
    if keeper:
        keeper.plate_iso, keeper.veto_max_s = a.plate_iso, a.veto_max_s
        keeper.field = field_map(frames) if a.off_field else None
        keeper.plate_looks = a.plate_looks
    looks = Looks(ALLIANCE, keeper) if a.looks else None
    if looks:
        keeper.judge = looks.judge
        looks.veto_all = a.veto_all
        if a.cross_swap:
            looks.cpairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
            looks.st = {p: {"state": "free"} for p in looks.cpairs}
    fetch = Prefetch(str(ROOT / meta["video"]), [frames[k]["i"] for k in idxs])
    pool = None if a.no_overlay else ThreadPoolExecutor(4)
    pending: list = []
    c0 = 0
    while c0 < len(idxs):
        seg = idxs[c0:c0 + a.chunk]
        restart = None
        t0 = time.perf_counter()
        fetch.release_before(c0)
        imgs = [fetch.get(c0 + j) for j in range(len(seg))]
        t1 = time.perf_counter()
        tm["read"] += t1 - t0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = pred.init_state(video_path=FrameStack(imgs, pred.image_size, dev))
            if c0 == 0:
                for rid, b in boxes.items():
                    pred.add_new_points_or_box(st, frame_idx=0, obj_id=rid, box=np.array(b, np.float32))
            else:
                t_now = frames[seg[0]]["t"]
                for rid, (m, ts) in carry.items():
                    if t_now - ts <= CARRY_S:
                        pred.add_new_mask(st, frame_idx=0, obj_id=rid, mask=m)
                if keeper:      # robots dropped earlier (lost > CARRY_S): back in if a free YOLO box is near
                    gone = {r for r in range(4) if r not in st["obj_ids"]}
                    for rid, b in keeper.choose(t_now, frames[seg[0]]["dets"], only=gone, img=imgs[0]).items():
                        pred.add_new_points_or_box(st, frame_idx=0, obj_id=rid, box=np.array(b, np.float32))
                if not st["obj_ids"]:
                    print("all robots lost - stopping", flush=True)
                    break
            live = set(st["obj_ids"])
            gone = {r for r in range(4) if r not in live}
            hook = (lambda fi, seg=seg, live=live, imgs=imgs: keeper.choose(frames[seg[fi]]["t"], frames[seg[fi]]["dets"], only=live, img=imgs[fi])) if keeper else None
            prop = propagate_exclusive(pred, st, hook) if a.non_overlap == "mem" else pred.propagate_in_video(st)
            t2 = time.perf_counter()
            tm["init"] += t2 - t1
            for fi, oids, logits in prop:
                k = seg[fi]
                if keeper and gone and fi > 0 and keeper.choose(frames[k]["t"], frames[k]["dets"], only=gone, dry=True):
                    restart = c0 + fi      # a dropped robot has a free YOLO box here: new chunk from this frame
                    break
                masks = (logits > 0.0).squeeze(1)
                stats = summarize(masks)
                t3 = time.perf_counter()
                tm["track"] += t3 - t2
                rec = out.setdefault(str(k), {})
                for rid, m, s in zip(oids, masks, stats):
                    if s:
                        rec[str(rid)] = s
                        carry[rid] = (m, frames[k]["t"])
                shown = {}
                if keeper:
                    parts = dict(zip(oids, split_parts(masks))) if keeper.strict and len(oids) else None
                    keeper.update(frames[k]["t"], {rid: rec.get(str(rid)) for rid in range(4)}, frames[k]["dets"], parts, imgs[fi])
                    for rid in keeper.hidden():
                        if a.show_wrong_plate and keeper.why.get(rid) == "wrong plate" and str(rid) in rec:
                            shown[str(rid)] = rec[str(rid)]
                        rec.pop(str(rid), None)
                if looks:
                    looks.step(frames[k]["t"], bool(frames[k].get("w")), imgs[fi], rec)
                rec.update(shown)          # --show-wrong-plate: output only; looks and the keeper saw it hidden
                if a.snap and a.strict:
                    rec.update(snap_boxes(rec, frames[k]["dets"], ALLIANCE))
                if pool:
                    keep = [j for j, rid in enumerate(oids) if str(rid) in rec]
                    mk = masks[keep].to(torch.uint8).cpu().numpy() if keep else []
                    prompts = [e for e in keeper.log if abs(e["t"] - frames[k]["t"]) < 1e-6] if keeper else []
                    if len(pending) > 64:
                        pending.pop(0).result()
                    pending.append(pool.submit(draw_overlay, str(work / "overlay" / f"{n_out:05d}.jpg"), imgs[fi].copy(),
                                               {oids[j]: mk[n] for n, j in enumerate(keep)}, dict(rec), teams, prompts,
                                               f"SAM 2 only{a.tag}  t={frames[k]['t']:.1f}s  seen {len(rec)}/4"))
                n_out += 1
                t2 = time.perf_counter()
                tm["keeper+overlay"] += t2 - t3
            pred.reset_state(st)
        last = seg[-1] if restart is None else idxs[restart - 1]
        print(f"  chunk to t={frames[last]['t']:.1f}s, robots alive {sorted(rid for rid, (_, ts) in carry.items() if frames[last]['t'] - ts <= CARRY_S)}"
              + (" - restarting to bring back a dropped robot" if restart is not None else ""), flush=True)
        c0 = restart if restart is not None else c0 + len(seg)
    for f in pending:
        f.result()
    secs = time.perf_counter() - t_start
    tm = {k: round(v, 1) for k, v in tm.items()}
    res = {"model": a.model, "size": a.size, "stride": a.stride, "non_overlap": a.non_overlap, "seed": {"cache_index": k0, "t": frames[k0]["t"]},
           "objects": [{"id": rid, "team": teams[rid], "alliance": ALLIANCE[rid]} for rid in range(4)],
           "fps_out": 30.0 / (2 * a.stride), "seconds": round(secs, 1), "timing": tm, "frames": out,
           "strict": a.strict, "looks": looks.log if looks else None, "reprompts": keeper.log if keeper else [],
           "vetoes": keeper.vetoes if keeper else []}
    (adir / f"sam2_pure{a.tag}.json").write_text(json.dumps(res))
    print(json.dumps({"frames": n_out, "seconds": round(secs, 1), "fps": round(n_out / max(secs, 1e-6), 1),
                      "reprompts": len(keeper.log) if keeper else 0, "timing": tm}))

if __name__ == "__main__":
    main()
