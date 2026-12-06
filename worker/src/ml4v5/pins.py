"""Pin & Cup detection on zoomed crops.

Stacked Pin Halves are ~10-15 px tall in 720p video - too small for the full-frame detector. The
full-frame model finds goals, robots and loaders; a square window around each one is cut out,
upscaled to CROP px and given to a small pin/cup model. Boxes are mapped back to frame pixels and
duplicates from overlapping windows are merged (class-aware NMS).
"""
from __future__ import annotations


import numpy as np

PIN_CLASSES = ["pin_ry", "pin_by", "pin_yy", "pin_rb", "pin_half_red", "pin_half_blue", "pin_half_yellow", "cup"]
CROP = 384                      # model input (px)
ANCHOR_KINDS = ("robot", "goal_center", "goal_neutral", "goal_red", "goal_blue", "loader")
GOAL_WIN, GOAL_BASE_AT = 4.6, 0.86   # goal window = 4.6 x the goal box; base bottom at 86% of its height


def crop_windows(anchors: list[tuple[str, tuple]], W: int, H: int) -> list[tuple[float, float, float]]:
    """Square windows (x0, y0, side) in frame px around goals, robots and loaders.

    Goals: the stack grows upwards in the image, so the window sits mostly above the goal base.
    Robots: centred, a bit larger (held pins stick out). Loaders: centred."""
    out = []
    for kind, (x0, y0, x1, y1) in anchors:
        if kind not in ANCHOR_KINDS:
            continue
        w, h = x1 - x0, y1 - y0
        cx = (x0 + x1) / 2
        if kind.startswith("goal"):
            # The stack grows upwards in the image: base just above the window's bottom edge (at
            # GOAL_BASE_AT of the height), the rest is headroom for tall late-game stacks.
            s = float(np.clip(GOAL_WIN * max(w, h), 190, 460))
            cy = y1 + (1 - GOAL_BASE_AT) * s - s / 2
        elif kind == "robot":
            s = float(np.clip(1.6 * max(w, h), 160, 400))
            cy = (y0 + y1) / 2
        else:
            s = float(np.clip(2.2 * max(w, h), 150, 320))
            cy = (y0 + y1) / 2
        s = min(s, W, H)
        x = float(np.clip(cx - s / 2, 0, W - s))
        y = float(np.clip(cy - s / 2, 0, H - s))
        out.append((x, y, s))
    return out


def _overlap(a: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """IoU and IoMin (intersection / smaller area) of box a against every box in B."""
    iw = np.clip(np.minimum(a[2], B[:, 2]) - np.maximum(a[0], B[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[3], B[:, 3]) - np.maximum(a[1], B[:, 1]), 0, None)
    inter = iw * ih
    A = (a[2] - a[0]) * (a[3] - a[1]); Bs = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / np.maximum(A + Bs - inter, 1e-9), inter / np.maximum(np.minimum(A, Bs), 1e-9)


# Merge thresholds (tuned on whole frames against the labelled frames)
SAME_IOU, SAME_IOMIN, CROSS_IOU, CUT_PENALTY = 0.4, 0.6, 0.5, 0.5


def merge(boxes: np.ndarray, scores: np.ndarray, cls: np.ndarray, cut: np.ndarray,
          same_iou: float = SAME_IOU, same_iomin: float = SAME_IOMIN, cross_iou: float = CROSS_IOU,
          cut_penalty: float = CUT_PENALTY) -> np.ndarray:
    """Merge the detections of overlapping crop windows into one box per object.

    The same Pin/Cup is seen in 2-3 windows (goal + nearby robot + neighbouring goal), sometimes cut
    off at a window edge, and the model may call it two classes (pin_by vs pin_yy). Greedy, best
    first, where boxes cut by their window edge rank lower (`cut_penalty`): a box is dropped if a kept
    box of the same class overlaps it by IoU >= same_iou or mostly contains it (IoMin >= same_iomin),
    or a kept box of another class overlaps it by IoU >= cross_iou."""
    rank = scores * np.where(cut, cut_penalty, 1.0)
    keep: list[int] = []
    for i in np.argsort(-rank):
        if keep:
            K = np.array(keep)
            iou, iomin = _overlap(boxes[i], boxes[K])
            same = cls[K] == cls[i]
            if np.any(same & ((iou >= same_iou) | (iomin >= same_iomin))) or np.any(~same & (iou >= cross_iou)):
                continue
        keep.append(int(i))
    return np.array(sorted(keep), int)


