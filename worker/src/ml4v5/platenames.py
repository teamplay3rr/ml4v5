"""Which robot is which team, read off the number plates.

The tracker knows red from blue, but at the start it hands the two team numbers of an alliance out
arbitrarily. Here every plate crop is scored against just those two numbers: P(number | crop) from a CTC
text recogniser (PP-OCRv4, from rapidocr-onnxruntime). A crop votes only when one number fits it well and
clearly better than the other; the votes of both robots decide the alliance, or nobody does (None).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PAD = 8                 # pixels around the YOLO plate box
FIT, LEAD = -2.5, 1.0   # a vote: mean log-probability per character at least FIT, and LEAD above the other number
MIN_VOTES, SHARE = 2, .8
STOP_LEAD = 4           # enough votes one way: stop reading
ASPECT = 2.2            # plate width / height


def level(crop: np.ndarray, step: int = 15) -> list[np.ndarray]:
    """The crop turned through -90..90 deg, cut to a plate that would give this (axis-aligned) box.
    The other half (upside down) never decides a vote, so it is not tried."""
    h0, w0 = crop.shape[:2]
    w, h = max(w0 - 2 * PAD, 4), max(h0 - 2 * PAD, 4)
    out = []
    for a in range(-90, 91, step):
        c, s = abs(np.cos(np.radians(a))), abs(np.sin(np.radians(a)))
        ph = min(w / (ASPECT * c + s), h / (ASPECT * s + c)) * 1.15
        k = 48 / ph
        wide = int(ASPECT * 48)
        m = cv2.getRotationMatrix2D((w0 / 2, h0 / 2), a, k)
        m[0, 2] += wide / 2 - w0 / 2
        m[1, 2] += 24 - h0 / 2
        out.append(cv2.warpAffine(crop, m, (wide, 48), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    return out


def ctc_logp(logp: np.ndarray, ids: list[int]) -> np.ndarray:
    """log P(ids) for each row of `logp` (batch, time, classes), blank = 0."""
    b, t_n, _ = logp.shape
    ext = [0]
    for i in ids:
        ext += [i, 0]
    n = len(ext)
    a = np.full((b, n), -np.inf)
    a[:, 0] = logp[:, 0, 0]
    a[:, 1] = logp[:, 0, ext[1]]
    for t in range(1, t_n):
        new = a.copy()
        new[:, 1:] = np.logaddexp(new[:, 1:], a[:, :-1])
        for j in range(2, n):
            if ext[j] and ext[j] != ext[j - 2]:
                new[:, j] = np.logaddexp(new[:, j], a[:, j - 2])
        a = new + logp[:, t, ext]
    return np.logaddexp(a[:, -1], a[:, -2])


class PlateReader:
    def __init__(self, model: Path | None = None):
        import onnxruntime as ort
        if model is None:
            import rapidocr_onnxruntime as ro
            model = next((Path(ro.__file__).parent / "models").glob("*rec*.onnx"))
        self.s = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        chars = [""] + self.s.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
        self.ids = {c: i for i, c in enumerate(chars)}

    def fits(self, crop: np.ndarray, numbers: list[str]) -> list[float]:
        """Best mean log-probability per character of each number, over all angles."""
        x = np.stack([im.astype(np.float32).transpose(2, 0, 1) / 127.5 - 1 for im in level(crop)])
        x = np.pad(x, ((0, 0), (0, 0), (0, 0), (0, max(0, 160 - x.shape[3]))))
        lp = np.log(np.maximum(self.s.run(None, {self.s.get_inputs()[0].name: x})[0], 1e-9))
        return [float(ctc_logp(lp, [self.ids[c] for c in n]).max()) / len(n) for n in numbers]


def vote(fits: list[float]) -> int | None:
    """0 / 1: the number the crop shows; None when it is unreadable or fits both."""
    if max(fits) < FIT or abs(fits[0] - fits[1]) < LEAD:
        return None
    return int(fits[1] > fits[0])


def decide(votes: list[tuple[int, int]]) -> bool | None:
    """votes: (robot 0/1 of the alliance by start name, number 0/1 its plate shows).
    False: the start names are right; True: they are swapped; None: not enough readable plates."""
    swap = sum(r != n for r, n in votes)
    best = max(swap, len(votes) - swap)
    if best < MIN_VOTES or best < SHARE * len(votes):
        return None
    return swap > len(votes) - swap


def settled(votes: list[tuple[int, int]]) -> bool:
    swap = sum(r != n for r, n in votes)
    return abs(len(votes) - 2 * swap) >= STOP_LEAD


def owner(plate: np.ndarray, red: bool, boxes: dict[int, list[float]]) -> int | None:
    """The one robot (0, 1 red; 2, 3 blue) whose box holds the plate's centre, if it is of that colour."""
    x, y = (plate[0] + plate[2]) / 2, (plate[1] + plate[3]) / 2
    own = [i for i, b in boxes.items() if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
    return own[0] if len(own) == 1 and (own[0] < 2) == red else None
