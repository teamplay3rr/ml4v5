"""YOLO ONNX detector on ONNX Runtime (CUDA in the analysis image)."""
from __future__ import annotations

import ast
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort


@dataclass
class Detections:
    xyxy: np.ndarray   # (N,4) image px
    conf: np.ndarray   # (N,)
    cls: np.ndarray    # (N,) int

    def of(self, *names: str, names_map: dict[int, str]) -> "Detections":
        ids = [k for k, v in names_map.items() if v in names]
        m = np.isin(self.cls, ids)
        return Detections(self.xyxy[m], self.conf[m], self.cls[m])

    def __len__(self) -> int:
        return len(self.conf)


class Detector:
    def __init__(self, model: Path, conf: float = 0.25, iou: float = 0.5):
        meta = {p.key: p.value for p in onnx.load(str(model), load_external_data=False).metadata_props}
        self.names: dict[int, str] = ast.literal_eval(meta["names"])
        self.sess = ort.InferenceSession(str(model), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        h = inp.shape[2]          # a dynamic export names its dims ("height"): the export size is in the metadata then
        self.size = int(h) if isinstance(h, int) else int(ast.literal_eval(meta["imgsz"])[0])
        self.conf, self.iou = conf, iou
        self._lock = threading.Lock()      # one GPU run at a time
        self.provider = self.sess.get_providers()[0]

    def _letterbox(self, img: np.ndarray):
        h, w = img.shape[:2]
        r = self.size / max(h, w)
        nw, nh = round(w * r), round(h * r)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        # blobFromImage does the same HWC-BGR-uint8 -> NCHW-RGB-float32/255 reshape as a hand-rolled transpose,
        # only faster; this runs on every goal crop of every frame in stacks.
        x = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (self.size, self.size), swapRB=True, crop=False)
        return x, r, left, top

    @property
    def batched(self) -> bool:
        """Whether the model takes several images per run (exported with dynamic=True: batch dim is a name)."""
        return not isinstance(self.sess.get_inputs()[0].shape[0], int)

    def __call__(self, img_bgr: np.ndarray) -> Detections:
        x, r, left, top = self._letterbox(img_bgr)
        with self._lock:
            out = self.sess.run(None, {self.input_name: x})[0][0]      # (4+nc, N)
        return self._decode(out, r, left, top, img_bgr.shape[:2])

    def batch(self, imgs: list[np.ndarray], max_batch: int = 32) -> list[Detections]:
        """Detections per image. A dynamic-batch model runs them in one GPU call per `max_batch` images (one lock
        round-trip instead of one per goal crop); a fixed batch-1 model runs them one by one exactly as __call__
        does, so the result is the same either way."""
        if not self.batched or len(imgs) < 2:
            return [self(im) for im in imgs]
        res: list[Detections] = []
        for k in range(0, len(imgs), max_batch):
            chunk = imgs[k:k + max_batch]
            lb = [self._letterbox(im) for im in chunk]
            with self._lock:
                out = self.sess.run(None, {self.input_name: np.concatenate([x for x, *_ in lb])})[0]
            res += [self._decode(o, r, left, top, im.shape[:2]) for o, (_, r, left, top), im in zip(out, lb, chunk)]
        return res

    def _decode(self, out: np.ndarray, r: float, left: int, top: int, hw: tuple[int, int]) -> Detections:
        boxes, scores = out[:4].T, out[4:].T
        cls = scores.argmax(1)
        conf = scores[np.arange(len(cls)), cls]
        keep = conf >= self.conf
        boxes, conf, cls = boxes[keep], conf[keep], cls[keep]
        if not len(conf):
            return Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))
        cx, cy, w, h = boxes.T
        xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - left) / r
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - top) / r
        H, W = hw
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, W)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, H)
        idx = cv2.dnn.NMSBoxesBatched(
            [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in xyxy],
            conf.tolist(), cls.tolist(), self.conf, self.iou)
        idx = np.array(idx, dtype=int).reshape(-1)
        return Detections(xyxy[idx], conf[idx], cls[idx].astype(int))
