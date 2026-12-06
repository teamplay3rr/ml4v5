"""Find the broadcast's autonomous result panels ("BONUS", "AWP") with PaddleOCR.
Runs in the analysis image's OCR environment (PaddleOCR, CPU), called by ml4v5.overlay through subprocess.

  scripts/overlay_bonus.py <video> --out <json> --from S --to S [--every 1.5]

Every --every s from --from to --to: PaddleOCR text detection + recognition on the whole frame. Kept per frame:
every "BONUS" / "AWP" box (exact words; the legend lines "Autonomous Bonus" / "Autonomous Win Point" some overlays
show are kept too, flagged legend) and every box that reads as a team number, each with the mean colour (BGR) of
a ring just outside the box = the panel behind the text. ml4v5.overlay decides which alliance each panel
belongs to. Output JSON: {video, size, from, to, every, frames: [{t, hits: [{text, box, conf, ring}]}], seconds}.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

TEAM = re.compile(r"^\d{1,5}[A-Z]?$")


def ring_colour(fr, box, pad):
    import numpy as np
    H, W = fr.shape[:2]
    x0, y0, x1, y1 = box
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    patch = fr[Y0:Y1, X0:X1].astype(float)
    mask = np.ones(patch.shape[:2], bool)
    mask[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    if not mask.any():
        return None
    return [round(float(v), 1) for v in patch[mask].mean(0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="t0", type=float, required=True)
    ap.add_argument("--to", dest="t1", type=float, required=True)
    ap.add_argument("--every", type=float, default=1.5)
    a = ap.parse_args()
    import cv2
    from paddleocr import TextDetection, TextRecognition
    t_start = time.perf_counter()
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    t1 = min(dur - 0.1, a.t1)
    det = TextDetection(model_name="PP-OCRv5_mobile_det", enable_mkldnn=False)   # see clock_ocr.py
    rec = TextRecognition(model_name="en_PP-OCRv5_mobile_rec")
    frames = []
    t = max(0.0, a.t0)
    while t <= t1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, fr = cap.read()
        if not ok:
            break
        hits = []
        for p in det.predict(fr)[0]["dt_polys"]:
            x0, y0 = p.min(0)
            x1, y1 = p.max(0)
            x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1) + 1), min(H, int(y1) + 1)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            q = rec.predict(fr[y0:y1, x0:x1])[0]
            txt, conf = str(q["rec_text"]).strip(), float(q["rec_score"])
            up = txt.upper().replace(" ", "")
            if conf < 0.6:
                continue
            kind = ("bonus" if up == "BONUS" else "awp" if up == "AWP" else
                    "legend" if up in ("AUTONOMOUSBONUS", "AUTONOMOUSWINPOINT") else
                    "team" if TEAM.match(up.replace("O", "0")) and any(c.isdigit() for c in up) else None)
            if kind:
                hits.append({"kind": kind, "text": txt, "box": [x0, y0, x1, y1], "conf": round(conf, 3),
                             "ring": ring_colour(fr, (x0, y0, x1, y1), max(3, (y1 - y0) // 2))})
        frames.append({"t": round(t, 2), "hits": hits})
        t += a.every
    cap.release()
    out = {"video": a.video, "size": [W, H], "from": a.t0, "to": t1, "every": a.every, "frames": frames,
           "seconds": round(time.perf_counter() - t_start, 1)}
    Path(a.out).write_text(json.dumps(out), encoding="utf-8")
    n = sum(1 for f in frames for h in f["hits"] if h["kind"] in ("bonus", "awp"))
    print(json.dumps({"frames": len(frames), "bonus_awp_hits": n, "seconds": out["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
