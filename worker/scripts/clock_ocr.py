"""Read the broadcast match clock (and the overlay's other text) from a match video with PaddleOCR.
Runs in the analysis image's OCR environment (PaddleOCR, CPU), called by ml4v5.add through subprocess.

  scripts/clock_ocr.py <video> --out <json> [--from S] [--to S]
        [--locate-every 3] [--every 0.25]

1. locate: every --locate-every s, PaddleOCR text detection + recognition on the whole frame. Boxes whose text
   is a clock (m:ss, ml4v5.clock.parse_clock) are clustered by position; the cluster seen most often (ties:
   the larger text) is the clock. Works wherever the overlay puts it (RobotEvents: bottom right; others top).
2. read: every --every s, recognition only on that box (padded) -> raw reads [t, text, conf].
Output JSON: {video, fps, duration, region [x0,y0,x1,y1] | null, locate: [clock hits], texts: {text: count}
(all overlay text seen while locating: team numbers, match name), reads: [[t, text, conf], ...], seconds}.
ml4v5.clock.find_starts turns the reads into the auto and driver start.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
from ml4v5.clock import parse_clock  # noqa: E402  (pure Python, no main-venv dependencies)


def frames_at(cap, times, fps):
    """Yield (t, frame) for sorted times, decoding forward (grab) and seeking only for long jumps."""
    import cv2
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1      # next read() returns frame pos + 1
    for t in times:
        want = int(round(t * fps))
        if want < pos or want - pos > 90:
            cap.set(cv2.CAP_PROP_POS_FRAMES, want)
            pos = want - 1
        while pos < want - 1:
            if not cap.grab():
                return
            pos += 1
        ok, fr = cap.read()
        if not ok:
            return
        pos += 1
        yield t, fr


def cluster(hits):
    """hits [{box, ...}] -> clusters of boxes whose centres are within ~1 text height."""
    cl = []
    for h in hits:
        x0, y0, x1, y1 = h["box"]
        cx, cy, ht = (x0 + x1) / 2, (y0 + y1) / 2, y1 - y0
        for c in cl:
            if abs(c["cx"] - cx) < max(c["h"], ht) * 1.2 and abs(c["cy"] - cy) < max(c["h"], ht) * 0.8:
                c["hits"].append(h)
                break
        else:
            cl.append({"cx": cx, "cy": cy, "h": ht, "hits": [h]})
    return cl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="t0", type=float, default=0.0)
    ap.add_argument("--to", dest="t1", type=float, default=None)
    ap.add_argument("--locate-every", type=float, default=3.0)
    ap.add_argument("--max-locate", type=int, default=45)
    ap.add_argument("--every", type=float, default=0.25)
    ap.add_argument("--scan-only", action="store_true",
                    help="only the whole-frame pass (every --locate-every s, no cap): overlay texts with their times, "
                         "used to find one match in a video holding several (ml4v5.add --match)")
    a = ap.parse_args()
    import cv2
    from paddleocr import TextDetection, TextRecognition
    t_start = time.perf_counter()
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    t1 = min(dur - 0.1, a.t1 if a.t1 is not None else dur)
    # oneDNN breaks the v5 detector on this paddle build ("ConvertPirAttribute2RuntimeAttribute")
    det = TextDetection(model_name="PP-OCRv5_mobile_det", enable_mkldnn=False)
    rec = TextRecognition(model_name="en_PP-OCRv5_mobile_rec")

    step = a.locate_every if a.scan_only else max(a.locate_every, (t1 - a.t0) / a.max_locate)
    times = [a.t0 + i * step for i in range(int((t1 - a.t0) / step) + 1)]
    texts, hits, text_times = Counter(), [], []
    for t, fr in frames_at(cap, times, fps):
        r = det.predict(fr)[0]
        for p in r["dt_polys"]:
            x0, y0 = p.min(0)
            x1, y1 = p.max(0)
            x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1) + 1), min(H, int(y1) + 1)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            q = rec.predict(fr[y0:y1, x0:x1])[0]
            txt, conf = str(q["rec_text"]).strip(), float(q["rec_score"])
            if conf >= 0.6 and txt:
                texts[txt] += 1
                text_times.append([round(t, 2), txt])
            if conf >= 0.6 and parse_clock(txt) is not None:
                hits.append({"t": round(t, 2), "text": txt, "conf": round(conf, 3), "box": [x0, y0, x1, y1]})
    cl = cluster(hits)
    # the clock changes value; a static "0:15" elsewhere (a field display) is a worse pick than a ticking one
    for c in cl:
        c["values"] = len({parse_clock(h["text"]) for h in c["hits"]})
    cl.sort(key=lambda c: (min(c["values"], 3), len(c["hits"]), c["h"]), reverse=True)
    region = None
    if cl and len(cl[0]["hits"]) >= 3:
        bx = [h["box"] for h in cl[0]["hits"]]
        x0, y0 = min(b[0] for b in bx), min(b[1] for b in bx)
        x1, y1 = max(b[2] for b in bx), max(b[3] for b in bx)
        ph = int(0.3 * (y1 - y0)) + 2
        region = [max(0, x0 - 2 * ph), max(0, y0 - ph), min(W, x1 + 2 * ph), min(H, y1 + ph)]
    reads = []
    if region and not a.scan_only:
        x0, y0, x1, y1 = region
        times = [a.t0 + i * a.every for i in range(int((t1 - a.t0) / a.every) + 1)]
        for t, fr in frames_at(cap, times, fps):
            q = rec.predict(fr[y0:y1, x0:x1])[0]
            reads.append([round(t, 3), str(q["rec_text"]).strip(), round(float(q["rec_score"]), 3)])
    cap.release()
    out = {"video": a.video, "fps": fps, "duration": round(dur, 2), "size": [W, H], "region": region,
           "clusters": [{"cx": round(c["cx"]), "cy": round(c["cy"]), "h": c["h"], "n": len(c["hits"]), "values": c["values"]}
                        for c in cl[:5]],
           "locate": hits, "texts": dict(texts.most_common(200)), "text_times": text_times, "reads": reads,
           "seconds": round(time.perf_counter() - t_start, 1)}
    Path(a.out).write_text(json.dumps(out), encoding="utf-8")
    print(json.dumps({"region": region, "reads": len(reads), "clock_hits": len(hits), "seconds": out["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
