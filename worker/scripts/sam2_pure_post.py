"""After scripts/sam2_pure.py: SAM 2-only result -> a match for the replay on the site + overlay video.

  python scripts/sam2_pure_post.py <analysis name>

* data/analysis/<name>_sam2/tracks.json + states.json: the SAM 2 robots (mask box foot -> field,
  same mapping as YOLO boxes) through the same smoothing as the YOLO tracker, so the replay can show
  both (<name> = YOLO + tracker, <name>_sam2 = SAM 2 only)
* data/sam2/<name>_pure/sam2_overlay.mp4: H.264 video of the SAM 2 mask outlines
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ml4v5.autocal import ground_center  # noqa: E402
from ml4v5.postprocess import build_robots  # noqa: E402
from ml4v5.retrack import load_cache  # noqa: E402
from ml4v5.shots import to_reference  # noqa: E402
from ml4v5.track import ROBOT_HALF_MM  # noqa: E402


def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tag", default="", help="as sam2_pure.py --tag")
    a = ap.parse_args()
    adir = ROOT / "data" / "analysis" / a.name
    res = json.loads((adir / f"sam2_pure{a.tag}.json").read_text())
    frames = load_cache(adir / "dets.json.gz")
    tracks = json.loads((adir / "tracks.json").read_text())
    m = tracks["meta"]
    H = np.array(m["field_H"])
    states = []
    for k, f in enumerate(frames):
        rec = {"i": f["i"], "t": f["t"], "shot": f["shot"], "w": f["w"], "dets": [], "robots": []}
        got = res["frames"].get(str(k), {})
        for rid in range(4):
            s = got.get(str(rid))
            if s is None or not f.get("w"):
                rec["robots"].append({"x": None, "y": None, "obs": False, "on": True})
                continue
            bb = s["bbox"]
            foot = np.array([[(bb[0] + bb[2]) / 2, bb[3]]], float)      # same convention as YOLO boxes
            xy = ground_center(H, to_reference(np.array(f["w"]).reshape(2, 3), foot), ROBOT_HALF_MM)[0]
            rec["robots"].append({"x": round(float(xy[0])), "y": round(float(xy[1])), "obs": True, "on": True})
        states.append(rec)
    roster = [(o["team"], o["alliance"]) for o in res["objects"]]
    out = dict(tracks)
    out["meta"] = dict(m, name=f"{a.name}_sam2{a.tag}", tracking={"mode": "sam2-only", "non_overlap": res.get("non_overlap"), "seed_t": res["seed"]["t"],
                                                          "sam2_seconds": res["seconds"]})
    out["robots"] = build_robots(states, roster, m["t_begin"], m["t_end"], H, tuple(m["frame_size"]))
    out.pop("rules", None)
    odir = ROOT / "data" / "analysis" / f"{a.name}_sam2{a.tag}"
    odir.mkdir(parents=True, exist_ok=True)
    (odir / "tracks.json").write_text(json.dumps(out, separators=(",", ":")))
    (odir / "states.json").write_text(json.dumps(states))
    for r in out["robots"]:
        print(f"  {r['alliance']:4s} {r['team']:7s} SAM 2 mask on overhead frames {r['observed_pct']}%")
    work = ROOT / "data" / "sam2" / f"{a.name}_pure{a.tag}"
    if not any((work / "overlay").glob("*.jpg")) and (work / "sam2_overlay.mp4").exists():
        print("wrote", odir.relative_to(ROOT), "(kept the existing sam2_overlay.mp4 from the SAM 2 stage)")
        return
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-framerate", str(res["fps_out"]), "-i", str(work / "overlay" / "%05d.jpg"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart",
                    str(work / "sam2_overlay.mp4")], check=True)
    print("wrote", odir.relative_to(ROOT), "and", (work / "sam2_overlay.mp4").relative_to(ROOT))


if __name__ == "__main__":
    main()
