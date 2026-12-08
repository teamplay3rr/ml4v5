"""ML4V5 cloud analysis: every stage of a match runs in a Modal container; the computer that starts it only sends
the request and receives the finished files. Started by `python -m ml4v5.analyse` (and kept current by
`python -m ml4v5.update`); this file only defines the containers.

Stages of one match, in order, each in its own container:

  plan      download + clip (yt-dlp, ffmpeg), clock OCR, teams and match from RobotEvents, start times,
            official score (ml4v5.add)                                                        CPU
  analyze   detection, calibration, YOLO tracker (ml4v5.analyze), seed for SAM 2               VEX_MODAL_GPU (A100)
  sam2      SAM 2 masks and identities (scripts/sam2_pure.py)                                  VEX_MODAL_SAM2_GPU (A10G)
  finish    plate names, rules, physics report -> tracks.json / states.json (ml4v5.tracking) CPU
  stacks    broadcast BONUS / AWP panels, Pins and Cups per goal, toggles, score (ml4v5.stacks) L4
  scouting  team play (ml4v5.scouting)                                                         CPU

Storage, on the user's Modal account:
  volume ml4v5-work    data/ of every match (the clip, the working files), so no stage uploads the video again
                       and a stopped run continues where it stopped
  volume ml4v5-models  the model files of the newest models-vN release, with .manifest.json (ml4v5.update)

Optional, from worker/.env: VEX_API_TOKEN (RobotEvents: teams, event, official score), passed to the containers
as an ephemeral secret.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
HOME = Path("/root/ml4v5")                       # where the package lives inside the containers (Linux paths)
sys.path[:0] = [str(ROOT / "src"), str(HOME / "src")]
from ml4v5.variants import VARIANT, VARIANTS  # noqa: E402

GPU = os.environ.get("VEX_MODAL_GPU", "A100")
SAM2_GPU = os.environ.get("VEX_MODAL_SAM2_GPU", "A10G")
STACKS_GPU = "L4"
WORK = modal.Volume.from_name("ml4v5-work", create_if_missing=True)
MODELS = modal.Volume.from_name("ml4v5-models", create_if_missing=True)
VOLS = {"/vol": WORK, "/models": MODELS}
PATH = "/root/.deno/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
OCR_MODELS = ("from paddleocr import TextDetection, TextRecognition; "
              "TextDetection(model_name='PP-OCRv5_mobile_det', enable_mkldnn=False); "
              "TextRecognition(model_name='en_PP-OCRv5_mobile_rec')")
CODE = dict(ignore=["**/__pycache__/**"])


def _secret_values() -> dict:
    out = {}
    if os.environ.get("VEX_API_TOKEN"):
        out["VEX_API_TOKEN"] = os.environ["VEX_API_TOKEN"]
    return out


SECRETS = [modal.Secret.from_dict(_secret_values())] if _secret_values() else []

# Detection, OCR, the stack reader and the video tools. PaddleOCR gets its own environment (/opt/ocr) so its
# packages never meet ONNX Runtime's; its two small models are fetched when the image is built.
analysis_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "curl", "unzip", "ca-certificates")
    .run_commands("curl -fsSL https://deno.land/install.sh | sh -s -- -y")      # yt-dlp's YouTube JS runtime
    .pip_install("numpy<2.3", "scipy", "opencv-python-headless", "onnx", "onnxruntime-gpu==1.20.2",
                 "yt-dlp[default]", "imageio-ffmpeg")
    .run_commands("python -m venv /opt/ocr",
                  "/opt/ocr/bin/pip install -q paddlepaddle==3.3.1 paddleocr==3.7.0 opencv-python-headless numpy",
                  f'/opt/ocr/bin/python -c "{OCR_MODELS}"')
    .env({"PATH": PATH, "ML4V5_OCR_PYTHON": "/opt/ocr/bin/python", "PYTHONIOENCODING": "utf-8",
          "PYTHONUTF8": "1"})
    .add_local_dir(ROOT / "src" / "ml4v5", "/root/ml4v5/src/ml4v5", **CODE)
    .add_local_dir(ROOT / "scripts", "/root/ml4v5/scripts", **CODE)
)

# SAM 2 (torch) only. DINOv2's code and weights come with the image (torch.hub, Meta's release).
sam2_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "curl", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy<2.3", "opencv-python-headless", "hydra-core",
                 "iopath", "tqdm", "pillow", "setuptools", "wheel")
    .run_commands("SAM2_BUILD_CUDA=0 pip install --no-build-isolation 'git+https://github.com/facebookresearch/sam2.git'",
                  "python -c \"import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')\"")
    .env({"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
    .add_local_dir(ROOT / "src" / "ml4v5", "/root/ml4v5/src/ml4v5", **CODE)
    .add_local_dir(ROOT / "scripts", "/root/ml4v5/scripts", **CODE)
)

app = modal.App("ml4v5")


# ------------------------------------------------------------------------------------------------ in the containers

def _attach() -> Path:
    """data/ and models/ of the package are the two volumes, so every module reads and writes them unchanged."""
    for name, mount in (("data", "/vol/data"), ("models", "/models")):
        link = HOME / name
        Path(mount).mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.is_dir():
            shutil.rmtree(link)
        link.symlink_to(mount)
    for sub in ("analysis", "samples"):
        (HOME / "data" / sub).mkdir(parents=True, exist_ok=True)
    return HOME


def _sh(cmd: list[str], env: dict | None = None) -> tuple[int, list[str]]:
    """Run a command in the package folder, print its output as it comes, return (exit code, last lines)."""
    full = {**os.environ, "PYTHONPATH": str(HOME / "src"), **(env or {})}
    p = subprocess.Popen(cmd, cwd=str(HOME), env=full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", bufsize=1)
    tail: list[str] = []
    for line in p.stdout:
        line = line.rstrip()
        print(line, flush=True)
        tail = (tail + [line])[-60:]
    return p.wait(), tail


def _py(*args: str) -> list[str]:
    return [sys.executable, *args]


def _need_models() -> None:
    if not Path("/models/.manifest.json").exists():
        raise RuntimeError("the model files are not on your Modal storage yet: run `python -m ml4v5.update`")


def _result(stage: str, rc: int, tail: list[str], **extra) -> dict:
    return {"stage": stage, "ok": rc == 0, "rc": rc, "tail": tail, **extra}


@app.function(image=analysis_image, volumes=VOLS, secrets=SECRETS, cpu=4.0, memory=8192, timeout=3600)
def plan(args: list[str]) -> dict:
    _attach()
    rc, tail = _sh(_py("-m", "ml4v5.add", *args, "--yes"))
    planned = next((line.split() for line in reversed(tail) if line.startswith("PLANNED ")), None)
    if rc != 0 or not planned:
        WORK.commit()
        return _result("plan", rc or 1, tail)
    name = planned[1]
    rc, more = _sh(_py("-m", "ml4v5.add", "--name", name, "--step", "robotevents"))
    sys.path.insert(0, str(HOME / "src"))
    from ml4v5.add import ANALYSIS, first_missing_step
    d = ANALYSIS / name
    nxt = first_missing_step(d, json.loads((d / "add.json").read_text()))
    WORK.commit()
    return _result("plan", rc, tail + more, name=name, next={"tracking": "sam2", "robotevents": "sam2"}.get(nxt, nxt))


@app.function(image=analysis_image, volumes=VOLS, gpu=GPU, cpu=8.0, memory=16384, timeout=3600)
def analyze(name: str) -> dict:
    _attach()
    _need_models()
    rc, tail = _sh(_py("-m", "ml4v5.add", "--name", name, "--step", "analyze"))
    if rc == 0:
        rc, more = _sh(_py("-m", "ml4v5.tracking", name, "--seed"))
        tail += more
    WORK.commit()
    return _result("analyze", rc, tail)


@app.function(image=sam2_image, volumes=VOLS, gpu=SAM2_GPU, cpu=8.0, memory=16384, timeout=7200)
def sam2(name: str, variant: str = VARIANT) -> dict:
    _attach()
    _need_models()
    args, tag = VARIANTS[variant]
    rc, tail = _sh(_py("-u", "scripts/sam2_pure.py", name, *args, "--tag", tag))
    work = HOME / "data" / "sam2" / f"{name}_pure{tag}"
    frames = work / "overlay"
    if rc == 0 and any(frames.glob("*.jpg")):
        fps = json.loads((HOME / "data" / "analysis" / name / f"sam2_pure{tag}.json").read_text())["fps_out"]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frames / "%05d.jpg"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(work / "sam2_overlay.mp4")],
                       check=True)
        shutil.rmtree(frames)                      # the finish stage keeps this video when no frames are left
    WORK.commit()
    return _result("sam2", rc, tail)


@app.function(image=analysis_image, volumes=VOLS, cpu=8.0, memory=16384, timeout=3600)
def finish(name: str, variant: str = VARIANT) -> dict:
    _attach()
    _need_models()
    rc, tail = _sh(_py("-m", "ml4v5.tracking", name, "--variant", variant))
    WORK.commit()
    return _result("finish", rc, tail)


@app.function(image=analysis_image, volumes=VOLS, gpu=STACKS_GPU, cpu=4.0, memory=16384, timeout=3600)
def stacks(name: str) -> dict:
    _attach()
    _need_models()
    rc, tail = _sh(_py("-m", "ml4v5.add", "--name", name, "--step", "stacks"))
    WORK.commit()
    return _result("stacks", rc, tail)


@app.function(image=analysis_image, volumes=VOLS, secrets=SECRETS, cpu=2.0, memory=8192, timeout=1800)
def scouting(name: str) -> dict:
    _attach()
    rc, tail = _sh(_py("-m", "ml4v5.add", "--name", name, "--step", "scouting"))
    WORK.commit()
    return _result("scouting", rc, tail)


# What comes back to the computer: everything the replay, ml4v5.upload and the summary tools read.
RESULT_FILES = ("add.json", "settings.json", "official.json", "calibration.json", "tracks.json", "states.json",
                "stacks.json", "scouting.json", "names_confirmed.json", "overlay.json", "toggle_view.json",
                "plate_names.json")


def _files(name: str) -> dict[str, bytes]:
    d = HOME / "data" / "analysis" / name
    return {f: (d / f).read_bytes() for f in RESULT_FILES if (d / f).is_file()}


@app.function(image=analysis_image, volumes=VOLS, cpu=1.0, memory=2048, timeout=600)
def collect(name: str) -> dict:
    _attach()
    rc, tail = _sh(_py("-m", "ml4v5.add", "--name", name, "--report"))
    return _result("collect", 0, tail, files=_files(name))


@app.function(image=analysis_image, volumes=VOLS, secrets=SECRETS, cpu=2.0, memory=8192, timeout=1800)
def confirm(name: str, alliance: str, swap: bool, run_id: str = "", rev: str = "") -> dict:
    """Which robot of an alliance is which team: swap if asked, re-derive the rules, stacks and team play."""
    _attach()
    cmd = _py("-m", "ml4v5.confirm", name, "--alliance", alliance) + (["--swap"] if swap else [])
    cmd += (["--run-id", run_id] if run_id else []) + (["--rev", rev] if rev else [])
    rc, tail = _sh(cmd)
    if rc == 0:
        rc, more = _sh(_py("-m", "ml4v5.scouting", name))
        tail += more
    WORK.commit()
    return _result("confirm", rc, tail, files=_files(name) if rc == 0 else {})


@app.function(image=analysis_image, volumes=VOLS, secrets=SECRETS, cpu=2.0, memory=8192, timeout=1800)
def rescore(name: str) -> dict:
    """Redo the goal stacks and team play from the saved stack readings (stacks_raw.json.gz, no video pass): after a
    change to the stack rules, the finished matches take it in seconds."""
    _attach()
    rc, tail = _sh(_py("-m", "ml4v5.stacks", name, "--rescore"))
    if rc == 0:
        rc, more = _sh(_py("-m", "ml4v5.scouting", name))
        tail += more
    WORK.commit()
    return _result("rescore", rc, tail, files=_files(name) if rc == 0 else {})


@app.function(image=analysis_image, volumes=VOLS, cpu=1.0, memory=2048, timeout=600)
def forget(name: str) -> dict:
    """Delete a match from the cloud storage: its folder, its SAM 2 work, and its clip when no other match uses it."""
    _attach()
    data = HOME / "data"
    d = data / "analysis" / name
    gone = []
    clip = None
    try:
        clip = json.loads((d / "add.json").read_text()).get("video")
    except (OSError, ValueError):
        pass
    for p in [d, *data.glob(f"analysis/{name}_sam2*"), *data.glob(f"sam2/{name}_pure*")]:
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
            gone.append(str(p.relative_to(HOME)))
    if clip and clip.startswith("data/samples/"):
        users = [a for a in data.glob("analysis/*/add.json") if json.loads(a.read_text()).get("video") == clip]
        if not users:
            stem = Path(clip).name.removesuffix(".mp4")
            for p in data.glob(f"samples/{stem}*"):
                p.unlink(missing_ok=True)
                gone.append(str(p.relative_to(HOME)))
    WORK.commit()
    return {"stage": "forget", "ok": True, "rc": 0, "tail": [f"deleted {g}" for g in gone] or ["nothing to delete"]}


# ------------------------------------------------------------------------------------------------ model files

def _target(name: str) -> Path:
    return Path("/models") / ("sam2" if name.startswith("sam2") else "") / name


@app.function(image=analysis_image, volumes={"/models": MODELS}, cpu=0.25, memory=512, timeout=120)
def models_manifest() -> dict | None:
    p = Path("/models/.manifest.json")
    return json.loads(p.read_text()) if p.exists() else None


@app.function(image=analysis_image, volumes={"/models": MODELS}, cpu=2.0, memory=4096, timeout=3600)
def sync_models(tag: str, assets: list[dict]) -> dict:
    """Make /models hold exactly the release `tag`: download what is new or changed (SHA-256 checked), delete the
    files the release no longer has. assets: [{"name", "url", "size", "sha256"}]."""
    import hashlib
    import urllib.request
    have = models_manifest.local() or {}
    got, kept, deleted = [], [], []
    for a in assets:
        dest = _target(a["name"])
        if dest.exists() and have.get("files", {}).get(a["name"]) == a["sha256"]:
            kept.append(a["name"])
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        h = hashlib.sha256()
        req = urllib.request.Request(a["url"], headers={"User-Agent": "ml4v5-update"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            for chunk in iter(lambda: r.read(1 << 20), b""):
                f.write(chunk)
                h.update(chunk)
        if h.hexdigest() != a["sha256"]:
            tmp.unlink()
            raise RuntimeError(f"{a['name']}: SHA-256 does not match the release; nothing replaced")
        tmp.replace(dest)
        got.append(a["name"])
    wanted = {a["name"] for a in assets}
    for old in (have.get("files") or {}):
        if old not in wanted and _target(old).exists():
            _target(old).unlink()
            deleted.append(old)
    Path("/models/.manifest.json").write_text(json.dumps({"tag": tag, "files": {a["name"]: a["sha256"] for a in assets}},
                                                         indent=1))
    MODELS.commit()
    return {"tag": tag, "downloaded": got, "kept": kept, "deleted": deleted}
