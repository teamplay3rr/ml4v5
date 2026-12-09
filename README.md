# ML4V5: Machine Learning for V5

ML4V5 turns a VEX V5 Robotics Competition match video into a replay you can study: where each robot drove, which
robot is which team, what was stacked on every goal, who held each toggle, and an estimate of the score. It is
built for the 2026-27 game, **Override**.

This repository holds the analysis pipeline (`worker/`), which runs entirely in the cloud. The website that serves
the replays is separate and is not part of this repository.

## How it works

Give ML4V5 a YouTube link to a match. Every step runs in the cloud on [Modal](https://modal.com), each stage in its
own container; your computer only sends the link and receives the finished files.

1. **Downloads the match** with yt-dlp and cuts it to 720p / 30 fps with ffmpeg. For long livestreams it finds the
   match from the broadcast overlay or a timestamp, and reads the match clock with PaddleOCR to find the start of
   autonomous and driver control.
2. **Calibrates the camera** to the field by itself from the 9 goals (a homography to field millimetres), and
   corrects for camera drift. Frames where the broadcast cuts away from the overhead view are marked.
3. **Detects** robots, alliance plates, goals, loaders and toggles with a YOLO model (ONNX Runtime).
4. **Tracks the four robots** through the whole match: a two-way Kalman / Hungarian tracker seeds SAM 2, which
   follows each robot's mask; DINOv2 appearance features help keep identities apart. Plate colour gives the
   alliance, and the plate numbers (read with a PP-OCRv4 recogniser) decide which partner is which. Gaps are filled
   with a drivable path and marked as estimated.
5. **Reads the goals**: a second YOLO model reads the Pins and Cups stacked on each goal, every change is credited
   to the nearest robot, the toggles are decoded from the camera angle, and the alliance scores are rebuilt with
   the game's scoring rules. The broadcast's BONUS / AWP panels are read for the autonomous result, and the
   official score from the RobotEvents API is kept next to the estimate.
6. **Computes team play**: toggle defend / attack attempts, flips, autonomous vs driver points, park, loader cycles
   and the share of time on each part of the field.

## Set-up

You need Python 3.12, [uv](https://docs.astral.sh/uv/), a free [Modal](https://modal.com) account (its free plan
includes monthly credits; every run uses your own) and a [RobotEvents API](https://www.robotevents.com/api/v2) token.

```
cd worker
uv sync                    # the Modal client, and yt-dlp for the download fallback
uv run modal token new     # log in to Modal once
cp .env.example .env       # then add your RobotEvents token
```

The first run builds the two container images (10-20 minutes, once) and copies the model files from the newest
GitHub release onto your Modal storage.

## Analyse a match

```
uv run python -m ml4v5.analyse "https://www.youtube.com/watch?v=<id>"     # one match video
uv run python -m ml4v5.analyse "<livestream link>" --at 1:02:30           # a match inside a livestream
```

The stages, one container each: plan (download, clip, clock, teams, official score), analyze (detection and
calibration, A100), sam2 (SAM 2 tracking, A10G), finish (plate names, rules), stacks (goals and score, L4) and
scouting (team play). The video and the working files stay on the Modal volume `ml4v5-work`, so a run that stops
continues where it stopped when you run the same command again. The finished files come back into
`worker/data/analysis/<match>/` (`tracks.json`, `stacks.json`, `scouting.json`, ...).

```
uv run python -m ml4v5.analyse --confirm <match> --alliance red|blue [--swap]   # fix which robot is which team
uv run python -m ml4v5.analyse --forget <match>                                # delete a match from Modal
uv run python -m ml4v5.analyse --rescore <match>                               # redo stacks + team play from the saved readings
uv run python -m ml4v5.upload <match> --to-dir <folder>                         # the replay files, as plain files
python scripts/stacks_summary.py <match>                                       # the score and every Goal
python scripts/sanity.py <match>                                               # the physics check of the tracks
```

If YouTube refuses the cloud's downloads ("confirm you're not a bot"), ML4V5 retries with other YouTube clients and
fresh containers. If it keeps refusing, your computer downloads the video (for a livestream, only the few minutes
around `--at`), uploads it to your Modal storage and deletes its copy; the analysis still runs in the cloud.

Publishing to a database is optional: `uv sync --extra publish`, plus `SUPABASE_URL` and
`SUPABASE_SERVICE_ROLE_KEY` in `worker/.env`, then `uv run python -m ml4v5.upload <match>`.
`uv run python -m ml4v5.worker` serves a site's request queue the same way: approved requests are analysed in the
cloud and published, and team-name confirmations and removals are applied.

## Keeping it up to date

```
uv run python -m ml4v5.update              # check, then ask before changing anything
uv run python -m ml4v5.update --check      # report only
uv run python -m ml4v5.update --yes        # no questions
```

Scripts are updated with a fast-forward `git pull` of this checkout (on `main`, with nothing changed locally). Model
files come from the newest release tagged `models-vN` and go straight onto your Modal storage: new or changed files
are downloaded and checked against their SHA-256, and files a newer release no longer has are deleted.
`ml4v5.analyse` offers both updates before each run.

## Models

The [GitHub release](https://github.com/teamplay3rr/ml4v5/releases) carries:

- `v6_sam` (robots, plates, goals, loaders, toggles) and `stacks_s10h` (Pins and Cups on a goal): YOLO11 models
  trained for ML4V5, as ONNX and PyTorch files (AGPL-3.0, like the Ultralytics code they were trained with).
  The analysis uses the ONNX files.
- SAM 2.1 Hiera checkpoints (tiny, small, base+), from Meta, Apache-2.0.
- DINOv2 ViT-S/14 weights, from Meta, Apache-2.0.
- PP-OCRv4 text recogniser (ONNX), from PaddleOCR, Apache-2.0.

## Licence

ML4V5 is released under the **GNU Affero General Public License v3.0** (see `LICENSE`).

It builds on these projects, under their own licences:

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics): AGPL-3.0
- [SAM 2](https://github.com/facebookresearch/sam2) code and checkpoints: Apache-2.0
- [DINOv2](https://github.com/facebookresearch/dinov2) code and weights: Apache-2.0
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) and the PP-OCRv4 model: Apache-2.0
- [ONNX Runtime](https://github.com/microsoft/onnxruntime): MIT
- [OpenCV](https://github.com/opencv/opencv): Apache-2.0
- [yt-dlp](https://github.com/yt-dlp/yt-dlp): Unlicense; [FFmpeg](https://ffmpeg.org): LGPL / GPL
- [Supabase Python client](https://github.com/supabase/supabase-py): MIT; [Modal client](https://github.com/modal-labs/modal-client): Apache-2.0

ML4V5 is not affiliated with or endorsed by VEX Robotics or the REC Foundation. Match videos belong to whoever
published them; ML4V5 does not re-host them.

## Credits

Built by [teamplay3rr](https://github.com/teamplay3rr) and [cqw-acq](https://github.com/cqw-acq).
