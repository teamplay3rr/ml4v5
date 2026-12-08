"""Analyse VEX V5 matches in the cloud. Every stage runs on Modal; this computer sends the request and receives
the finished files in worker/data/analysis/<match>/.

  python -m ml4v5.analyse <YouTube link> [--at 1:02:30] [--name <match>] [--teams R1,R2,B1,B2]
      [--match "Qualifier #62"] [--start <s>] [--driver-start <s>]
  python -m ml4v5.analyse --confirm <match> --alliance red|blue [--swap] [--run-id <id>] [--rev <rev>]
  python -m ml4v5.analyse --forget <match>
  python -m ml4v5.analyse --rescore <match>

--confirm  says which robot of an alliance is which team (keep or --swap the two partners); the match is re-scored
           in the cloud and its files come back.
--forget   deletes a match from the cloud storage (its clip too, when no other match uses it).
--rescore  redoes a finished match's goal stacks and team play from its saved stack readings (no video pass, seconds),
           e.g. after new stack rules; its files come back.

Needs a Modal account (the free plan includes monthly credits): `modal token new` once. A run that stops
(network, a refused download) continues where it stopped when the same command is run again. When YouTube keeps
refusing the cloud's download, this computer downloads the video (only that) and uploads it (ml4v5.fetch). Before a run,
new scripts and new model files are offered (ml4v5.update); --no-update-check skips that.
The last line of a successful run is `ADDED <match>`.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # worker/
ANALYSIS = ROOT / "data" / "analysis"
STAGES = ("analyze", "sam2", "finish", "stacks", "scouting")
PLAN_TRIES = 3                                      # a refused YouTube download is retried in a fresh container


STAGE_FUNCTIONS = ("plan", *STAGES, "collect", "confirm", "rescore", "forget", "models_manifest", "sync_models")


def deployed_app() -> str | None:
    """Set (ML4V5_DEPLOYED_APP=<name>) when this runs inside a deployed Modal app that already holds the stages, e.g.
    a site's queue worker on a schedule: the stages are looked up by name instead of starting the app here."""
    return os.environ.get("ML4V5_DEPLOYED_APP") or None


def cloud():
    """scripts/cloud.py, the Modal app (imported from its file: it is not part of the package)."""
    try:
        import modal  # noqa: F401
    except ImportError:
        raise SystemExit("ml4v5: the `modal` package is missing. Install the project (uv sync), then `modal token new`.")
    name = deployed_app()
    if name:
        from types import SimpleNamespace
        fns = {f: modal.Function.from_name(name, f) for f in STAGE_FUNCTIONS}
        return SimpleNamespace(app=None, WORK=modal.Volume.from_name("ml4v5-work"), **fns)
    spec = importlib.util.spec_from_file_location("ml4v5_cloud", ROOT / "scripts" / "cloud.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ml4v5_cloud"] = mod
    spec.loader.exec_module(mod)
    return mod


def write_files(name: str, files: dict[str, bytes]) -> Path:
    d = ANALYSIS / name
    d.mkdir(parents=True, exist_ok=True)
    for f, data in files.items():
        (d / f).write_bytes(data)
    return d


def _failed(r: dict) -> int:
    if deployed_app():                    # the stage's output is not streamed here: show its last lines
        for line in r["tail"][-15:]:
            print(f"{r['stage']}: {line}", flush=True)
    print(f"\nanalyse: the {r['stage']} stage failed (exit {r['rc']}). Run the same command again to continue "
          "from there.", flush=True)
    return r["rc"] or 1


def _refused(r: dict) -> bool:
    return any("not a bot" in line or "YouTube download failed" in line for line in r["tail"])


def run_match(c, a) -> int:
    args = [a.link]
    for flag, v in (("--at", a.at), ("--name", a.name), ("--teams", a.teams), ("--match", a.match),
                    ("--start", a.start), ("--driver-start", a.driver_start)):
        if v:
            args += [flag, v]
    r = None
    for attempt in range(PLAN_TRIES):
        r = c.plan.remote(args)
        if r["ok"] or not _refused(r):
            break
        if attempt + 1 < PLAN_TRIES:
            print(f"analyse: YouTube refused the download; trying again from another container "
                  f"({attempt + 2}/{PLAN_TRIES})", flush=True)
    if not r["ok"] and _refused(r) and not deployed_app():      # a deployed app has no user's computer to fall back on
        from ml4v5.fetch import fetch_here
        if fetch_here(a.link, a.at, c.WORK):
            r = c.plan.remote(args)
    if not r["ok"]:
        return _failed(r)
    name, nxt = r["name"], r["next"]
    if nxt != "done":
        for stage in STAGES[STAGES.index(nxt):]:
            print(f"\n== {stage} ==", flush=True)
            r = getattr(c, stage).remote(name)
            if not r["ok"]:
                return _failed(r)
    r = c.collect.remote(name)
    d = write_files(name, r["files"])
    print(f"\nwrote {len(r['files'])} files to {d}", flush=True)
    print(f"ADDED {name}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("link", nargs="?", help="YouTube link (or video id)")
    ap.add_argument("--at", help="livestreams: the match's timestamp in the video (h:mm:ss)")
    ap.add_argument("--name", help="analysis name (default: built from the event and match)")
    ap.add_argument("--teams", help="R1,R2,B1,B2 (overrides the title/description)")
    ap.add_argument("--match", help="match name, e.g. 'Qualifier #62'")
    ap.add_argument("--start", help="autonomous start in the clip (seconds or m:ss)")
    ap.add_argument("--driver-start", help="driver-control start in the clip")
    ap.add_argument("--confirm", metavar="MATCH", help="confirm the team names of an alliance of MATCH")
    ap.add_argument("--alliance", choices=("red", "blue"))
    ap.add_argument("--swap", action="store_true", help="with --confirm: the two partners are the other way round")
    ap.add_argument("--run-id", default="", help="with --confirm: the tracking run the names were checked on")
    ap.add_argument("--rev", default="", help="with --confirm: the file revision the names were checked on")
    ap.add_argument("--forget", metavar="MATCH", help="delete MATCH from the cloud storage")
    ap.add_argument("--rescore", metavar="MATCH", help="redo MATCH's goal stacks and team play from its saved readings")
    ap.add_argument("--no-update-check", action="store_true", help="do not look for new scripts or model files")
    a = ap.parse_args(argv)
    if sum(bool(x) for x in (a.link, a.confirm, a.forget, a.rescore)) != 1:
        ap.error("give a YouTube link, --confirm MATCH, --rescore MATCH or --forget MATCH")
    if a.confirm and not a.alliance:
        ap.error("--confirm needs --alliance red|blue")

    if deployed_app():                               # the deployed app's code and models are updated by redeploying it
        a.no_update_check = True
    from ml4v5 import update
    if a.link and not a.no_update_check and update.offer_scripts():
        print("analyse: starting again with the new scripts", flush=True)
        args = [x for x in (argv if argv is not None else sys.argv[1:])]
        sys.exit(subprocess.run([sys.executable, "-m", "ml4v5.analyse", *args, "--no-update-check"]).returncode)
    import modal
    c = cloud()
    if c.app is None:
        sys.exit(_run(c, a))
    with modal.enable_output(), c.app.run():
        code = _run(c, a)
    sys.exit(code)


def _run(c, a) -> int:
    from ml4v5 import update
    if a.link:
        if not deployed_app():
            update.before_run(c, check=not a.no_update_check)
        return run_match(c, a)
    if a.confirm:
        r = c.confirm.remote(a.confirm, a.alliance, a.swap, a.run_id, a.rev)
        for line in r["tail"]:
            if line.startswith("{"):          # ml4v5.confirm's result line (the worker reads it)
                print(line, flush=True)
        if r["ok"]:
            write_files(a.confirm, r["files"])
            print(f"CONFIRMED {a.confirm} {a.alliance}", flush=True)
        return r["rc"]
    if a.rescore:
        r = c.rescore.remote(a.rescore)
        for line in r["tail"][-12:]:
            print(f"cloud: {line}", flush=True)
        if r["ok"]:
            write_files(a.rescore, r["files"])
            print(f"RESCORED {a.rescore}", flush=True)
        return r["rc"]
    r = c.forget.remote(a.forget)
    for line in r["tail"]:
        print(f"cloud: {line}", flush=True)
    d = ANALYSIS / a.forget
    if d.is_dir():
        import shutil
        shutil.rmtree(d)
        print(f"deleted {d}", flush=True)
    return 0


if __name__ == "__main__":
    main()
