"""Keep ML4V5 current: new scripts from the repository, new model files on your Modal storage.

  python -m ml4v5.update              # check both, ask before changing anything
  python -m ml4v5.update --check      # report only
  python -m ml4v5.update --yes        # change without asking
  python -m ml4v5.update --scripts | --models

Scripts: this git checkout is fetched and fast-forwarded when `main` is behind and nothing local is changed.
Models: the newest GitHub release tagged `models-vN` is compared with the Modal volume ml4v5-models (its
.manifest.json). New or changed files are downloaded straight into the volume and checked against their SHA-256;
files the new release no longer has are deleted from it. Nothing is downloaded to this computer.

`python -m ml4v5.analyse` runs the same checks before each match (asking first; the first run fetches the models
without asking, since nothing works without them).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]              # worker/
BRANCH = "main"
API = os.environ.get("ML4V5_RELEASES_API") or "https://api.github.com/repos/teamplay3rr/ml4v5/releases"
TAG_RE = re.compile(r"^models-v(\d+)$")
SHA_RE = re.compile(r"^[a-f0-9]{64}$")


# ------------------------------------------------------------------------------------------------ the release

def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ml4v5-update", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def newest_release() -> tuple[dict | None, str]:
    """({"tag", "assets": [{"name", "url", "size", "sha256"}]}, "") or (None, reason)."""
    try:
        rels = json.loads(_get(API))
    except urllib.error.HTTPError as e:
        why = " (a private repository cannot be read without a token)" if e.code == 404 else ""
        return None, f"GitHub answered {e.code}{why}"
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    best, n = None, -1
    for r in rels if isinstance(rels, list) else []:
        m = TAG_RE.match(str(r.get("tag_name") or ""))
        if m and not r.get("draft") and not r.get("prerelease") and int(m.group(1)) > n:
            best, n = r, int(m.group(1))
    if not best:
        return None, "no models-vN release"
    sums: dict[str, str] = {}
    listed = next((a for a in best.get("assets", []) if a.get("name") == "SHA256SUMS.txt"), None)
    if listed:
        for line in _get(listed["browser_download_url"]).decode("utf-8", "replace").splitlines():
            parts = line.split()
            if len(parts) == 2 and SHA_RE.match(parts[0]):
                sums[parts[1].lstrip("*")] = parts[0]
    assets = []
    for a in best.get("assets", []):
        if a.get("name") == "SHA256SUMS.txt":
            continue
        digest = str(a.get("digest") or "")
        sha = sums.get(a["name"]) or (digest.split(":", 1)[1] if digest.startswith("sha256:") else "")
        if not SHA_RE.match(sha):
            return None, f"{a['name']} has no SHA-256 in the release"
        assets.append({"name": a["name"], "url": a["browser_download_url"], "size": a.get("size", 0), "sha256": sha})
    return {"tag": best["tag_name"], "assets": assets}, ""


# ------------------------------------------------------------------------------------------------ the two parts

def _ask(question: str, default_yes: bool = True) -> bool:
    if not sys.stdin.isatty():
        return False
    hint = "[Y/n]" if default_yes else "[y/N]"
    try:
        ans = input(f"{question} {hint} ").strip().lower()
    except EOFError:
        return False
    return default_yes if not ans else ans in ("y", "yes")


def _git(*args: str) -> subprocess.CompletedProcess:
    # never wait for a password prompt: a repository that needs one is reported as unreachable
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never", "GIT_ASKPASS": ""}
    try:
        return subprocess.run(["git", "-c", "credential.helper=", "-C", str(ROOT), *args], capture_output=True,
                              text=True, env=env, timeout=60, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        return subprocess.CompletedProcess(args, 1, "", str(e))


def scripts_behind() -> tuple[list[str] | None, str]:
    """(new commit lines, "") or (None, why the check could not run)."""
    if _git("rev-parse", "--show-toplevel").returncode != 0:
        return None, "this copy is not a git checkout; download the repository again to update it"
    if _git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip() != BRANCH:
        return None, f"not on {BRANCH}"
    if _git("fetch", "--quiet", "origin", BRANCH).returncode != 0:
        return None, "the repository could not be reached"
    return _git("log", "--oneline", "--no-decorate", f"HEAD..origin/{BRANCH}").stdout.strip().splitlines(), ""


def update_scripts(yes: bool, check: bool) -> bool:
    """True when new scripts were pulled."""
    new, why = scripts_behind()
    if new is None:
        print(f"scripts: not checked ({why})", flush=True)
        return False
    if not new:
        print("scripts: up to date", flush=True)
        return False
    print(f"scripts: {len(new)} new change(s):", flush=True)
    for line in new[:10]:
        print("  " + line, flush=True)
    if check:
        return False
    if _git("status", "--porcelain", "--untracked-files=no").stdout.strip():
        print("scripts: files changed here are in the way; commit or undo them first (git status)", flush=True)
        return False
    if not (yes or _ask("Update the scripts now?")):
        print("scripts: left as they are", flush=True)
        return False
    p = _git("pull", "--ff-only", "--quiet", "origin", BRANCH)
    if p.returncode != 0:
        print("scripts: update failed: " + (p.stderr.strip() or p.stdout.strip()), flush=True)
        return False
    print("scripts: updated", flush=True)
    return True


def update_models(c, yes: bool, check: bool, first_run_auto: bool = False) -> None:
    """Compare the newest release with the Modal volume and sync it (c = scripts/cloud.py, inside app.run())."""
    have = c.models_manifest.remote()
    rel, why = newest_release()
    if rel is None:
        if have is None:
            raise SystemExit(f"models: none on your Modal storage yet, and the release could not be read ({why})")
        print(f"models: {have['tag']} on your Modal storage; newer ones not checked ({why})", flush=True)
        return
    if have and have.get("tag") == rel["tag"] and have.get("files") == {a["name"]: a["sha256"] for a in rel["assets"]}:
        print(f"models: {rel['tag']}, up to date", flush=True)
        return
    have_n = TAG_RE.match(str((have or {}).get("tag") or ""))
    if have_n and int(have_n.group(1)) > int(TAG_RE.match(rel["tag"]).group(1)):
        print(f"models: {have['tag']} on your Modal storage is newer than the release ({rel['tag']}); left as it is",
              flush=True)
        return
    old = (have or {}).get("files") or {}
    new = [a for a in rel["assets"] if old.get(a["name"]) != a["sha256"]]
    gone = [n for n in old if n not in {a["name"] for a in rel["assets"]}]
    mb = sum(a["size"] for a in new) / 1e6
    print(f"models: {rel['tag']} available (on your Modal storage: {(have or {}).get('tag') or 'none'}): "
          f"{len(new)} file(s) to get ({mb:.0f} MB)" + (f", {len(gone)} old file(s) to delete" if gone else ""),
          flush=True)
    if check:
        return
    if not (yes or (first_run_auto and have is None) or _ask("Update the model files on your Modal storage now?")):
        print("models: left as they are", flush=True)
        return
    r = c.sync_models.remote(rel["tag"], rel["assets"])
    print(f"models: {r['tag']} ready ({len(r['downloaded'])} downloaded, {len(r['deleted'])} deleted)", flush=True)


def before_run(c, check: bool = True) -> None:
    """Called by ml4v5.analyse inside app.run(): new model files are offered; the first run fetches them."""
    if check:
        update_models(c, yes=False, check=False, first_run_auto=True)
    elif c.models_manifest.remote() is None:
        update_models(c, yes=True, check=False)


def offer_scripts() -> bool:
    """Called by ml4v5.analyse before the cloud starts (the containers get the scripts as they are then)."""
    return update_scripts(yes=False, check=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="report only, change nothing")
    ap.add_argument("--yes", action="store_true", help="change without asking")
    ap.add_argument("--scripts", action="store_true", help="only the scripts")
    ap.add_argument("--models", action="store_true", help="only the model files")
    a = ap.parse_args(argv)
    both = not (a.scripts or a.models)
    if a.scripts or both:
        update_scripts(a.yes, a.check)
    if a.models or both:
        import modal
        from ml4v5.analyse import cloud
        c = cloud()
        with modal.enable_output(), c.app.run():
            update_models(c, a.yes, a.check)


if __name__ == "__main__":
    main()
