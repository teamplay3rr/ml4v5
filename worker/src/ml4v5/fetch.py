"""The download fallback: when YouTube keeps refusing the cloud, this computer downloads the match video (nothing
else) and uploads it to the cloud storage, where the analysis picks it up as if the cloud had downloaded it.

ml4v5.analyse does this by itself. For a run that does not start here (a site's queue worker in the cloud):

  python -m ml4v5.fetch <YouTube link> [--at <h:mm:ss>]       then run the match again

Only yt-dlp runs here. A livestream piece is cut by stream copy (no re-encoding); the cloud converts the video.
The downloaded file is deleted from this computer once it is uploaded.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

from .add import INFO_KEYS, MULTI_MAX_S, POST_S, PRE_S, sample_name, video_id
from .ingest import parse_timestamp

FORMAT = "bv*[height<=720][ext=mp4]/bv*[height<=720]/b[height<=720]/b"
REMOTE = "/data/samples"                 # data/samples on the ml4v5-work volume


def _opts(**more) -> dict:
    import imageio_ffmpeg
    opts = {"quiet": True, "no_warnings": True, "noprogress": True,
            "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(), **more}
    try:                                 # yt-dlp's JavaScript runtime for YouTube (installed with the project)
        import deno
        opts["js_runtimes"] = {"deno": {"path": deno.find_deno_bin()}}
    except Exception:
        pass
    return opts


def _ydl(opts: dict):
    try:
        import yt_dlp
    except ImportError:
        raise SystemExit("analyse: yt-dlp is missing on this computer. Install the project again (uv sync).")
    return yt_dlp.YoutubeDL(opts)


def fetch_here(link: str, at_text: str | None, volume, *, why: str | None = None) -> bool:
    """Download the match on this computer and upload it to `volume`. False (with the reason printed) when it can't."""
    from yt_dlp.utils import DownloadError, download_range_func
    vid = video_id(link)
    url = f"https://www.youtube.com/watch?v={vid}"
    at = parse_timestamp(at_text) if at_text else None
    print(why or "\nanalyse: YouTube keeps refusing the cloud, so this computer downloads the video (download only; "
          "the analysis still runs in the cloud)", flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="ml4v5-"))
    try:
        try:
            with _ydl(_opts(skip_download=True)) as y:
                info = y.extract_info(url, download=False)
        except DownloadError as e:
            print(f"analyse: this computer can't read the video either: {e}", flush=True)
            return False
        keep = {k: info.get(k) for k in INFO_KEYS}
        dur = keep.get("duration") or 0
        live = keep.get("is_live") or (not dur and keep.get("was_live"))
        uploads = [(tmp / "info.json", f"{REMOTE}/yt_{vid}.info.json")]
        (tmp / "info.json").write_text(json.dumps(keep, indent=1), encoding="utf-8")
        if at is None and (live or dur > MULTI_MAX_S):
            # the cloud stops with "pass the match time with --at": send only what it needs to say so
            print("analyse: this is a livestream: give the match time with --at <h:mm:ss>; only a few minutes around "
                  "it are downloaded", flush=True)
        else:
            name = sample_name(vid, at)
            opts = _opts(format=FORMAT, outtmpl=str(tmp / f"{name}.raw.%(ext)s"), overwrites=True)
            if at is not None:
                opts["download_ranges"] = download_range_func(None, [(max(0.0, at - PRE_S), at + POST_S)])
            t0 = time.perf_counter()
            print(f"analyse: downloading {'the match' if at is None else f'{PRE_S + POST_S:.0f} s around --at'}...",
                  flush=True)
            try:
                with _ydl(opts) as y:
                    y.download([url])
            except DownloadError as e:
                print(f"analyse: this computer can't download the video either: {e}", flush=True)
                return False
            got = [p for p in tmp.glob(f"{name}.raw.*") if p.suffix not in (".part", ".ytdl")]
            if not got:
                print("analyse: yt-dlp gave no file", flush=True)
                return False
            raw = got[0]
            mb = raw.stat().st_size / 1e6
            print(f"analyse: downloaded {mb:.0f} MB in {time.perf_counter() - t0:.0f} s; uploading to the cloud",
                  flush=True)
            uploads.append((raw, f"{REMOTE}/{raw.name}"))
        with volume.batch_upload(force=True) as b:
            for local, remote in uploads:
                b.put_file(str(local), remote)
        print("analyse: uploaded; the cloud continues from here", flush=True)
        return True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)     # nothing stays on this computer


def main(argv: list[str] | None = None) -> None:
    import argparse
    import sys
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("link", help="YouTube link (or video id)")
    ap.add_argument("--at", help="livestreams: the match's timestamp in the video (h:mm:ss or seconds)")
    a = ap.parse_args(argv)
    try:
        import modal
    except ImportError:
        raise SystemExit("fetch: the `modal` package is missing. Install the project (uv sync), then `modal token new`.")
    ok = fetch_here(a.link, a.at, modal.Volume.from_name("ml4v5-work", create_if_missing=True),
                    why="fetch: downloading the video on this computer (download only) for the cloud")
    if ok:
        print("fetch: done. Run the match again (on the site: Run again); the cloud uses this copy.", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
