"""Download a video from a URL (YouTube, etc.) via yt-dlp.

This is the one optional ONLINE step for a job created from a link — it fetches
the source video into the job dir; everything after stays fully local. Uses the
bundled ffmpeg to merge separate video/audio streams.
"""

from __future__ import annotations

from pathlib import Path

from .config import ffmpeg_binary
from .jobs.store import store
from .schemas import Stage

_EXTS = ("mp4", "mkv", "webm", "m4v", "mov", "avi")


def is_url(text: str) -> bool:
    t = (text or "").strip().lower()
    return t.startswith("http://") or t.startswith("https://")


def download_video(job_id: str, url: str, dest_dir: Path) -> Path:
    import yt_dlp  # type: ignore

    dest_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_dir = str(Path(ffmpeg_binary("ffmpeg")).parent)

    def hook(d: dict) -> None:
        status = d.get("status")
        if status == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            got = d.get("downloaded_bytes", 0)
            pct = (got / total * 100.0) if total else 0.0
            store.update(job_id, stage=Stage.download, sub_pct=pct,
                         message=f"Downloading video… {got/1e6:.0f} MB")
        elif status == "finished":
            store.update(job_id, stage=Stage.download, sub_pct=99.0,
                         message="Preparing video…")

    opts = {
        # cap at 1080p, prefer mp4, merge best audio if needed
        "format": "bv*[height<=1080]+ba/b[height<=1080]/b",
        "merge_output_format": "mp4",
        "outtmpl": str(dest_dir / "input.%(ext)s"),
        "ffmpeg_location": ffmpeg_dir,
        "progress_hooks": [hook],
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 3,
        "fragment_retries": 3,
        "restrictfilenames": True,
    }

    store.update(job_id, stage=Stage.download, sub_pct=0.0, message="Starting download…")
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.extract_info(url, download=True)

    for ext in _EXTS:
        p = dest_dir / f"input.{ext}"
        if p.exists() and p.stat().st_size > 0:
            return p
    cands = sorted(dest_dir.glob("input.*"), key=lambda p: p.stat().st_size, reverse=True)
    if cands:
        return cands[0]
    raise RuntimeError("download produced no video file")
