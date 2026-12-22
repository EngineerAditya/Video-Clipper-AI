"""Background worker: runs the processing pipeline for a job in a thread.

Single-user local app, so a small thread pool (default 1 concurrent job) is
enough — no Celery/Redis. Each submitted job runs the full pipeline and reports
progress through the JobStore (which fans out to SSE subscribers).
"""

from __future__ import annotations

import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from ..config import job_dir
from ..schemas import Stage
from .store import store


class Worker:
    def __init__(self, max_workers: int = 1) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="clipper")

    def submit(self, job_id: str, input_path: Optional[Path] = None,
               url: Optional[str] = None, fast: bool = False) -> None:
        self._pool.submit(self._run, job_id, input_path, url, fast)

    def _run(self, job_id: str, input_path: Optional[Path], url: Optional[str],
             fast: bool = False) -> None:
        # Imported lazily so importing the worker doesn't drag in heavy backends.
        from ..pipeline import run_pipeline

        try:
            if url:
                from ..download import download_video
                input_path = download_video(job_id, url, job_dir(job_id))
            n_clips = run_pipeline(job_id, input_path, fast=fast)
            store.update(job_id, stage=Stage.done, sub_pct=100.0,
                         message=f"Done — {n_clips} clips", n_clips=n_clips)
        except Exception as exc:  # noqa: BLE001 - surface any failure to the UI
            traceback.print_exc()
            store.update(job_id, error=f"{type(exc).__name__}: {exc}")


worker = Worker()
