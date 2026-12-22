"""In-memory job registry with on-disk status mirroring.

Single-user local app, so a process-global dict is plenty. We also write
status.json into the job dir so a job survives a process restart enough to be
listed and its results re-served.
"""

from __future__ import annotations

import json
import threading
from typing import Optional

from ..config import job_dir
from ..schemas import JobStatus, ProgressEvent, Stage
from .events import bus

# Coarse overall-progress weight per stage (sums to ~100). Lets the UI show a
# smooth global bar even though stages vary wildly in cost.
STAGE_WEIGHTS: dict[Stage, float] = {
    Stage.ingest: 4,
    Stage.transcribe: 34,
    Stage.vad: 4,
    Stage.diarize: 14,
    Stage.faces: 14,
    Stage.speaker_face_map: 4,
    Stage.shortlist: 4,
    Stage.score: 12,
    Stage.reframe: 2,
    Stage.render: 8,
}
_STAGE_ORDER = list(STAGE_WEIGHTS.keys())


def _overall_pct(stage: Stage, sub_pct: float) -> float:
    if stage in (Stage.done,):
        return 100.0
    # Download is an optional pre-processing phase (URL jobs), shown on its own
    # 0-100 scale before the pipeline's normal progress begins.
    if stage == Stage.download:
        return round(max(0.0, min(100.0, sub_pct)), 1)
    if stage not in STAGE_WEIGHTS:
        return 0.0
    done = sum(STAGE_WEIGHTS[s] for s in _STAGE_ORDER[: _STAGE_ORDER.index(stage)])
    total = sum(STAGE_WEIGHTS.values())
    return round((done + STAGE_WEIGHTS[stage] * (sub_pct / 100.0)) / total * 100.0, 1)


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, JobStatus] = {}
        self._lock = threading.Lock()

    def create(self, job_id: str, filename: str) -> JobStatus:
        status = JobStatus(job_id=job_id, stage=Stage.queued, filename=filename)
        with self._lock:
            self._jobs[job_id] = status
        self._persist(status)
        return status

    def get(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            s = self._jobs.get(job_id)
        if s is not None:
            return s
        # Fall back to disk (e.g. after a restart).
        path = job_dir(job_id) / "status.json"
        if path.exists():
            try:
                s = JobStatus.model_validate_json(path.read_text("utf-8"))
                with self._lock:
                    self._jobs[job_id] = s
                return s
            except Exception:
                return None
        return None

    def update(
        self,
        job_id: str,
        *,
        stage: Optional[Stage] = None,
        sub_pct: float = 0.0,
        message: str = "",
        error: Optional[str] = None,
        n_clips: Optional[int] = None,
    ) -> None:
        with self._lock:
            s = self._jobs.get(job_id)
            if s is None:
                return
            if stage is not None:
                s.stage = stage
                s.pct = _overall_pct(stage, sub_pct)
            elif message or sub_pct:
                s.pct = _overall_pct(s.stage, sub_pct)
            if message:
                s.message = message
            if error is not None:
                s.error = error
                s.stage = Stage.error
            if n_clips is not None:
                s.n_clips = n_clips
            snapshot = s.model_copy()
        self._persist(snapshot)
        bus.publish(
            ProgressEvent(
                job_id=job_id,
                stage=snapshot.stage,
                pct=snapshot.pct,
                message=snapshot.message,
            )
        )

    def _persist(self, status: JobStatus) -> None:
        d = job_dir(status.job_id)
        d.mkdir(parents=True, exist_ok=True)
        (d / "status.json").write_text(
            json.dumps(status.model_dump(), indent=2), "utf-8"
        )


store = JobStore()
