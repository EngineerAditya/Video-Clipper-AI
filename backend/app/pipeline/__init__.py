"""Processing pipeline: ingest -> ... -> render.

`run_pipeline` orchestrates the stages, persisting one JSON artifact per stage
into the job workdir and reporting progress through the JobStore. Stages are
intentionally decoupled: each reads the previous artifact(s) and writes its own,
so we can re-run or debug a single stage in isolation.
"""

from __future__ import annotations

import time
from pathlib import Path

from ..schemas import Stage
from .base import Ctx
from . import (
    ingest,
    transcribe,
    vad,
    diarize,
    faces,
    speaker_face_map,
    shortlist,
    score,
    reframe,
    render,
)

def _skip_speaker_stages(ctx: Ctx) -> None:
    """Fast mode: skip diarization + face detection (the slow CPU stages) and
    write minimal stub artifacts so the rest of the pipeline still runs. The clip
    reframing then falls back to a centered crop."""
    from ..schemas import Diarization, DiarTurn, Faces, MediaMeta

    meta = ctx.load("meta.json", MediaMeta)
    ctx.report(Stage.diarize, 100, "Speakers skipped (fast mode)")
    ctx.save("diarization.json", Diarization(
        num_speakers=1, turns=[DiarTurn(start=0.0, end=meta.duration, speaker="S0")]))
    ctx.report(Stage.faces, 100, "Faces skipped (fast mode)")
    ctx.save("faces.json", Faces(
        fps_sampled=ctx.settings.face_sample_fps,
        src_width=meta.width, src_height=meta.height, tracks=[]))
    print("[pipeline] diarize+faces: skipped (fast mode)", flush=True)


def run_pipeline(job_id: str, input_path: Path, fast: bool = False) -> int:
    """Run all stages. Returns the number of rendered clips."""
    ctx = Ctx(job_id=job_id, input_path=input_path)
    job_t0 = time.time()

    def _stage(stage: Stage, module, message: str):
        ctx.report(stage, 0, message)
        t0 = time.time()
        print(f"[pipeline] {stage.value}: start", flush=True)
        out = module.run(ctx)
        print(f"[pipeline] {stage.value}: done in {time.time() - t0:.1f}s", flush=True)
        return out

    _stage(Stage.ingest, ingest, "Reading media")
    _stage(Stage.transcribe, transcribe, "Transcribing audio")
    _stage(Stage.vad, vad, "Detecting speech")
    if fast:
        _skip_speaker_stages(ctx)
    else:
        # Both are CPU-bound, so keep them sequential (parallel oversubscribes
        # the cores and hides face progress).
        _stage(Stage.diarize, diarize, "Identifying speakers")
        _stage(Stage.faces, faces, "Detecting faces")
    _stage(Stage.speaker_face_map, speaker_face_map, "Mapping speakers to faces")
    _stage(Stage.shortlist, shortlist, "Finding candidate moments")
    _stage(Stage.score, score, "Scoring clips")
    _stage(Stage.reframe, reframe, "Planning reframing")
    result = _stage(Stage.render, render, "Rendering clips") or 0

    print(f"[pipeline] job {job_id} finished in {time.time() - job_t0:.1f}s, {result} clips",
          flush=True)
    return result
