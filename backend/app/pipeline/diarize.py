"""Stage 4 - diarize: speaker turns via sherpa-onnx OfflineSpeakerDiarization.

Phase 0/1 fallback: single speaker spanning the media. Replaced by real
sherpa-onnx diarization in Phase 2.
"""

from __future__ import annotations

from ..config import DIA_EMBEDDING_ONNX, DIA_SEGMENTATION_ONNX
from ..schemas import Diarization, DiarTurn, MediaMeta, Stage
from .base import Ctx


def _sherpa(ctx: Ctx) -> Diarization:
    import numpy as np
    import sherpa_onnx  # type: ignore
    import wave

    from ..config import COMPUTE_THREADS

    # Cap threads so the desktop window stays responsive on long videos.
    seg = sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
        pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
            model=str(DIA_SEGMENTATION_ONNX)
        ),
        num_threads=COMPUTE_THREADS,
    )
    emb = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(DIA_EMBEDDING_ONNX), num_threads=COMPUTE_THREADS
    )
    # num_clusters=-1 => auto-detect speaker count using the threshold.
    clu = sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=0.5)
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=seg, embedding=emb, clustering=clu
    )
    sd = sherpa_onnx.OfflineSpeakerDiarization(config)

    with wave.open(str(ctx.dir / "audio.wav"), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

    def progress(num_processed: int, num_total: int) -> int:
        if num_total:
            ctx.report(Stage.diarize, min(99.0, num_processed / num_total * 100.0),
                       "Identifying speakers")
        return 0

    try:
        result = sd.process(samples, callback=progress).sort_by_start_time()
    except TypeError:
        # older sherpa-onnx without the progress callback
        result = sd.process(samples).sort_by_start_time()

    turns: list[DiarTurn] = []
    speakers: set[str] = set()
    for turn in result:
        label = f"S{turn.speaker}"
        speakers.add(label)
        turns.append(DiarTurn(start=turn.start, end=turn.end, speaker=label))
    return Diarization(num_speakers=len(speakers), turns=turns)


def _stub(ctx: Ctx) -> Diarization:
    meta = ctx.load("meta.json", MediaMeta)
    return Diarization(num_speakers=1, turns=[DiarTurn(start=0.0, end=meta.duration, speaker="S0")])


def run(ctx: Ctx) -> Diarization:
    try:
        if DIA_SEGMENTATION_ONNX.exists() and DIA_EMBEDDING_ONNX.exists():
            out = _sherpa(ctx)
        else:
            out = _stub(ctx)
    except Exception:
        import traceback
        traceback.print_exc()  # model present but failed -> surface the bug
        out = _stub(ctx)
    ctx.save("diarization.json", out)
    ctx.report(Stage.diarize, 100, f"{out.num_speakers} speaker(s)")
    return out
