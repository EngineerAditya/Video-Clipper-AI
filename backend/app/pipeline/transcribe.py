"""Stage 2 - transcribe: word-level transcript via faster-whisper / mlx-whisper.

Falls back to a synthetic transcript when no Whisper backend/model is available
yet (Phase 0), so the rest of the pipeline and the UI can be exercised offline.
"""

from __future__ import annotations

from ..config import WHISPER_CT2_DIR, WHISPER_MLX_DIR, settings
from ..schemas import Stage, Transcript, TranscriptSegment, Word
from .base import Ctx


def _faster_whisper(ctx: Ctx) -> Transcript:
    from faster_whisper import WhisperModel  # type: ignore

    model = WhisperModel(
        str(WHISPER_CT2_DIR),
        device=ctx.device.ct2_device,
        compute_type=ctx.device.ct2_compute,
    )
    segments_iter, info = model.transcribe(
        str(ctx.dir / "audio.wav"),
        language=settings.whisper_language,
        word_timestamps=True,
        vad_filter=False,
    )
    duration = max(info.duration, 1e-6)
    segs: list[TranscriptSegment] = []
    for seg in segments_iter:
        words = [
            Word(word=w.word, start=w.start, end=w.end, prob=getattr(w, "probability", 1.0) or 1.0)
            for w in (seg.words or [])
        ]
        segs.append(TranscriptSegment(start=seg.start, end=seg.end, text=seg.text.strip(), words=words))
        ctx.report(Stage.transcribe, min(99.0, seg.end / duration * 100.0),
                   f"Transcribed {seg.end:.0f}s")
    return Transcript(language=info.language, segments=segs)


def _mlx_whisper(ctx: Ctx) -> Transcript:
    import mlx_whisper  # type: ignore

    result = mlx_whisper.transcribe(
        str(ctx.dir / "audio.wav"),
        path_or_hf_repo=str(WHISPER_MLX_DIR),
        word_timestamps=True,
        language=settings.whisper_language,
    )
    segs: list[TranscriptSegment] = []
    for seg in result.get("segments", []):
        words = [
            Word(word=w["word"], start=w["start"], end=w["end"], prob=w.get("probability", 1.0))
            for w in seg.get("words", [])
        ]
        segs.append(TranscriptSegment(
            start=seg["start"], end=seg["end"], text=seg["text"].strip(), words=words,
        ))
    return Transcript(language=result.get("language"), segments=segs)


def _stub(ctx: Ctx) -> Transcript:
    """Synthetic transcript so Phase 0 runs without a Whisper model."""
    from ..schemas import MediaMeta

    meta = ctx.load("meta.json", MediaMeta)
    duration = max(meta.duration, 10.0)
    filler = (
        "So here is the thing that nobody really tells you about this topic "
        "and it completely changed how I think about the whole problem".split()
    )
    segs: list[TranscriptSegment] = []
    t = 0.0
    sent_len = 0.45  # seconds per word
    while t < duration:
        words: list[Word] = []
        s0 = t
        for i in range(len(filler)):
            if t >= duration:
                break
            words.append(Word(word=" " + filler[i], start=t, end=t + sent_len, prob=0.9))
            t += sent_len
        if not words:
            break
        text = "".join(w.word for w in words).strip()
        segs.append(TranscriptSegment(start=s0, end=t, text=text + ".", words=words))
    ctx.report(Stage.transcribe, 100, "Synthetic transcript (no Whisper model)")
    return Transcript(language="en", segments=segs)


def run(ctx: Ctx) -> Transcript:
    try:
        if ctx.device.use_mlx and WHISPER_MLX_DIR.exists():
            tr = _mlx_whisper(ctx)
        elif WHISPER_CT2_DIR.exists():
            tr = _faster_whisper(ctx)
        else:
            tr = _stub(ctx)
    except Exception as exc:  # noqa: BLE001
        ctx.report(Stage.transcribe, 100, f"Transcription fallback ({type(exc).__name__})")
        tr = _stub(ctx)
    ctx.save("transcript.json", tr)
    return tr
