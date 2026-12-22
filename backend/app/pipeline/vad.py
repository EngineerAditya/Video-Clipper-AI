"""Stage 3 - VAD: voice-activity regions via silero-vad.

Phase 0/1 fallback: treat the whole transcript span as speech. Replaced by
real silero-vad in Phase 2.
"""

from __future__ import annotations

from ..config import VAD_ONNX
from ..schemas import SpeechRegion, Stage, Transcript, Vad
from .base import Ctx


def _silero(ctx: Ctx) -> Vad:
    import numpy as np  # noqa: F401
    import sherpa_onnx  # type: ignore

    from ..config import COMPUTE_THREADS

    # silero-vad shipped via sherpa-onnx VoiceActivityDetector.
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(VAD_ONNX)
    config.sample_rate = 16000
    config.num_threads = COMPUTE_THREADS
    vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=30)

    import wave

    with wave.open(str(ctx.dir / "audio.wav"), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    import numpy as np

    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

    regions: list[SpeechRegion] = []
    window = 512
    for i in range(0, len(samples), window):
        vad.accept_waveform(samples[i : i + window])
        while not vad.empty():
            seg = vad.front
            regions.append(SpeechRegion(start=seg.start / 16000.0,
                                        end=(seg.start + len(seg.samples)) / 16000.0))
            vad.pop()
    vad.flush()
    while not vad.empty():
        seg = vad.front
        regions.append(SpeechRegion(start=seg.start / 16000.0,
                                    end=(seg.start + len(seg.samples)) / 16000.0))
        vad.pop()
    return Vad(regions=regions)


def _stub(ctx: Ctx) -> Vad:
    tr = ctx.load("transcript.json", Transcript)
    regions = [SpeechRegion(start=s.start, end=s.end) for s in tr.segments]
    return Vad(regions=regions)


def run(ctx: Ctx) -> Vad:
    try:
        out = _silero(ctx) if VAD_ONNX.exists() else _stub(ctx)
    except Exception:
        import traceback
        traceback.print_exc()
        out = _stub(ctx)
    ctx.save("vad.json", out)
    ctx.report(Stage.vad, 100, f"{len(out.regions)} speech regions")
    return out
