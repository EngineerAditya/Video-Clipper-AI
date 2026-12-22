"""Stage 1 - ingest: probe the input and extract 16 kHz mono audio."""

from __future__ import annotations

from ..schemas import MediaMeta, Stage
from .base import Ctx


def _parse_fps(rate: str) -> float:
    try:
        if "/" in rate:
            num, den = rate.split("/")
            den_f = float(den)
            return float(num) / den_f if den_f else 0.0
        return float(rate)
    except Exception:
        return 0.0


def run(ctx: Ctx) -> MediaMeta:
    probe = ctx.ffprobe_json(["-show_format", "-show_streams", str(ctx.input_path)])
    streams = probe.get("streams", [])
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = float(probe.get("format", {}).get("duration", 0.0) or 0.0)
    width = int(vstream.get("width", 0)) if vstream else 0
    height = int(vstream.get("height", 0)) if vstream else 0
    fps = _parse_fps(vstream.get("avg_frame_rate", "0/0")) if vstream else 0.0
    if not fps and vstream:
        fps = _parse_fps(vstream.get("r_frame_rate", "0/0"))

    meta = MediaMeta(
        duration=duration,
        fps=fps or 25.0,
        width=width,
        height=height,
        has_audio=astream is not None,
    )
    ctx.save("meta.json", meta)

    # Extract normalized audio for transcription / VAD / diarization.
    audio_path = ctx.dir / "audio.wav"
    ctx.run_ffmpeg([
        "-i", str(ctx.input_path),
        "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(audio_path),
    ])

    ctx.report(Stage.ingest, 100, f"{duration:.0f}s, {width}x{height} @ {meta.fps:.0f}fps")
    return meta
