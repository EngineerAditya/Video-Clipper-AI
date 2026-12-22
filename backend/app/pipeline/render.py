"""Stage 10 - render: cut each clip, reframe to 9:16, burn captions (ffmpeg).

Single ffmpeg pass per clip: crop (fixed w/h, animated x expression) -> scale to
1080x1920 -> ass caption burn. Encoded with the device-appropriate H.264 encoder.
"""

from __future__ import annotations

from ..schemas import (
    ClipIndex,
    CropPlan,
    RenderedClip,
    ScoredClips,
    Stage,
    Transcript,
)
from . import captions
from .base import Ctx

_EPS = 1e-3


def _x_expr(plan: CropPlan) -> str:
    """Piecewise-linear ffmpeg expression for crop x (left edge) over time t."""
    half = plan.crop_w / 2.0
    max_x = max(0.0, plan.src_width - plan.crop_w)

    def left_of(center_x: float) -> float:
        return min(max(0.0, center_x - half), max_x)

    kfs = sorted(plan.keyframes, key=lambda k: k.t)
    # Cap keyframe count so the ffmpeg expression stays within length limits.
    # (A very chatty clip can otherwise produce hundreds of nested if()s.)
    MAX_KF = 60
    if len(kfs) > MAX_KF:
        step = len(kfs) / MAX_KF
        kfs = [kfs[min(len(kfs) - 1, int(i * step))] for i in range(MAX_KF)]
    # Ensure strictly increasing times.
    cleaned: list[tuple[float, float]] = []
    for k in kfs:
        t = k.t
        if cleaned and t <= cleaned[-1][0]:
            t = cleaned[-1][0] + _EPS
        cleaned.append((t, left_of(k.center_x)))

    if len(cleaned) == 1:
        return f"{cleaned[0][1]:.2f}"

    # Build nested if(): hold before first kf, lerp between, hold after last.
    expr = f"{cleaned[-1][1]:.2f}"  # value after the last keyframe
    for i in range(len(cleaned) - 1, 0, -1):
        t0, x0 = cleaned[i - 1]
        t1, x1 = cleaned[i]
        slope = (x1 - x0) / (t1 - t0)
        seg = f"({x0:.2f}+({slope:.4f})*(t-{t0:.4f}))"
        expr = f"if(lt(t,{t1:.4f}),{seg},{expr})"
    # Before the first keyframe, hold the first value.
    t_first, x_first = cleaned[0]
    expr = f"if(lt(t,{t_first:.4f}),{x_first:.2f},{expr})"
    return expr


def run(ctx: Ctx) -> int:
    clips = ctx.load("scored.json", ScoredClips).items
    tr = ctx.load("transcript.json", Transcript)
    words = tr.all_words()
    s = ctx.settings
    enc = ctx.device.ffmpeg_encoder

    rendered: list[RenderedClip] = []
    for i, clip in enumerate(clips):
        plan = ctx.load(f"crop_{i}.json", CropPlan)
        dur = clip.end - clip.start

        # Captions ASS for this clip.
        ass_text = captions.build_ass(words, clip.start, s.out_width, s.out_height,
                                      lead=s.caption_lead_sec)
        ass_path = ctx.clips_dir / f"{i}.ass"
        ass_path.write_text(ass_text, "utf-8")
        # ffmpeg filter needs the ass path escaped (Windows backslashes/colon).
        ass_arg = str(ass_path).replace("\\", "/").replace(":", "\\:")

        x_expr = _x_expr(plan)
        vf = (
            f"crop={plan.crop_w}:{plan.crop_h}:x='{x_expr}':y=0,"
            f"scale={s.out_width}:{s.out_height}:flags=bicubic,"
            f"setsar=1,"
            f"ass='{ass_arg}'"
        )

        out_file = ctx.clips_dir / f"{i}.mp4"
        args = [
            "-ss", f"{clip.start:.3f}", "-i", str(ctx.input_path), "-t", f"{dur:.3f}",
            "-vf", vf,
            "-c:v", enc, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            str(out_file),
        ]
        try:
            ctx.run_ffmpeg(args)
        except Exception:
            # Fallback: simplest center-crop + scale, no caption (robustness).
            cw, ch = plan.crop_w, plan.crop_h
            x = max(0, (plan.src_width - cw) // 2)
            ctx.run_ffmpeg([
                "-ss", f"{clip.start:.3f}", "-i", str(ctx.input_path), "-t", f"{dur:.3f}",
                "-vf", f"crop={cw}:{ch}:{x}:0,scale={s.out_width}:{s.out_height},setsar=1",
                "-c:v", enc, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                "-movflags", "+faststart", str(out_file),
            ])

        rendered.append(RenderedClip(
            index=i, file=f"clips/{i}.mp4", start=clip.start, end=clip.end,
            title=clip.title or f"Clip {i + 1}", score=clip.score,
            prelim_score=clip.prelim_score, hook=clip.hook, reason=clip.reason,
            text=clip.text, width=s.out_width, height=s.out_height,
        ))
        ctx.report(Stage.render, (i + 1) / max(1, len(clips)) * 100.0,
                   f"Rendered {i + 1}/{len(clips)}")

    index = ClipIndex(job_id=ctx.job_id, clips=rendered)
    ctx.save("clips/index.json", index)
    return len(rendered)
