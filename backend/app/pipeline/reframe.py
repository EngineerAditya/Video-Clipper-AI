"""Stage 9 - reframe: build a per-clip 9:16 crop trajectory.

For each scored clip we walk the diarization turns inside it, map the active
speaker to a face track, and target the median face-center for that turn. We
emit keyframes that HOLD during a turn and EASE over `transition_sec` on a
speaker change (a snap-cut for very short turns). With no faces/mapping we fall
back to a centered crop.

Keyframe times are relative to the clip start.
"""

from __future__ import annotations

import statistics

from ..schemas import (
    CropKeyframe,
    CropPlan,
    Diarization,
    Faces,
    ScoredClips,
    SpeakerFaceMap,
    Stage,
)
from .base import Ctx


def _crop_dims(src_w: int, src_h: int, out_w: int, out_h: int) -> tuple[int, int]:
    """9:16 crop window: full height, width = h * 9/16 (clamped to source)."""
    target_ar = out_w / out_h
    crop_w = int(round(src_h * target_ar))
    if crop_w >= src_w:
        # Source not wide enough to crop horizontally; keep full width.
        return src_w, src_h
    return crop_w, src_h


def _track_center_x(faces: Faces, track_id: int, start: float, end: float) -> float | None:
    tr = next((t for t in faces.tracks if t.track_id == track_id), None)
    if tr is None:
        return None
    centers = [b.x + b.w / 2.0 for b in tr.boxes if start <= b.t <= end]
    if not centers:
        centers = [b.x + b.w / 2.0 for b in tr.boxes]  # fall back to whole-track
    if not centers:
        return None
    return statistics.median(centers)


def run(ctx: Ctx) -> None:
    clips = ctx.load("scored.json", ScoredClips).items
    faces = ctx.load("faces.json", Faces)
    dia = ctx.load("diarization.json", Diarization)
    spk2face = ctx.load("spk2face.json", SpeakerFaceMap).mapping
    s = ctx.settings

    src_w, src_h = faces.src_width, faces.src_height
    crop_w, crop_h = _crop_dims(src_w, src_h, s.out_width, s.out_height)
    center_default = src_w / 2.0
    max_x = max(0.0, src_w - crop_w)

    def clamp(cx: float) -> float:
        # cx is a face center; convert to crop left, clamp, return as center.
        left = min(max(0.0, cx - crop_w / 2.0), max_x)
        return left + crop_w / 2.0

    have_faces = bool(faces.tracks) and any(v >= 0 for v in spk2face.values())

    for i, clip in enumerate(clips):
        if not have_faces or src_w == crop_w:
            plan = CropPlan(crop_w=crop_w, crop_h=crop_h, src_width=src_w, src_height=src_h,
                            keyframes=[CropKeyframe(t=0.0, center_x=clamp(center_default))],
                            centered_fallback=True)
            ctx.save(f"crop_{i}.json", plan)
            continue

        turns = [t for t in dia.turns if t.end > clip.start and t.start < clip.end]
        turns.sort(key=lambda t: t.start)
        keyframes: list[CropKeyframe] = []
        prev_center = None
        for t in turns:
            tid = spk2face.get(t.speaker, -1)
            cx = _track_center_x(faces, tid, t.start, t.end) if tid >= 0 else None
            target = clamp(cx) if cx is not None else (prev_center if prev_center is not None else clamp(center_default))
            rel_start = max(0.0, t.start - clip.start)
            turn_len = t.end - max(t.start, clip.start)
            if prev_center is None:
                keyframes.append(CropKeyframe(t=0.0, center_x=target))
            elif turn_len < s.snap_cut_below_sec:
                # Snap: hold previous right up to the cut, then jump.
                keyframes.append(CropKeyframe(t=rel_start, center_x=prev_center))
                keyframes.append(CropKeyframe(t=rel_start + 0.05, center_x=target))
            else:
                # hold previous until the turn starts, then ease in.
                keyframes.append(CropKeyframe(t=rel_start, center_x=prev_center))
                keyframes.append(CropKeyframe(t=rel_start + s.transition_sec, center_x=target))
            prev_center = target

        if not keyframes:
            keyframes = [CropKeyframe(t=0.0, center_x=clamp(center_default))]

        plan = CropPlan(crop_w=crop_w, crop_h=crop_h, src_width=src_w, src_height=src_h,
                        keyframes=keyframes, centered_fallback=False)
        ctx.save(f"crop_{i}.json", plan)

    ctx.report(Stage.reframe, 100, f"Planned {len(clips)} crops")
