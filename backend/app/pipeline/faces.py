"""Stage 5 - faces: detect + track faces (YuNet) sampled at a low fps.

Phase 0/1 fallback: no faces (render will center-crop). Replaced by real YuNet
detection + IoU tracking in Phase 2.
"""

from __future__ import annotations

from ..config import FACE_YUNET_ONNX, settings
from ..schemas import FaceBox, Faces, FaceTrack, MediaMeta, Stage
from .base import Ctx


def _iou(a: FaceBox, b: FaceBox) -> float:
    ax2, ay2, bx2, by2 = a.x + a.w, a.y + a.h, b.x + b.w, b.y + b.h
    ix1, iy1 = max(a.x, b.x), max(a.y, b.y)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def _yunet(ctx: Ctx, report: bool = True) -> Faces:
    import cv2  # type: ignore

    from ..config import COMPUTE_THREADS

    # Leave CPU headroom so the desktop window stays responsive on long videos.
    cv2.setNumThreads(COMPUTE_THREADS)
    meta = ctx.load("meta.json", MediaMeta)
    cap = cv2.VideoCapture(str(ctx.input_path))
    if not cap.isOpened():
        raise RuntimeError("cannot open video for face detection")

    detector = cv2.FaceDetectorYN.create(
        str(FACE_YUNET_ONNX), "", (meta.width, meta.height),
        score_threshold=0.6, nms_threshold=0.3, top_k=10,
    )
    sample_fps = settings.face_sample_fps
    step = max(1, int(round((meta.fps or 25.0) / sample_fps)))

    tracks: list[FaceTrack] = []
    next_id = 0
    frame_idx = 0
    while True:
        sample = frame_idx % step == 0
        if sample:
            ok, frame = cap.read()        # full decode only for sampled frames
        else:
            ok = cap.grab()               # skip-decode the rest (much faster)
        if not ok:
            break
        if sample:
            t = frame_idx / (meta.fps or 25.0)
            detector.setInputSize((frame.shape[1], frame.shape[0]))
            _, dets = detector.detect(frame)
            boxes = []
            if dets is not None:
                for d in dets:
                    x, y, w, h, score = float(d[0]), float(d[1]), float(d[2]), float(d[3]), float(d[-1])
                    boxes.append(FaceBox(t=t, x=x, y=y, w=w, h=h, score=score))
            # Greedy IoU association against only RECENT tracks (seen within the
            # last ~2s). Without this bound the loop scans every track ever made,
            # which is O(n^2) over a long video.
            for box in boxes:
                best, best_iou = None, 0.3
                for tr in tracks:
                    if not tr.boxes or tr.boxes[-1].t < t - 2.0:
                        continue
                    iou = _iou(tr.boxes[-1], box)
                    if iou > best_iou:
                        best, best_iou = tr, iou
                if best is None:
                    best = FaceTrack(track_id=next_id)
                    next_id += 1
                    tracks.append(best)
                best.boxes.append(box)
            if report and meta.duration:
                ctx.report(Stage.faces, min(99.0, t / meta.duration * 100.0), f"Faces @ {t:.0f}s")
        frame_idx += 1
    cap.release()
    # Drop ephemeral tracks (likely false positives).
    tracks = [t for t in tracks if len(t.boxes) >= 3]
    return Faces(fps_sampled=sample_fps, src_width=meta.width, src_height=meta.height, tracks=tracks)


def _stub(ctx: Ctx) -> Faces:
    meta = ctx.load("meta.json", MediaMeta)
    return Faces(fps_sampled=settings.face_sample_fps,
                 src_width=meta.width, src_height=meta.height, tracks=[])


def run(ctx: Ctx, report: bool = True) -> Faces:
    try:
        out = _yunet(ctx, report=report) if FACE_YUNET_ONNX.exists() else _stub(ctx)
    except Exception:
        import traceback
        traceback.print_exc()
        out = _stub(ctx)
    ctx.save("faces.json", out)
    if report:
        ctx.report(Stage.faces, 100, f"{len(out.tracks)} face track(s)")
    return out
