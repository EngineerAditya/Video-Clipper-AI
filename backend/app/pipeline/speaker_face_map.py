"""Stage 6 - speaker_face_map: assign each diarized speaker to a face track.

Heuristic: for each speaker, pick the face track that is most consistently
present during that speaker's turns (co-occurrence). Lip-activity disambiguation
is added in Phase 3. With no faces, the map is empty and render center-crops.
"""

from __future__ import annotations

from ..schemas import Diarization, Faces, SpeakerFaceMap, Stage
from .base import Ctx


def _track_presence(face_boxes_t: list[float], start: float, end: float) -> int:
    return sum(1 for t in face_boxes_t if start <= t <= end)


def run(ctx: Ctx) -> SpeakerFaceMap:
    dia = ctx.load("diarization.json", Diarization)
    faces = ctx.load("faces.json", Faces)

    mapping: dict[str, int] = {}
    if faces.tracks:
        track_times = {tr.track_id: [b.t for b in tr.boxes] for tr in faces.tracks}
        speakers = sorted({turn.speaker for turn in dia.turns})
        # Score co-occurrence of each (speaker, track) pair.
        for spk in speakers:
            spk_turns = [t for t in dia.turns if t.speaker == spk]
            best_track, best_score = -1, 0
            for track_id, times in track_times.items():
                score = sum(_track_presence(times, t.start, t.end) for t in spk_turns)
                if score > best_score:
                    best_track, best_score = track_id, score
            mapping[spk] = best_track
        # Avoid two speakers collapsing onto the same single track when there
        # are multiple tracks available: if collision, leave the weaker as -1.
        seen: dict[int, str] = {}
        for spk in speakers:
            tid = mapping[spk]
            if tid in seen and len(track_times) > 1:
                mapping[spk] = -1
            else:
                seen[tid] = spk

    out = SpeakerFaceMap(mapping=mapping)
    ctx.save("spk2face.json", out)
    ctx.report(Stage.speaker_face_map, 100,
               f"{sum(1 for v in mapping.values() if v >= 0)}/{len(mapping)} speakers mapped")
    return out
