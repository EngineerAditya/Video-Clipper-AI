"""Pydantic models: the source of truth for every pipeline artifact and API body.

Each pipeline stage writes one JSON file in the job workdir that validates
against one of these models, so stages stay decoupled and debuggable.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# --- Job / progress ---------------------------------------------------------
class Stage(str, Enum):
    queued = "queued"
    download = "download"
    ingest = "ingest"
    transcribe = "transcribe"
    vad = "vad"
    diarize = "diarize"
    faces = "faces"
    speaker_face_map = "speaker_face_map"
    shortlist = "shortlist"
    score = "score"
    reframe = "reframe"
    render = "render"
    done = "done"
    error = "error"


class JobStatus(BaseModel):
    job_id: str
    stage: Stage = Stage.queued
    pct: float = 0.0                      # overall 0..100
    message: str = ""
    error: Optional[str] = None
    filename: Optional[str] = None
    n_clips: int = 0


class ProgressEvent(BaseModel):
    job_id: str
    stage: Stage
    pct: float
    message: str = ""


# --- Stage artifacts --------------------------------------------------------
class MediaMeta(BaseModel):
    duration: float
    fps: float
    width: int
    height: int
    has_audio: bool = True


class Word(BaseModel):
    word: str
    start: float
    end: float
    prob: float = 1.0


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str
    words: list[Word] = Field(default_factory=list)


class Transcript(BaseModel):
    language: Optional[str] = None
    segments: list[TranscriptSegment] = Field(default_factory=list)

    def all_words(self) -> list[Word]:
        out: list[Word] = []
        for s in self.segments:
            out.extend(s.words)
        return out


class SpeechRegion(BaseModel):
    start: float
    end: float


class Vad(BaseModel):
    regions: list[SpeechRegion] = Field(default_factory=list)


class DiarTurn(BaseModel):
    start: float
    end: float
    speaker: str           # e.g. "S0", "S1"


class Diarization(BaseModel):
    num_speakers: int = 0
    turns: list[DiarTurn] = Field(default_factory=list)


class FaceBox(BaseModel):
    t: float               # timestamp (s) of the sampled frame
    x: float               # top-left, in source pixels
    y: float
    w: float
    h: float
    score: float = 1.0


class FaceTrack(BaseModel):
    track_id: int
    boxes: list[FaceBox] = Field(default_factory=list)


class Faces(BaseModel):
    fps_sampled: float
    src_width: int
    src_height: int
    tracks: list[FaceTrack] = Field(default_factory=list)


class SpeakerFaceMap(BaseModel):
    # speaker label -> face track_id ("S0" -> 1). -1 means "no confident face".
    mapping: dict[str, int] = Field(default_factory=dict)


class CandidateSignals(BaseModel):
    hook_strength: float = 0.0
    speech_density: float = 0.0
    completeness: float = 0.0
    self_containment: float = 0.0
    emotion: float = 0.0
    keyword_salience: float = 0.0
    turn_dynamics: float = 0.0
    length_fit: float = 0.0


class Candidate(BaseModel):
    start: float
    end: float
    text: str
    signals: CandidateSignals = Field(default_factory=CandidateSignals)
    prelim_score: float = 0.0


class Candidates(BaseModel):
    items: list[Candidate] = Field(default_factory=list)


class ScoredClip(BaseModel):
    start: float
    end: float
    title: str = ""
    score: int = 0                 # LLM virality score 0..100
    prelim_score: float = 0.0
    hook: str = ""
    reason: str = ""
    text: str = ""                 # transcript snippet for the UI


class ScoredClips(BaseModel):
    items: list[ScoredClip] = Field(default_factory=list)


# Per-clip crop trajectory: list of (t_seconds, center_x_pixels) keyframes,
# expressed relative to the *clip* start.
class CropKeyframe(BaseModel):
    t: float
    center_x: float


class CropPlan(BaseModel):
    crop_w: int
    crop_h: int
    src_width: int
    src_height: int
    keyframes: list[CropKeyframe] = Field(default_factory=list)
    centered_fallback: bool = False


class RenderedClip(BaseModel):
    index: int
    file: str                      # relative path under job dir, e.g. "clips/0.mp4"
    start: float
    end: float
    title: str
    score: int
    prelim_score: float
    hook: str
    reason: str
    text: str
    width: int
    height: int


class ClipIndex(BaseModel):
    job_id: str
    clips: list[RenderedClip] = Field(default_factory=list)
