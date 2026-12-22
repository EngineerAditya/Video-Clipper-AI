"""Central configuration: paths, runtime thresholds, and offline enforcement.

IMPORTANT: importing this module sets the HuggingFace/transformers "offline"
environment variables. Import it *before* any library that might phone home
(faster-whisper, sherpa-onnx, transformers, etc.). The whole point of the
project is zero network calls at runtime — models are vendored under ./models
by scripts/bootstrap.py and loaded from local file paths only.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Register CUDA DLL directories on Windows before any GPU backend is imported.
from . import _cuda_dlls  # noqa: F401  (side effect: ensure_cuda_dlls())

# Flag to suppress child-process console windows on Windows (ffmpeg/ffprobe/
# nvidia-smi would otherwise flash a console in the no-console desktop build).
# No-op on macOS/Linux.
SUBPROCESS_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0

# CPU-bound stages (sherpa diarization/VAD, OpenCV face detection) should leave
# a couple of cores free so the desktop window stays responsive on long videos.
COMPUTE_THREADS = max(1, (os.cpu_count() or 4) - 2)

# --- Offline enforcement (must run before heavy imports) --------------------
for _var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.setdefault(_var, "1")
# Keep HF from trying to resolve symlinks/telemetry too.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# --- Paths ------------------------------------------------------------------
# Two anchors that differ in a PyInstaller onefile build:
#   BUNDLE_DIR : read-only resources bundled INTO the EXE (frontend, ffmpeg).
#                When frozen this is the temp extraction dir (sys._MEIPASS).
#   APP_DIR    : the persistent location BESIDE the EXE, where the user keeps
#                models/ and data/ (downloaded once, then offline forever).
FROZEN = bool(getattr(sys, "frozen", False))
if FROZEN:
    BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    if sys.platform == "darwin":
        # Inside a macOS .app the executable lives in Clipper.app/Contents/MacOS,
        # so writing models/ there would hide them in the bundle (and break on
        # app replacement). Use the standard per-user data directory instead.
        APP_DIR = Path.home() / "Library" / "Application Support" / "Clipper"
    else:
        APP_DIR = Path(sys.executable).resolve().parent
    ROOT = APP_DIR
else:
    # repo_root/backend/app/config.py -> repo_root
    ROOT = Path(__file__).resolve().parents[2]
    BUNDLE_DIR = ROOT
    APP_DIR = ROOT

MODELS_DIR = Path(os.environ.get("CLIPPER_MODELS_DIR", APP_DIR / "models"))
DATA_DIR = Path(os.environ.get("CLIPPER_DATA_DIR", APP_DIR / "data"))
JOBS_DIR = DATA_DIR / "jobs"
FRONTEND_DIST = BUNDLE_DIR / "frontend" / "dist"


def ffmpeg_binary(name: str) -> str:
    """Return the path to a bundled ffmpeg/ffprobe if present, else the name
    (resolved from PATH). `name` is 'ffmpeg' or 'ffprobe'."""
    exe = name + (".exe" if sys.platform == "win32" else "")
    bundled = BUNDLE_DIR / "ffmpeg" / exe
    if bundled.exists():
        return str(bundled)
    import shutil
    return shutil.which(name) or name

# Individual model file locations (filled by bootstrap.py). Keep these in sync
# with models/MODELS.lock.json.
WHISPER_CT2_DIR = MODELS_DIR / "whisper" / "faster-whisper"   # CTranslate2 model dir
WHISPER_MLX_DIR = MODELS_DIR / "whisper" / "mlx"              # macOS / Apple Silicon
VAD_ONNX = MODELS_DIR / "vad" / "silero_vad.onnx"
DIA_SEGMENTATION_ONNX = MODELS_DIR / "diarization" / "segmentation.onnx"
DIA_EMBEDDING_ONNX = MODELS_DIR / "diarization" / "embedding.onnx"
FACE_YUNET_ONNX = MODELS_DIR / "face" / "yunet.onnx"
LLM_GGUF = Path(os.environ.get("CLIPPER_LLM_GGUF", MODELS_DIR / "llm" / "model.gguf"))


@dataclass
class Settings:
    """Tunable knobs for the pipeline. Override via environment where useful."""

    # Output clip geometry.
    out_width: int = 1080
    out_height: int = 1920

    # Transcription.
    whisper_model_size: str = "large-v3"     # informational; dir is vendored
    whisper_language: str | None = None       # None = autodetect

    # Candidate windows (seconds).
    min_clip_sec: float = 15.0
    max_clip_sec: float = 60.0
    ideal_clip_sec: float = 38.0
    max_candidates: int = 24                   # how many windows reach the LLM

    # LLM scoring.
    llm_temperature: float = 0.2
    llm_max_tokens: int = 256
    # Prompts are a single short transcript window, so a small context fits more
    # comfortably in VRAM (matters for 7B on a 6 GB GPU).
    llm_context: int = 4096

    # Reframing. 3 fps is plenty to follow speakers and keeps face detection
    # fast on long videos (it is the main CPU cost).
    face_sample_fps: float = 3.0
    transition_sec: float = 0.3                # ease duration on speaker change
    snap_cut_below_sec: float = 2.0            # very short turns: cut, don't pan

    # Captions.
    caption_lead_sec: float = 0.0              # nudge captions earlier if they lag

    # How many clips to render/return by default.
    top_k_clips: int = 10

    # Force a device for debugging: "cuda" | "metal" | "cpu" | None (auto).
    force_device: str | None = field(
        default_factory=lambda: os.environ.get("CLIPPER_DEVICE") or None
    )

    # If True, models are loaded/unloaded per stage to fit low-VRAM GPUs.
    low_vram: bool = field(
        default_factory=lambda: os.environ.get("CLIPPER_LOW_VRAM", "0") == "1"
    )


settings = Settings()


def ensure_dirs() -> None:
    """Create the runtime data directories (idempotent)."""
    JOBS_DIR.mkdir(parents=True, exist_ok=True)


def job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id
