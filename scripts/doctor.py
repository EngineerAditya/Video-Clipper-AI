"""Environment / model doctor. Prints the detected device and verifies that each
backend imports and each model file is present. Safe to run with the network
physically off to prove zero runtime downloads.

  python scripts/doctor.py
"""

from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app import config  # noqa: E402  (sets offline env vars)
from app.device import detect_device  # noqa: E402

OK = "[ ok ]"
NO = "[MISS]"
WARN = "[warn]"


def check_import(mod: str) -> bool:
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        return False


def main() -> int:
    print("=== clipper doctor ===")
    dev = detect_device()
    print(f"device: {dev.summary}\n")

    print("binaries:")
    for b in ("ffmpeg", "ffprobe"):
        print(f"  {OK if shutil.which(b) else NO} {b}")

    print("\npython backends (optional until you need them):")
    for mod, why in [
        ("faster_whisper", "transcription (CUDA/CPU)"),
        ("mlx_whisper", "transcription (Apple Silicon)"),
        ("sherpa_onnx", "VAD + diarization"),
        ("cv2", "face detection"),
        ("llama_cpp", "LLM scoring"),
    ]:
        print(f"  {OK if check_import(mod) else WARN} {mod:16s} {why}")

    print("\nmodel files:")
    files = {
        "whisper (faster)": config.WHISPER_CT2_DIR,
        "whisper (mlx)": config.WHISPER_MLX_DIR,
        "silero vad": config.VAD_ONNX,
        "diar segmentation": config.DIA_SEGMENTATION_ONNX,
        "diar embedding": config.DIA_EMBEDDING_ONNX,
        "yunet face": config.FACE_YUNET_ONNX,
        "llm gguf": config.LLM_GGUF,
    }
    for label, path in files.items():
        present = path.exists() and (path.is_dir() or path.stat().st_size > 0)
        print(f"  {OK if present else WARN} {label:18s} {path}")

    print("\noffline env:")
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        import os
        print(f"  {OK if os.environ.get(var) == '1' else WARN} {var}={os.environ.get(var)}")

    print("\nNote: [warn] on a backend/model just means that feature will use a "
          "fallback (e.g. center-crop, heuristic scoring) until you run bootstrap "
          "and install the matching extra.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
