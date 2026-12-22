"""First-run setup: detect which models are present and run the one-time
download in a background thread, streaming structured progress to setup_bus.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from ..config import (
    BUNDLE_DIR,
    DIA_EMBEDDING_ONNX,
    DIA_SEGMENTATION_ONNX,
    FACE_YUNET_ONNX,
    LLM_GGUF,
    MODELS_DIR,
    VAD_ONNX,
    WHISPER_CT2_DIR,
    WHISPER_MLX_DIR,
)
from ..device import detect_device
from .bus import setup_bus

_lock = threading.Lock()
_running = False


def _file_ok(p: Path) -> bool:
    return p.is_file() and p.stat().st_size > 0


def _whisper_ok(kind: str) -> bool:
    # Verify the actual model WEIGHTS are present, not just that the folder
    # exists — an interrupted download leaves config/tokenizer files but no
    # weights, which must still count as "not ready".
    if kind == "metal":
        return WHISPER_MLX_DIR.is_dir() and any(WHISPER_MLX_DIR.glob("weights*.npz"))
    return _file_ok(WHISPER_CT2_DIR / "model.bin")


def model_status() -> dict:
    kind = detect_device().kind
    whisper = _whisper_ok(kind)
    return {
        "whisper": whisper,
        "vad": _file_ok(VAD_ONNX),
        "diar_seg": _file_ok(DIA_SEGMENTATION_ONNX),
        "diar_emb": _file_ok(DIA_EMBEDDING_ONNX),
        "yunet": _file_ok(FACE_YUNET_ONNX),
        "llm": _file_ok(LLM_GGUF),
    }


def is_ready() -> bool:
    return all(model_status().values())


def status() -> dict:
    dev = detect_device()
    return {
        "ready": is_ready(),
        "running": _running,
        "device": dev.summary,
        "deviceKind": dev.kind,
        "models": model_status(),
    }


def _manifest_path() -> Path:
    return BUNDLE_DIR / "models" / "MODELS.lock.json"


def _worker() -> None:
    global _running
    # This is the one-time online step: re-enable network (config set these to 1).
    for v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[v] = "0"

    from ..bootstrap import fetch_all  # lazy: keeps startup light

    def on_progress(ev: dict) -> None:
        idx = ev.get("modelIndex", 0)
        total = ev.get("modelTotal", 1) or 1
        b, tb = ev.get("bytes", 0), ev.get("totalBytes", 0)
        frac = (b / tb) if tb else 0.0
        ev["pct"] = round(min(100.0, max(0.0, (max(0, idx - 1) + frac) / total * 100.0)), 1)
        ev.setdefault("done", False)
        ev.setdefault("error", None)
        setup_bus.publish(ev)

    try:
        cpu_llm = detect_device().kind == "cpu"
        ok, fail = fetch_all(_manifest_path(), MODELS_DIR, cpu_llm=cpu_llm, progress=on_progress)
        if fail or not is_ready():
            setup_bus.publish({
                "phase": "done", "message": f"Finished with {fail} error(s).",
                "pct": 100.0 if not fail else 99.0, "done": False,
                "error": f"{fail} model(s) failed to download. Check your connection and retry.",
            })
        else:
            setup_bus.publish({
                "phase": "done", "message": "Setup complete.",
                "pct": 100.0, "done": True, "error": None,
            })
    except Exception as exc:  # noqa: BLE001
        setup_bus.publish({
            "phase": "error", "message": "Setup failed.",
            "pct": 0.0, "done": False, "error": f"{type(exc).__name__}: {exc}",
        })
    finally:
        with _lock:
            _running = False
        # Restore offline mode for the rest of the session.
        for v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            os.environ[v] = "1"


def start() -> dict:
    """Idempotent: kick off the download if not already running / done."""
    global _running
    with _lock:
        if _running:
            return {"started": False, "running": True}
        if is_ready():
            return {"started": False, "running": False, "ready": True}
        _running = True
    threading.Thread(target=_worker, name="clipper-setup", daemon=True).start()
    return {"started": True, "running": True}
