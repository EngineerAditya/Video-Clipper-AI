"""Hardware capability detection.

A single `detect_device()` returns a `Device` describing how each component
should be configured. Order of preference: CUDA -> Apple Silicon (Metal) -> CPU.
Override with the CLIPPER_DEVICE env var ("cuda" | "metal" | "cpu").
"""

from __future__ import annotations

import platform
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from .config import settings

DeviceKind = Literal["cuda", "metal", "cpu"]


@dataclass(frozen=True)
class Device:
    kind: DeviceKind
    ct2_device: str          # faster-whisper / CTranslate2: "cuda" | "cpu"
    ct2_compute: str         # "float16" | "int8" | "int8_float16"
    use_mlx: bool            # use mlx-whisper instead of faster-whisper
    llama_gpu_layers: int    # llama.cpp n_gpu_layers: -1 all on GPU, 0 CPU
    ffmpeg_encoder: str      # "h264_nvenc" | "h264_videotoolbox" | "libx264"
    ort_providers: list[str]  # onnxruntime execution providers

    @property
    def summary(self) -> str:
        return (
            f"{self.kind.upper()} | whisper={'mlx' if self.use_mlx else self.ct2_device}"
            f"/{self.ct2_compute} | llama_gpu_layers={self.llama_gpu_layers} | "
            f"encoder={self.ffmpeg_encoder} | ort={','.join(self.ort_providers)}"
        )


def _has_cuda() -> bool:
    # Try the cheapest signals first; avoid importing heavy libs if possible.
    try:
        import ctranslate2  # type: ignore

        if ctranslate2.get_cuda_device_count() > 0:
            return True
    except Exception:
        pass
    if shutil.which("nvidia-smi"):
        try:
            from .config import SUBPROCESS_NO_WINDOW

            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5,
                creationflags=SUBPROCESS_NO_WINDOW,
            )
            if out.returncode == 0 and out.stdout.strip():
                return True
        except Exception:
            pass
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64")


def _build(kind: DeviceKind) -> Device:
    if kind == "cuda":
        return Device(
            kind="cuda",
            ct2_device="cuda",
            ct2_compute="float16",
            use_mlx=False,
            llama_gpu_layers=-1,
            ffmpeg_encoder="h264_nvenc",
            ort_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
    if kind == "metal":
        return Device(
            kind="metal",
            ct2_device="cpu",          # CTranslate2 has no Metal; mlx handles GPU
            ct2_compute="int8",
            use_mlx=True,
            llama_gpu_layers=-1,        # llama.cpp uses Metal on macOS arm64
            ffmpeg_encoder="h264_videotoolbox",
            ort_providers=["CoreMLExecutionProvider", "CPUExecutionProvider"],
        )
    return Device(
        kind="cpu",
        ct2_device="cpu",
        ct2_compute="int8",
        use_mlx=False,
        llama_gpu_layers=0,
        ffmpeg_encoder="libx264",
        ort_providers=["CPUExecutionProvider"],
    )


@lru_cache(maxsize=1)
def detect_device() -> Device:
    forced = settings.force_device
    if forced in ("cuda", "metal", "cpu"):
        return _build(forced)  # type: ignore[arg-type]
    if _has_cuda():
        return _build("cuda")
    if _is_apple_silicon():
        return _build("metal")
    return _build("cpu")
