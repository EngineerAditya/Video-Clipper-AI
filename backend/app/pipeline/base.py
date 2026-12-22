"""Shared pipeline context: paths, artifact IO, progress reporting, ffmpeg.

Stages receive a `Ctx` and use it to load/save typed artifacts and to report
sub-progress. `Ctx.run_ffmpeg` centralizes ffmpeg invocation.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Type, TypeVar

from pydantic import BaseModel

from ..config import SUBPROCESS_NO_WINDOW, ffmpeg_binary, job_dir, settings
from ..device import Device, detect_device
from ..schemas import Stage
from ..jobs.store import store

T = TypeVar("T", bound=BaseModel)

# Prefer a bundled ffmpeg (in a PyInstaller build); fall back to PATH.
FFMPEG = ffmpeg_binary("ffmpeg")
FFPROBE = ffmpeg_binary("ffprobe")


@dataclass
class Ctx:
    job_id: str
    input_path: Path
    device: Device = field(default_factory=detect_device)

    @property
    def dir(self) -> Path:
        d = job_dir(self.job_id)
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def clips_dir(self) -> Path:
        d = self.dir / "clips"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def artifact_path(self, name: str) -> Path:
        return self.dir / name

    # --- typed artifact IO --------------------------------------------------
    def save(self, name: str, model: BaseModel) -> None:
        self.artifact_path(name).write_text(
            json.dumps(model.model_dump(), ensure_ascii=False, indent=2), "utf-8"
        )

    def load(self, name: str, model_cls: Type[T]) -> T:
        return model_cls.model_validate_json(
            self.artifact_path(name).read_text("utf-8")
        )

    def has(self, name: str) -> bool:
        return self.artifact_path(name).exists()

    # --- progress -----------------------------------------------------------
    def report(self, stage: Stage, pct: float, message: str = "") -> None:
        store.update(self.job_id, stage=stage, sub_pct=pct, message=message)

    # --- ffmpeg helpers -----------------------------------------------------
    def run_ffmpeg(self, args: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
        cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args]
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              creationflags=SUBPROCESS_NO_WINDOW)
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed ({proc.returncode}):\n{' '.join(cmd)}\n{proc.stderr}"
            )
        return proc

    def ffprobe_json(self, args: list[str]) -> dict:
        cmd = [FFPROBE, "-v", "error", "-print_format", "json", *args]
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              creationflags=SUBPROCESS_NO_WINDOW)
        if proc.returncode != 0:
            raise RuntimeError(f"ffprobe failed:\n{proc.stderr}")
        return json.loads(proc.stdout or "{}")

    @property
    def settings(self):
        return settings
