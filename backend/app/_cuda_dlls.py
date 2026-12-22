"""Windows CUDA DLL resolution shim.

The prebuilt llama-cpp-python (and CTranslate2) CUDA libraries depend on CUDA
runtime DLLs (cudart, cublas, cudnn) that pip installs under
`site-packages/nvidia/*/bin`. On Windows those directories are not on the DLL
search path by default, so importing the CUDA build fails with
"Could not find module ... or one of its dependencies".

Importing this module (idempotently) registers those directories so both
backends load their GPU libraries. No-op on non-Windows platforms.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_done = False


def ensure_cuda_dlls() -> None:
    global _done
    if _done or sys.platform != "win32":
        _done = True
        return

    candidates: list[Path] = []

    # Frozen (PyInstaller) build: CUDA DLLs are bundled in the extraction dir.
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mp = Path(meipass)
        candidates.append(mp)
        if (mp / "llama_cpp" / "lib").is_dir():
            candidates.append(mp / "llama_cpp" / "lib")

    # nvidia-* pip packages: <site-packages>/nvidia/<lib>/bin
    for site in sys.path:
        nvidia = Path(site) / "nvidia"
        if nvidia.is_dir():
            candidates.extend(p for p in nvidia.glob("*/bin") if p.is_dir())
        # llama-cpp bundled libs
        llama_lib = Path(site) / "llama_cpp" / "lib"
        if llama_lib.is_dir():
            candidates.append(llama_lib)

    seen: set[str] = set()
    for d in candidates:
        s = str(d)
        if s in seen:
            continue
        seen.add(s)
        try:
            os.add_dll_directory(s)
        except (OSError, FileNotFoundError):
            pass
        # Also prepend to PATH so dependent-DLL resolution finds them.
        os.environ["PATH"] = s + os.pathsep + os.environ.get("PATH", "")

    _done = True


ensure_cuda_dlls()
