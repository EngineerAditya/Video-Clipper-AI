# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for a single-file Clipper build.

Bundles INTO the EXE: the Python runtime, all backend deps + native libraries
(ctranslate2, llama_cpp, sherpa_onnx, onnxruntime, opencv, PyAV), the CUDA
runtime DLLs (Windows), the built frontend, the model manifest, and ffmpeg.

Kept OUTSIDE (beside the EXE): the model weights (downloaded once via
`clipper --bootstrap`) and the runtime `data/` working dir.

Build:  pyinstaller clipper.spec        (run from the project root)
Output: dist/clipper(.exe)
"""

import glob
import shutil
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH)
IS_WIN = sys.platform == "win32"
IS_MAC = sys.platform == "darwin"

# Make the `app` package importable during analysis (for collect_submodules).
sys.path.insert(0, str(ROOT / "backend"))

# Put CUDA DLL dirs on PATH so importing llama_cpp / ctranslate2 during analysis
# succeeds (otherwise collect_all can't import them and submodule collection is
# skipped). Mirrors backend/app/_cuda_dlls.py.
if IS_WIN:
    import os as _os

    for _site in list(sys.path):
        _nv = Path(_site) / "nvidia"
        if _nv.is_dir():
            for _bin in _nv.glob("*/bin"):
                _os.environ["PATH"] = str(_bin) + _os.pathsep + _os.environ.get("PATH", "")
                try:
                    _os.add_dll_directory(str(_bin))
                except (OSError, AttributeError):
                    pass

binaries = []
datas = []
hiddenimports = []


def add_pkg(name):
    try:
        d, b, h = collect_all(name)
        datas.extend(d)
        binaries.extend(b)
        hiddenimports.extend(h)
        print(f"[spec] collected {name}: {len(d)} data, {len(b)} bin, {len(h)} hidden")
    except Exception as exc:  # noqa: BLE001
        print(f"[spec] WARN could not collect {name}: {exc}")


# Heavy backends with native libraries / data files.
for pkg in [
    "ctranslate2",
    "llama_cpp",
    "sherpa_onnx",   # bundles its own onnxruntime; the standalone pkg is unused
    "cv2",
    "av",
    "huggingface_hub",
    "faster_whisper",
    "tokenizers",
    "tqdm",
    "requests",
    "certifi",
    "webview",       # pywebview: native OS webview window (no browser)
    "yt_dlp",        # download videos from a URL (YouTube etc.)
]:
    add_pkg(pkg)

# Native-window backend deps. pywebview picks its platform backend at runtime,
# so the backend modules must be listed as hidden imports explicitly.
if IS_WIN:
    add_pkg("clr_loader")
    add_pkg("pythonnet")
    hiddenimports += [
        "webview.platforms.edgechromium",
        "webview.platforms.winforms",
        "clr",
        "clr_loader",
        "clr_loader.netfx",
    ]
if IS_MAC:
    hiddenimports += ["webview.platforms.cocoa"]
    for pkg in ["mlx", "mlx_whisper"]:
        add_pkg(pkg)

# Our backend package + the web stack.
hiddenimports += collect_submodules("app")
hiddenimports += collect_submodules("uvicorn")
hiddenimports += [
    "app.main",
    "uvicorn.logging",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "anyio",
    "multipart",  # python-multipart, used by FastAPI for file uploads
    "multipart.multipart",
]

# --- CUDA runtime DLLs (Windows; pip nvidia-* packages) ---------------------
if IS_WIN:
    import importlib.util

    # These cuDNN DLLs are large and NOT needed by CTranslate2 (Whisper) or
    # llama.cpp — verified GPU inference still works without them. Excluding
    # them keeps the single-file EXE under the 2 GiB GitHub-release limit.
    CUDNN_EXCLUDE = {
        "cudnn_engines_precompiled64_9.dll",  # ~460 MB
        "cudnn_adv64_9.dll",                   # ~257 MB
    }
    spec = importlib.util.find_spec("nvidia")
    if spec and spec.submodule_search_locations:
        nvidia_root = Path(list(spec.submodule_search_locations)[0])
        dlls = glob.glob(str(nvidia_root / "*" / "bin" / "*.dll"))
        kept = 0
        for dll in dlls:
            if Path(dll).name in CUDNN_EXCLUDE:
                continue
            binaries.append((dll, "."))  # place in the bundle root
            kept += 1
        print(f"[spec] bundled {kept} CUDA DLL(s) ({len(dlls) - kept} excluded)")
    else:
        print("[spec] no nvidia CUDA packages found (CPU-only build)")

# --- ffmpeg / ffprobe -------------------------------------------------------
for tool in ["ffmpeg", "ffprobe"]:
    path = shutil.which(tool)
    if path:
        binaries.append((path, "ffmpeg"))
        print(f"[spec] bundled {tool}: {path}")
    else:
        print(f"[spec] WARN {tool} not found on PATH — not bundled")

# --- Static resources -------------------------------------------------------
dist_dir = ROOT / "frontend" / "dist"
if dist_dir.is_dir():
    datas.append((str(dist_dir), "frontend/dist"))
else:
    print("[spec] WARN frontend/dist missing — run `npm run build` first")

manifest = ROOT / "models" / "MODELS.lock.json"
if manifest.exists():
    datas.append((str(manifest), "models"))


a = Analysis(
    ["clipper_app.py"],
    pathex=["backend"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "pytest", "onnxruntime"],
    noarchive=False,
)

pyz = PYZ(a.pure)

if IS_MAC:
    # macOS: onedir + COLLECT + BUNDLE (.app). A onefile .app is discouraged by
    # PyInstaller. The app is a menu-bar/agent-style window (LSUIElement).
    exe = EXE(
        pyz, a.scripts, [],
        exclude_binaries=True,
        name="clipper",
        debug=False, strip=False, upx=False,
        console=False,                 # no Terminal window
        disable_windowed_traceback=False,
        argv_emulation=True,           # let macOS pass open-file/url events
        target_arch=None,
    )
    coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="clipper")
    app = BUNDLE(
        coll,
        name="Clipper.app",
        icon=None,
        bundle_identifier="app.aiclipper.clipper",
        info_plist={
            "CFBundleName": "Clipper",
            "CFBundleDisplayName": "Clipper",
            "CFBundleShortVersionString": "0.2.0",
            "NSHighResolutionCapable": True,
            "LSUIElement": True,        # window lives in the webview; no Dock icon
            "NSPrincipalClass": "NSApplication",
        },
    )
else:
    # Windows / Linux: single-file, no console window.
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name="clipper",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        runtime_tmpdir=None,
        console=False,                 # no console window
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    )
