"""Clipper desktop entrypoint (also the PyInstaller target).

Default (double-click / no args): launches a native desktop window (an OS webview
— Edge WebView2 on Windows, WKWebView on macOS) showing the local app. NO console
window and NO web browser. Closing the window quits the app.

First run shows an in-app one-time setup screen that downloads the models; after
that everything runs fully offline.

CLI (for development / power users):
  clipper --headless        serve only, no window (dev)
  clipper --bootstrap       download models from a terminal (alternative to in-app setup)
  clipper --port 8123 --host 127.0.0.1
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path


# --- stdout/stderr redirect (windowed builds have no console: streams are None) ---
def _redirect_std_streams() -> None:
    if not getattr(sys, "frozen", False):
        return  # dev run keeps the real console
    try:
        base = Path(sys.executable).resolve().parent
        if sys.platform == "darwin":
            base = Path.home() / "Library" / "Application Support" / "Clipper"
        log_dir = base / "data"
        log_dir.mkdir(parents=True, exist_ok=True)
        # GUI process and engine (--headless child) log to separate files.
        name = "clipper-engine.log" if "--headless" in sys.argv else "clipper.log"
        log_path = log_dir / name
        # keep the logfile from growing without bound across runs
        try:
            if log_path.exists() and log_path.stat().st_size > 5 * 1024 * 1024:
                log_path.unlink()
        except OSError:
            pass
        f = open(log_path, "a", buffering=1, encoding="utf-8", errors="replace")
        sys.stdout = f
        sys.stderr = f
    except Exception:
        # Last resort: never let logging setup crash the app.
        devnull = open(os.devnull, "w")
        sys.stdout = sys.stdout or devnull
        sys.stderr = sys.stderr or devnull


_redirect_std_streams()

import argparse  # noqa: E402

LOG_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {"plain": {"format": "%(asctime)s %(levelname)s %(name)s %(message)s"}},
    "handlers": {
        "file": {"class": "logging.StreamHandler", "stream": "ext://sys.stdout", "formatter": "plain"}
    },
    "root": {"handlers": ["file"], "level": "INFO"},
    "loggers": {
        "uvicorn": {"handlers": ["file"], "level": "INFO", "propagate": False},
        "uvicorn.error": {"handlers": ["file"], "level": "INFO", "propagate": False},
        "uvicorn.access": {"handlers": ["file"], "level": "WARNING", "propagate": False},
    },
}


def _add_backend_to_path() -> None:
    if not getattr(sys, "frozen", False):
        backend = Path(__file__).resolve().parent / "backend"
        if backend.is_dir():
            sys.path.insert(0, str(backend))


def _pick_port(host: str, preferred: int) -> int:
    """Use the preferred port if free, otherwise an OS-assigned free one.
    Prevents the 'address already in use' error when a previous instance (or a
    hung job) is still holding the default port."""
    import socket

    for candidate in (preferred, 0):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
                s.bind((host, candidate))
                return s.getsockname()[1]
        except OSError:
            continue
    return preferred


def _make_server(host: str, port: int):
    import uvicorn

    from app.main import app

    # Note: don't pass use_colors — uvicorn would then require formatters named
    # "default"/"access" in log_config. Our stream is a file (isatty() False), so
    # uvicorn auto-detects no colors anyway.
    config = uvicorn.Config(app, host=host, port=port, log_config=LOG_CONFIG,
                            log_level="info")
    return uvicorn.Server(config)


def _wait_until_started(server, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if getattr(server, "started", False):
            return True
        time.sleep(0.05)
    return False


def _fatal_dialog(msg: str) -> None:
    """Best-effort native error popup (no console to print to)."""
    print(f"[clipper] FATAL: {msg}")
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(0, msg, "Clipper", 0x10)  # MB_ICONERROR
        except Exception:
            pass


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
            return code.value == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _spawn_engine(host: str, port: int):
    """Launch the backend engine (uvicorn + ML pipeline) as a SEPARATE process so
    its heavy, GIL-holding native work can never freeze the GUI window."""
    import subprocess

    cmd = [sys.executable]
    if not getattr(sys, "frozen", False):
        cmd.append(str(Path(__file__).resolve()))
    cmd += ["--headless", "--host", host, "--port", str(port), "--parent-pid", str(os.getpid())]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    return subprocess.Popen(cmd, creationflags=flags)


def _wait_for_health(host: str, port: int, timeout: float = 120.0) -> bool:
    import urllib.request

    url = f"http://{host}:{port}/api/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.3)
    return False


def _run_desktop(args: argparse.Namespace) -> int:
    # The GUI process stays lightweight: it spawns the engine in a separate
    # process and only hosts the webview window. Because NO ML library is loaded
    # here, no native call can ever block the window's message loop
    # ("Not Responding"). The engine process is killed when the window closes.
    port = _pick_port(args.host, args.port)
    engine = _spawn_engine(args.host, port)
    if not _wait_for_health(args.host, port):
        _fatal_dialog("The Clipper engine didn't start. See data/clipper-engine.log.")
        try:
            engine.kill()
        except Exception:
            pass
        return 1

    url = f"http://{args.host}:{port}"
    try:
        import webview  # native OS webview; no browser, no Chromium bundled

        webview.create_window("Clipper", url, width=1280, height=860, min_size=(900, 640))
        webview.start()  # blocks on the MAIN thread until the window is closed
    except Exception as exc:  # noqa: BLE001
        _fatal_dialog(
            "Couldn't open the Clipper window.\n\n"
            "On Windows this usually means the Microsoft Edge WebView2 Runtime is "
            "missing — install it (free, from Microsoft) and relaunch.\n\n"
            f"Details: {type(exc).__name__}: {exc}"
        )
        try:
            engine.kill()
        except Exception:
            pass
        return 1
    finally:
        # Window closed -> stop the engine process (and free GPU/CPU).
        try:
            engine.terminate()
            engine.wait(timeout=5)
        except Exception:
            try:
                engine.kill()
            except Exception:
                pass
    os._exit(0)


def _start_parent_watchdog(parent_pid: int) -> None:
    """Engine self-exits if the GUI process dies, so no orphaned server lingers."""
    def _watch():
        while True:
            time.sleep(2)
            if not _pid_alive(parent_pid):
                os._exit(0)

    threading.Thread(target=_watch, name="parent-watchdog", daemon=True).start()


def _run_headless(args: argparse.Namespace) -> int:
    _add_backend_to_path()
    if getattr(args, "parent_pid", 0):
        _start_parent_watchdog(args.parent_pid)
    from app.device import detect_device

    print(f"[clipper] engine device: {detect_device().summary}")
    print(f"[clipper] engine serving at http://{args.host}:{args.port}")
    _make_server(args.host, args.port).run()
    return 0


def _run_bootstrap(args: argparse.Namespace) -> int:
    for v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[v] = "0"
    _add_backend_to_path()
    from app.bootstrap import fetch_all
    from app.config import BUNDLE_DIR, MODELS_DIR

    manifest = BUNDLE_DIR / "models" / "MODELS.lock.json"
    print(f"Clipper setup — downloading models into:\n  {MODELS_DIR}\n")
    ok, fail = fetch_all(manifest, MODELS_DIR, cpu_llm=args.cpu_llm, only=args.only)
    print(f"\nDone. {ok} ok, {fail} failed.")
    return 1 if fail else 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="clipper", description="Local podcast -> vertical clips")
    ap.add_argument("--bootstrap", action="store_true", help="download models from a terminal")
    ap.add_argument("--cpu-llm", action="store_true", help="bootstrap: smaller CPU-friendly LLM")
    ap.add_argument("--only", help="bootstrap: only this feature group")
    ap.add_argument("--headless", action="store_true", help="serve without opening a window")
    ap.add_argument("--parent-pid", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    if args.bootstrap:
        return _run_bootstrap(args)
    if args.headless:
        return _run_headless(args)
    return _run_desktop(args)


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    sys.exit(main())
