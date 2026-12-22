"""FastAPI entrypoint: serves the API and (in production) the built frontend.

Run dev: uvicorn backend.app.main:app --reload --port 8000
The Vite dev server proxies /api to here; in production `vite build` outputs to
frontend/dist which this app serves as static files.
"""

from __future__ import annotations

# config import sets HF offline env vars before anything heavy is imported.
from .config import FRONTEND_DIST, ensure_dirs
from .device import detect_device

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .routes import clips, setup, status, upload

app = FastAPI(title="Clipper", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router)
app.include_router(status.router)
app.include_router(clips.router)
app.include_router(setup.router)


@app.on_event("startup")
async def _startup() -> None:
    ensure_dirs()
    print(f"[clipper] device: {detect_device().summary}")


@app.get("/api/health")
async def health() -> dict:
    return {"ok": True, "device": detect_device().summary}


# Serve the built SPA if present (single-process deployment).
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(FRONTEND_DIST / "index.html")

    @app.get("/{path:path}")
    async def spa(path: str) -> FileResponse:
        target = FRONTEND_DIST / path
        if target.is_file():
            return FileResponse(target)
        return FileResponse(FRONTEND_DIST / "index.html")
