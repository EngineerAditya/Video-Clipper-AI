"""Clip listing, streaming and download endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ..config import job_dir
from ..schemas import ClipIndex

router = APIRouter()


@router.get("/api/jobs/{job_id}/clips")
async def list_clips(job_id: str) -> dict:
    index_path = job_dir(job_id) / "clips" / "index.json"
    if not index_path.exists():
        return {"job_id": job_id, "clips": []}
    return ClipIndex.model_validate_json(index_path.read_text("utf-8")).model_dump()


def _clip_file(job_id: str, index: int):
    path = job_dir(job_id) / "clips" / f"{index}.mp4"
    if not path.exists():
        raise HTTPException(404, "clip not found")
    return path


@router.get("/api/jobs/{job_id}/clips/{index}/video")
async def clip_video(job_id: str, index: int) -> FileResponse:
    return FileResponse(_clip_file(job_id, index), media_type="video/mp4")


@router.get("/api/jobs/{job_id}/clips/{index}/download")
async def clip_download(job_id: str, index: int) -> FileResponse:
    return FileResponse(
        _clip_file(job_id, index),
        media_type="video/mp4",
        filename=f"clip_{job_id}_{index}.mp4",
    )
