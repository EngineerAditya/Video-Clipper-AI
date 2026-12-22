"""Upload endpoint: accept a video, create a job, kick off the pipeline."""

from __future__ import annotations

import shutil
import uuid

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from ..config import ensure_dirs, job_dir
from ..download import is_url
from ..jobs.store import store
from ..jobs.worker import worker

router = APIRouter()

_ALLOWED_SUFFIX = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}


class UrlBody(BaseModel):
    url: str
    fast: bool = True


@router.post("/api/upload")
async def upload(file: UploadFile = File(...), fast: bool = Form(True)) -> dict:
    name = file.filename or "input.mp4"
    suffix = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ".mp4"
    if suffix not in _ALLOWED_SUFFIX:
        raise HTTPException(400, f"Unsupported file type: {suffix}")

    ensure_dirs()
    job_id = uuid.uuid4().hex[:12]
    d = job_dir(job_id)
    d.mkdir(parents=True, exist_ok=True)
    input_path = d / f"input{suffix}"

    with input_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    store.create(job_id, filename=name)
    worker.submit(job_id, input_path=input_path, fast=fast)
    return {"job_id": job_id}


@router.post("/api/upload-url")
async def upload_url(body: UrlBody) -> dict:
    url = (body.url or "").strip()
    if not is_url(url):
        raise HTTPException(400, "Please enter a valid http(s) video link.")

    ensure_dirs()
    job_id = uuid.uuid4().hex[:12]
    job_dir(job_id).mkdir(parents=True, exist_ok=True)
    # Use a short label; the real title isn't known until yt-dlp resolves it.
    store.create(job_id, filename=url[:80])
    worker.submit(job_id, url=url, fast=body.fast)
    return {"job_id": job_id}
