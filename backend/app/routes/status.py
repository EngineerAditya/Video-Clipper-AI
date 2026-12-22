"""Status polling + Server-Sent Events stream for live job progress."""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from ..jobs.events import bus
from ..jobs.store import store

router = APIRouter()


@router.get("/api/jobs/{job_id}")
async def get_status(job_id: str) -> dict:
    s = store.get(job_id)
    if s is None:
        raise HTTPException(404, "job not found")
    return s.model_dump()


@router.get("/api/jobs/{job_id}/events")
async def stream_events(job_id: str, request: Request) -> StreamingResponse:
    s = store.get(job_id)
    if s is None:
        raise HTTPException(404, "job not found")

    async def gen():
        # Emit the current snapshot first so late subscribers catch up.
        yield f"data: {json.dumps({'job_id': job_id, 'stage': s.stage.value, 'pct': s.pct, 'message': s.message})}\n\n"
        async for event in bus.subscribe(job_id):
            if await request.is_disconnected():
                break
            yield f"data: {event.model_dump_json()}\n\n"
        yield "event: end\ndata: {}\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
