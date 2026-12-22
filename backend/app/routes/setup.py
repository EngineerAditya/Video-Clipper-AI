"""First-run setup endpoints: status, start (one-time download), SSE progress."""

from __future__ import annotations

import json

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from ..setup import service
from ..setup.bus import setup_bus

router = APIRouter()


@router.get("/api/setup/status")
async def setup_status() -> dict:
    return service.status()


@router.post("/api/setup/start")
async def setup_start() -> dict:
    return service.start()


@router.get("/api/setup/events")
async def setup_events(request: Request) -> StreamingResponse:
    async def gen():
        # Replay the latest known event immediately so a fresh subscriber syncs.
        last = setup_bus.last
        if last is not None:
            yield f"data: {json.dumps(last)}\n\n"
        async for event in setup_bus.subscribe():
            if await request.is_disconnected():
                break
            yield f"data: {json.dumps(event)}\n\n"
        yield "event: end\ndata: {}\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
