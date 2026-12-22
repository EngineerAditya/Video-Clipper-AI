"""A tiny in-process publish/subscribe bus for per-job progress events.

The pipeline worker runs in a background thread and calls `publish()`. SSE
endpoints (async) subscribe and forward events to the browser. We bridge the
thread<->asyncio boundary with a loop reference captured at subscribe time.
"""

from __future__ import annotations

import asyncio
import threading
from collections import defaultdict
from typing import AsyncIterator

from ..schemas import ProgressEvent


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = (
            defaultdict(list)
        )
        self._lock = threading.Lock()

    def publish(self, event: ProgressEvent) -> None:
        """Thread-safe; callable from the worker thread."""
        with self._lock:
            targets = list(self._subs.get(event.job_id, ()))
        for loop, queue in targets:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            except RuntimeError:
                # Loop already closed; drop.
                pass

    async def subscribe(self, job_id: str) -> AsyncIterator[ProgressEvent]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[ProgressEvent] = asyncio.Queue()
        with self._lock:
            self._subs[job_id].append((loop, queue))
        try:
            while True:
                event = await queue.get()
                yield event
                if event.stage.value in ("done", "error"):
                    break
        finally:
            with self._lock:
                self._subs[job_id] = [
                    (l, q) for (l, q) in self._subs.get(job_id, ()) if q is not queue
                ]


bus = EventBus()
