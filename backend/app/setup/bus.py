"""A single-channel publish/subscribe bus for first-run setup progress.

Mirrors jobs/events.py but for one global channel (there is only ever one setup
in flight). The download worker runs in a background thread and calls publish();
the SSE endpoint subscribes from the asyncio loop. The latest event is replayed
to late subscribers so the UI can catch up if it connects mid-download.
"""

from __future__ import annotations

import asyncio
import threading
from typing import AsyncIterator, Optional


class SetupBus:
    def __init__(self) -> None:
        self._subs: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
        self._lock = threading.Lock()
        self._last: Optional[dict] = None

    def publish(self, event: dict) -> None:
        """Thread-safe; callable from the worker thread."""
        with self._lock:
            self._last = event
            targets = list(self._subs)
        for loop, queue in targets:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            except RuntimeError:
                pass

    @property
    def last(self) -> Optional[dict]:
        with self._lock:
            return self._last

    async def subscribe(self) -> AsyncIterator[dict]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict] = asyncio.Queue()
        with self._lock:
            if self._last is not None:
                queue.put_nowait(self._last)
            self._subs.append((loop, queue))
        try:
            while True:
                event = await queue.get()
                yield event
                if event.get("done") or event.get("error"):
                    break
        finally:
            with self._lock:
                self._subs = [(l, q) for (l, q) in self._subs if q is not queue]


setup_bus = SetupBus()
