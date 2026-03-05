"""
api/sse.py
==========
Server-Sent Events streaming endpoint.

PRESERVED (Phase 3 constraint — FIX-3):
  The try...except asyncio.CancelledError block inside event_generator()
  MUST remain exactly as written.  It handles client disconnects without
  crashing the background research thread.  Do NOT remove or restructure it.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncGenerator

from fastapi import Request
from fastapi.responses import StreamingResponse

from core.engine import _active_jobs

log = logging.getLogger(__name__)


async def stream_job(job_id: str, request: Request) -> StreamingResponse:
    """
    FIX-3 (v8, preserved through v10): SSE endpoint with asyncio.CancelledError
    disconnect handling.  state.emit() in run_pipeline() feeds the event queue.
    """

    async def event_generator() -> AsyncGenerator[str, None]:
        last_idx = 0
        # ── FIX-3 PRESERVED: CancelledError must be caught here ──────────────
        try:
            for _ in range(600):
                if await request.is_disconnected():
                    log.info(f"  [SSE] Client disconnected from job {job_id}")
                    break
                state = _active_jobs.get(job_id)
                if state:
                    events = list(state._sse_events)
                    for evt in events[last_idx:]:
                        yield (f"event: {evt['type']}\n"
                               f"data: {json.dumps(evt)}\n\n")
                    last_idx = len(events)
                    if events and events[-1]["type"] == "done":
                        break
                await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            log.info(f"  [SSE] Generator cancelled for job {job_id} "
                     "(client disconnected)")
            raise
        # ─────────────────────────────────────────────────────────────────────

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
