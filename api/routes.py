"""
api/routes.py
=============
Main FastAPI application instance + all REST endpoints.

Endpoints:
  POST   /solve               – submit a research problem, returns job_id
  GET    /jobs/{job_id}       – poll job status / final answer
  GET    /stream/{job_id}     – SSE event stream
  GET    /tuning              – architecture tuning report
  GET    /dlq                 – list dead-letter queue items
  DELETE /dlq                 – clear the dead-letter queue
  POST   /dlq/{id}/resume     – HITL repair: re-enqueue a DLQ item
  POST   /export-dataset      – export research_runs/ → JSONL
  GET    /graph/{job_id}/dot  – Graphviz DOT for a completed job
  GET    /health              – health check

NOTE: dev routes are registered in main.py via app.include_router(dev_router).
Static files are mounted in main.py AFTER all routes.
"""

from __future__ import annotations

import asyncio
import logging
import uuid

from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel

log = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════
# APP INSTANCE  (imported by main.py and dev_routes.py)
# ══════════════════════════════════════════════════════════════════

app = FastAPI(
    title="MedReason — Clinical Research Engine v10",
    description="Multi-agent reasoning pipeline for clinical research",
    version="10.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request / Response Models ─────────────────────────────────────

class SolveRequest(BaseModel):
    problem: str

class SolveResponse(BaseModel):
    job_id: str
    status: str = "queued"

# ── Active jobs accessor ──────────────────────────────────────────

def _get_active_jobs() -> dict:
    from core.engine import _active_jobs
    return _active_jobs

# ══════════════════════════════════════════════════════════════════
# POST /solve
# ══════════════════════════════════════════════════════════════════

@app.post("/solve", response_model=SolveResponse)
async def solve(req: SolveRequest, background_tasks: BackgroundTasks):
    """
    Submit a research problem. Starts the pipeline as a background task
    and immediately returns a job_id for SSE streaming / polling.
    """
    if not req.problem.strip():
        raise HTTPException(400, "Problem cannot be empty")

    job_id = str(uuid.uuid4())[:8]
    log.info(f"  [routes] /solve job_id={job_id}  problem='{req.problem[:80]}'")

    background_tasks.add_task(_run_job, job_id, req.problem)
    return SolveResponse(job_id=job_id, status="queued")


async def _run_job(job_id: str, problem: str) -> None:
    """Background task: runs the full pipeline for a given job."""
    from core.engine import run_pipeline
    try:
        await run_pipeline(problem, job_id=job_id)
    except Exception as exc:
        log.error(f"  [routes] Job {job_id} raised: {exc}")
        # Inject a sentinel so /jobs/{id} can report failure
        jobs = _get_active_jobs()
        if job_id in jobs:
            jobs[job_id].final_answer = f"__FAILED__: {exc}"

# ══════════════════════════════════════════════════════════════════
# GET /jobs/{job_id}
# ══════════════════════════════════════════════════════════════════

@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    """Poll job status. Returns final answer + metadata when complete."""
    jobs  = _get_active_jobs()
    state = jobs.get(job_id)

    if state is None:
        raise HTTPException(404, f"Job '{job_id}' not found")

    answer = state.final_answer

    if answer.startswith("__FAILED__:"):
        return {
            "job_id": job_id,
            "status": "failed",
            "error":  answer[len("__FAILED__:"):].strip(),
        }

    if answer:
        return {
            "job_id":      job_id,
            "status":      "complete",
            "answer":      answer,
            "complexity":  state.complexity.value,
            "graph_nodes": len(state.graph.nodes),
            "papers":      len(state.literature_papers),
        }

    return {
        "job_id":    job_id,
        "status":    "running",
        "iteration": state.iteration,
    }

# ══════════════════════════════════════════════════════════════════
# GET /stream/{job_id}  — SSE
# ══════════════════════════════════════════════════════════════════

@app.get("/stream/{job_id}")
async def stream_events(job_id: str, request: Request):
    """Server-Sent Events: live pipeline stage updates (delegates to api/sse.py)."""
    from api.sse import stream_job
    return await stream_job(job_id, request)

# ══════════════════════════════════════════════════════════════════
# GET /tuning
# ══════════════════════════════════════════════════════════════════

@app.get("/tuning")
async def tuning_report():
    """Architecture tuning / run statistics."""
    from core.engine import architecture_tuning_report
    return architecture_tuning_report()

# ══════════════════════════════════════════════════════════════════
# DLQ endpoints
# ══════════════════════════════════════════════════════════════════

@app.get("/dlq")
async def list_dlq():
    """List all items in the dead-letter queue."""
    try:
        from agents.llm import get_dlq
        return {"dlq": get_dlq()}
    except ImportError:
        return {"dlq": []}


@app.delete("/dlq")
async def clear_dlq_endpoint():
    """Clear the entire dead-letter queue."""
    try:
        from agents.llm import get_dlq, clear_dlq
        items = get_dlq()
        clear_dlq()
        return {"cleared": len(items)}
    except ImportError:
        return {"cleared": 0}


@app.post("/dlq/{item_id}/resume")
async def resume_dlq(item_id: str, background_tasks: BackgroundTasks):
    """HITL repair: re-run a failed job from the DLQ."""
    try:
        from agents.llm import get_dlq, remove_from_dlq
    except ImportError:
        raise HTTPException(501, "DLQ not available")

    items = get_dlq()
    item  = next((i for i in items if str(i.get("id")) == item_id), None)
    if not item:
        raise HTTPException(404, f"DLQ item '{item_id}' not found")

    problem = item.get("problem", "")
    job_id  = str(uuid.uuid4())[:8]
    remove_from_dlq(item_id)
    background_tasks.add_task(_run_job, job_id, problem)
    return {"job_id": job_id, "status": "requeued"}

# ══════════════════════════════════════════════════════════════════
# POST /export-dataset
# ══════════════════════════════════════════════════════════════════

@app.post("/export-dataset")
async def export_dataset_endpoint():
    """Export research_runs/ to finetune_dataset.jsonl."""
    from core.engine import export_dataset
    count = export_dataset()
    return {"exported": count, "output": "finetune_dataset.jsonl"}

# ══════════════════════════════════════════════════════════════════
# GET /graph/{job_id}/dot
# ══════════════════════════════════════════════════════════════════

@app.get("/graph/{job_id}/dot")
async def graph_dot(job_id: str):
    """Return Graphviz DOT source for a job's reasoning graph."""
    jobs  = _get_active_jobs()
    state = jobs.get(job_id)
    if state is None:
        raise HTTPException(404, f"Job '{job_id}' not found")
    if not state.graph.nodes:
        return {"dot": 'digraph ReasoningGraph { label="Empty graph"; }'}
    try:
        dot = state.graph.export_graphviz(f"/tmp/graph_{job_id}.dot")
        return {"dot": dot}
    except Exception as exc:
        raise HTTPException(500, f"Graphviz error: {exc}")

# ══════════════════════════════════════════════════════════════════
# GET /health
# ══════════════════════════════════════════════════════════════════

@app.get("/health")
async def health():
    """Health check."""
    jobs = _get_active_jobs()
    return {
        "status":      "ok",
        "version":     "v10",
        "active_jobs": len(jobs),
    }
