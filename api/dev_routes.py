"""
api/dev_routes.py
=================
Developer-only testing endpoints for Phase 7 pipeline debugging.

Prefix: /dev/*

Provides:
  POST /dev/run_pipeline          – run full pipeline, return summary
  POST /dev/generate_hypotheses   – run stage_generate_hypotheses only
  POST /dev/evidence_gathering    – run stage_evidence_gathering on dev state
  POST /dev/hypothesis_scoring    – run stage_hypothesis_scoring on dev state
  POST /dev/add_signal            – inject one evidence signal into dev graph
  GET  /dev/graph_stats           – return graph node counts by status
  GET  /dev/graphviz              – return Graphviz DOT string of dev graph

⚠ PRESERVATION RULES
  - Does NOT touch api/sse.py (SSE streaming preserved).
  - Does NOT touch tools/sandbox.py (tier order preserved).
  - Does NOT touch core/router.py (infinite loop guard preserved).
  - Uses the same PipelineState / stage functions as the main pipeline.
  - A single module-level _dev_state acts as an in-memory session; it is
    reset whenever run_pipeline or generate_hypotheses is called with a new query.
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from core.state import PipelineState, HypothesisPath
from core.graph import ReasoningGraph
from core.schemas import Complexity

log = logging.getLogger(__name__)

router = APIRouter(prefix="/dev", tags=["developer"])

# ── Module-level dev session state ────────────────────────────────
# A single PipelineState is kept in memory across /dev/* calls so that
# generate_hypotheses → evidence_gathering → hypothesis_scoring can be
# chained without re-sending state.
_dev_state: Optional[PipelineState] = None

def _get_or_create_state(query: str) -> PipelineState:
    """Return current dev state. Creates new one if query differs or none exists."""
    global _dev_state
    if _dev_state is None or _dev_state.problem != query:
        _dev_state = PipelineState(
            problem=query,
            complexity=Complexity.RESEARCH,
        )
        log.info(f"  [dev] New dev state created for query='{query[:60]}'")
    return _dev_state

def _state_summary(state: PipelineState) -> dict:
    """Return a lightweight summary of PipelineState for API responses."""
    graph   = state.graph
    by_status: dict[str, int] = {}
    for n in graph.nodes:
        by_status[n.status] = by_status.get(n.status, 0) + 1

    return {
        "job_id":      state.job_id,
        "complexity":  state.complexity.value,
        "iteration":   state.iteration,
        "graph_nodes": len(graph.nodes),
        "graph_edges": len(graph.edges),
        "graph_by_status": by_status,
        "paths_active":  [{"id": p.id, "text": p.text, "score": p.score}
                          for p in state.paths if p.status == "active"],
        "paths_pruned":  [{"id": p.id, "text": p.text, "score": p.score}
                          for p in state.pruned_paths],
        "final_answer_len": len(state.final_answer),
    }

# ══════════════════════════════════════════════════════════════════
# REQUEST MODELS
# ══════════════════════════════════════════════════════════════════

class QueryRequest(BaseModel):
    query: str

class AddSignalRequest(BaseModel):
    claim:      str
    study_type: str = "rct"
    citation:   str = ""

# ══════════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════════

# ── POST /dev/run_pipeline ────────────────────────────────────────
@router.post("/run_pipeline")
async def dev_run_pipeline(req: QueryRequest):
    """
    Run the full pipeline end-to-end for a query.
    Resets dev state regardless of current session.
    Returns a state summary on completion.
    """
    global _dev_state
    from core.engine import run_pipeline

    _dev_state = PipelineState(problem=req.query, complexity=Complexity.RESEARCH)
    log.info(f"  [dev] run_pipeline: '{req.query[:80]}'")

    try:
        answer = await run_pipeline(req.query, job_id=_dev_state.job_id)
        # Sync final_answer back to dev state for inspection
        _dev_state.final_answer = answer
        return {
            "status":  "complete",
            "answer_preview": answer[:500],
            "summary": _state_summary(_dev_state),
        }
    except Exception as e:
        log.error(f"  [dev] run_pipeline failed: {e}")
        raise HTTPException(500, f"Pipeline error: {e}")


# ── POST /dev/generate_hypotheses ─────────────────────────────────
@router.post("/generate_hypotheses")
async def dev_generate_hypotheses(req: QueryRequest):
    """
    Run stage_generate_hypotheses on a fresh dev state for the given query.
    Resets the session so subsequent /evidence_gathering calls use this state.
    """
    global _dev_state
    from agents.stages import stage_generate_hypotheses

    _dev_state = PipelineState(problem=req.query, complexity=Complexity.RESEARCH)
    log.info(f"  [dev] generate_hypotheses: '{req.query[:80]}'")

    try:
        _dev_state = await stage_generate_hypotheses(_dev_state)
        return {
            "status": "ok",
            "paths": [
                {"id": p.id, "text": p.text, "status": p.status}
                for p in _dev_state.paths
            ],
        }
    except Exception as e:
        log.error(f"  [dev] generate_hypotheses failed: {e}")
        raise HTTPException(500, f"Stage error: {e}")


# ── POST /dev/evidence_gathering ──────────────────────────────────
@router.post("/evidence_gathering")
async def dev_evidence_gathering():
    """
    Run stage_evidence_gathering on the current dev session state.
    Requires generate_hypotheses to have been called first.
    """
    global _dev_state   # must be declared before ANY use of _dev_state in this function

    if _dev_state is None:
        raise HTTPException(400, "No active dev session. Call /dev/generate_hypotheses first.")
    if not _dev_state.paths:
        raise HTTPException(400, "No hypothesis paths in dev state. Run generate_hypotheses first.")

    from agents.stages import stage_evidence_gathering

    log.info(f"  [dev] evidence_gathering on {len(_dev_state.paths)} paths")
    try:
        _dev_state = await stage_evidence_gathering(_dev_state)
        return {
            "status": "ok",
            "graph_nodes": len(_dev_state.graph.nodes),
            "graph_edges": len(_dev_state.graph.edges),
            "summary": _state_summary(_dev_state),
        }
    except Exception as e:
        log.error(f"  [dev] evidence_gathering failed: {e}")
        raise HTTPException(500, f"Stage error: {e}")


# ── POST /dev/hypothesis_scoring ──────────────────────────────────
@router.post("/hypothesis_scoring")
async def dev_hypothesis_scoring():
    """
    Run stage_hypothesis_scoring (beam cut) on the current dev state.
    Returns active and pruned paths with scores.
    """
    global _dev_state   # must be declared before ANY use of _dev_state in this function

    if _dev_state is None:
        raise HTTPException(400, "No active dev session. Run generate_hypotheses first.")

    from agents.stages import stage_hypothesis_scoring

    log.info("  [dev] hypothesis_scoring")
    try:
        _dev_state = await stage_hypothesis_scoring(_dev_state)
        return {
            "status": "ok",
            "active_paths": [
                {"id": p.id, "text": p.text, "score": p.score}
                for p in _dev_state.paths if p.status == "active"
            ],
            "pruned_paths": [
                {"id": p.id, "text": p.text, "score": p.score}
                for p in _dev_state.pruned_paths
            ],
        }
    except Exception as e:
        log.error(f"  [dev] hypothesis_scoring failed: {e}")
        raise HTTPException(500, f"Stage error: {e}")


# ── POST /dev/add_signal ──────────────────────────────────────────
@router.post("/add_signal")
async def dev_add_signal(req: AddSignalRequest):
    """
    Manually inject one EBM evidence signal into the dev graph.
    Creates a dev state with an empty query string if none exists.
    Calls graph.add_signal() then graph.resolve_status().
    Returns the updated canonical node.
    """
    global _dev_state
    if _dev_state is None:
        _dev_state = PipelineState(problem="[dev injection]",
                                   complexity=Complexity.RESEARCH)

    graph = _dev_state.graph
    log.info(f"  [dev] add_signal: study_type={req.study_type} claim='{req.claim[:60]}'")

    try:
        nid = graph.add_signal(
            claim=req.claim,
            study_type=req.study_type,
            citation=req.citation,
        )
        graph.resolve_status()
    except Exception as e:
        log.error(f"  [dev] add_signal failed: {e}")
        raise HTTPException(500, f"Graph error: {e}")

    # Find and return the affected node
    node = next((n for n in graph.nodes if n.id == nid), None)
    if not node:
        raise HTTPException(500, "Node not found after insertion")

    return {
        "status":         "ok",
        "node_id":        node.id,
        "claim":          node.claim,
        "node_status":    node.status,
        "evidence_weight": node.evidence_weight,
        "study_types":    node.study_types,
        "citations":      node.citations,
        "is_canonical":   node.is_canonical,
        "total_graph_nodes": len(graph.nodes),
    }


# ── GET /dev/graph_stats ──────────────────────────────────────────
@router.get("/graph_stats")
async def dev_graph_stats():
    """
    Return a count of graph nodes grouped by status.
    Counts canonical, verified, candidate, contested, superseded,
    hypothesis, invalidated, and active nodes.
    """
    if _dev_state is None:
        return {
            "nodes":       0,
            "edges":       0,
            "canonical":   0,
            "verified":    0,
            "candidate":   0,
            "contested":   0,
            "superseded":  0,
            "hypothesis":  0,
            "invalidated": 0,
            "active":      0,
        }

    graph    = _dev_state.graph
    by_stat: dict[str, int] = {
        "canonical":   0,
        "verified":    0,
        "candidate":   0,
        "contested":   0,
        "superseded":  0,
        "hypothesis":  0,
        "invalidated": 0,
        "active":      0,
    }
    for n in graph.nodes:
        key = n.status if n.status in by_stat else "active"
        by_stat[key] = by_stat.get(key, 0) + 1

    return {
        "nodes": len(graph.nodes),
        "edges": len(graph.edges),
        **by_stat,
    }


# ── GET /dev/graphviz ─────────────────────────────────────────────
@router.get("/graphviz")
async def dev_graphviz():
    """
    Return Graphviz DOT source for the current dev graph.
    Returns an empty graph DOT string when no state exists.
    """
    if _dev_state is None or not _dev_state.graph.nodes:
        return {"dot": 'digraph ReasoningGraph { label="Empty graph"; }'}

    try:
        dot = _dev_state.graph.export_graphviz("/tmp/dev_graph.dot")
        return {"dot": dot}
    except Exception as e:
        log.error(f"  [dev] graphviz export failed: {e}")
        raise HTTPException(500, f"Graphviz error: {e}")
