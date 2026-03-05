"""
core/engine.py
==============
Main pipeline orchestrator: run_pipeline() state machine loop.
V10-P5: auto-saves runs to research_runs/, appends metrics CSV, export_dataset().
"""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import pathlib
import time
import uuid
from collections import defaultdict
from typing import Optional

from core.schemas import (
    Complexity, PipelineStage, TERMINAL_STAGES, COMPRESS_AFTER_ITER,
)
from core.state import PipelineState
from core.graph import ReasoningGraph
from core.router import determine_next_stage

from agents.stages import (
    stage_route, stage_literature_search, stage_generate_tests,
    stage_draft, stage_eliminate, stage_tool_grounding,
    stage_critique, stage_revise, stage_synthesize,
    stage_verify, stage_adversarial,
    # Phase 7: beam-search stages
    stage_generate_hypotheses, stage_evidence_gathering,
    stage_hypothesis_scoring,
)

log = logging.getLogger(__name__)

# V10-P5: persistence paths
RESEARCH_RUNS_DIR = pathlib.Path("research_runs")
METRICS_LOG_PATH  = pathlib.Path("research_metrics.log")

# Active jobs registry (consumed by api/sse.py and api/routes.py)
_active_jobs: dict[str, PipelineState] = {}
_run_stats:   dict[str, list]          = defaultdict(list)

# ══════════════════════════════════════════════════════════════════
# INSTRUMENTATION
# ══════════════════════════════════════════════════════════════════

def record_run(state: PipelineState, t: float):
    from agents.llm import get_dlq
    for k, v in state.error_caught_by.items():
        _run_stats[f"error_{k}"].append(v)
    _run_stats["tokens"].append(sum(state.stage_tokens.values()))
    _run_stats["time"].append(t)
    _run_stats["tool_calls"].append(state.tool_calls_made)
    _run_stats["compressed"].append(int(state.compressed))
    _run_stats["safety_reroutes"].append(state.safety_reroutes)
    _run_stats["cross_poll"].append(len(state.cross_pollination))
    _run_stats["divergence"].append(state.draft_divergence)

def architecture_tuning_report() -> dict:
    from agents.llm import get_dlq
    n = len(_run_stats.get("tokens", []))
    if n == 0:
        return {}
    te = max(sum(_run_stats[f"error_{k}"]
                 for k in ["critic", "tool", "adversarial", "verifier"]), 1)
    return {
        "runs":             n,
        "avg_tokens":       sum(_run_stats["tokens"]) / n,
        "avg_time_s":       sum(_run_stats["time"]) / n,
        "avg_tool_calls":   sum(_run_stats["tool_calls"]) / n,
        "state_compressed": f"{sum(_run_stats['compressed'])}/{n}",
        "safety_reroutes":  sum(_run_stats["safety_reroutes"]),
        "avg_cross_poll":   sum(_run_stats["cross_poll"]) / n,
        "avg_divergence":   sum(_run_stats["divergence"]) / n,
        "critic_pct":       sum(_run_stats["error_critic"])      / te * 100,
        "tool_pct":         sum(_run_stats["error_tool"])        / te * 100,
        "adversarial_pct":  sum(_run_stats["error_adversarial"]) / te * 100,
        "verifier_pct":     sum(_run_stats["error_verifier"])    / te * 100,
        "dlq_size":         len(get_dlq()),
    }

def print_report(state: PipelineState, total_time: float):
    from agents.llm import get_dlq
    total_tokens = sum(state.stage_tokens.values())
    total_caught = sum(state.error_caught_by.values()) or 1
    print("\n" + "═" * 68)
    print(f"  REPORT v10  [{state.job_id}]")
    print("═" * 68)
    if state.monoculture_warning:
        print(f"  {state.monoculture_warning}\n")
    print(f"  Complexity      : {state.complexity.value}")
    print(f"  Total time      : {total_time:.1f}s")
    print(f"  Total tokens    : {total_tokens:,}")
    print(f"  Tool calls      : {state.tool_calls_made}")
    print(f"  State compress  : {state.compressed}")
    print(f"  Graph nodes     : {len(state.graph.nodes)}")
    print(f"  Cross-poll notes: {len(state.cross_pollination)}")
    print(f"  Draft divergence: {state.draft_divergence:.2f}")
    print(f"  Safety reroutes : {state.safety_reroutes}")
    print(f"  Test cases gen  : {len(state.test_suite)}")
    print(f"  Literature papers:{len(state.literature_papers)}")
    print(f"  DLQ size        : {len(get_dlq())}")
    print(f"  Revision loops  : {state.revision_loop_count}")
    print(f"  Iter / skip     : {state.iteration} / {state.revisions_skipped}")
    print()
    print("  Stage breakdown:")
    for stage, t in state.stage_timings.items():
        tok = state.stage_tokens.get(stage, 0)
        print(f"    {stage:<36} {t:5.1f}s   {tok:>6} tok")
    print()
    print("  Error detection:")
    for source, count in state.error_caught_by.items():
        pct = count / total_caught * 100
        print(f"    {source:<36} {count:>2}  ({pct:.0f}%)")
    if state.critic_scores:
        deltas = [round(state.critic_scores[i] - state.critic_scores[i - 1], 1)
                  for i in range(1, len(state.critic_scores))]
        print(f"\n  Critic scores : {[round(s, 1) for s in state.critic_scores]}")
        print(f"  Score deltas  : {deltas}")
    print("═" * 68 + "\n")

# ══════════════════════════════════════════════════════════════════
# V10-P5: PERSISTENCE & TELEMETRY
# ══════════════════════════════════════════════════════════════════

def _state_to_dict(state: PipelineState, total_time: float) -> dict:
    return {
        "job_id":           state.job_id,
        "problem":          state.problem,
        "complexity":       state.complexity.value,
        "final_answer":     state.final_answer,
        "total_time_s":     round(total_time, 2),
        "total_tokens":     sum(state.stage_tokens.values()),
        "revision_loops":   state.revision_loop_count,
        "error_caught_by":  state.error_caught_by,
        "graph": {
            "nodes": [vars(n) for n in state.graph.nodes],
            "edges": [vars(e) for e in state.graph.edges],
        },
        "literature_papers": [
            {"title": p.title, "citation_id": p.citation_id(),
             "source": p.source, "year": p.year}
            for p in state.literature_papers
        ],
        "stage_timings":    state.stage_timings,
        "stage_tokens":     state.stage_tokens,
        "monoculture_warn": state.monoculture_warning,
    }

def save_run(state: PipelineState, total_time: float) -> pathlib.Path:
    RESEARCH_RUNS_DIR.mkdir(exist_ok=True)
    out_path = RESEARCH_RUNS_DIR / f"{state.job_id}.json"
    payload  = _state_to_dict(state, total_time)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info(f"  [persist] Run saved → {out_path}")
    return out_path

def append_metrics(state: PipelineState, total_time: float) -> None:
    row = [
        state.job_id,
        state.problem[:80].replace(",", " "),
        state.complexity.value,
        round(total_time, 2),
        sum(state.stage_tokens.values()),
        state.revision_loop_count,
        state.error_caught_by.get("critic", 0),
        state.error_caught_by.get("tool", 0),
        state.error_caught_by.get("adversarial", 0),
        state.error_caught_by.get("verifier", 0),
    ]
    write_header = not METRICS_LOG_PATH.exists()
    with METRICS_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "job_id", "problem_snippet", "complexity", "runtime_s", "tokens",
                "revision_loops", "critic_errors", "tool_errors",
                "adv_errors", "ver_errors",
            ])
        writer.writerow(row)
    log.info(f"  [metrics] Appended to {METRICS_LOG_PATH}")

def export_dataset(output_path: str = "finetune_dataset.jsonl",
                   runs_dir: str | None = None) -> int:
    source_dir = pathlib.Path(runs_dir or RESEARCH_RUNS_DIR)
    if not source_dir.exists():
        log.warning(f"  [export] {source_dir} not found")
        return 0
    count = 0
    with open(output_path, "w", encoding="utf-8") as out:
        for json_file in sorted(source_dir.glob("*.json")):
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
                if not data.get("final_answer"):
                    continue
                record = {
                    "problem":         data["problem"],
                    "solution":        data["final_answer"],
                    "reasoning_graph": data.get("graph", {}),
                    "complexity":      data.get("complexity"),
                    "job_id":          data.get("job_id"),
                }
                out.write(json.dumps(record) + "\n")
                count += 1
            except Exception as e:
                log.warning(f"  [export] Skipping {json_file.name}: {e}")
    log.info(f"  [export] {count} records → {output_path}")
    return count

# ══════════════════════════════════════════════════════════════════
# MAIN PIPELINE ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════

async def run_pipeline(problem: str,
                        job_id: Optional[str] = None,
                        initial_graph: Optional[ReasoningGraph] = None) -> str:
    """
    V9-3: optional initial_graph for multi-phase pipelines.
    V10-P5: auto-saves run JSON + appends metrics CSV on completion.
    """
    t_start = time.time()
    state   = PipelineState(
        problem=problem,
        job_id=job_id or str(uuid.uuid4())[:8],
        initial_graph=initial_graph,
    )
    _active_jobs[state.job_id] = state
    current = PipelineStage.ROUTE

    while current not in TERMINAL_STAGES:
        state.emit("stage", f"→ {current.value}")
        log.info(f"[state-machine] stage={current.value}  "
                 f"iter={state.iteration}  rev_loops={state.revision_loop_count}")

        if current == PipelineStage.ROUTE:
            state = await stage_route(state)

        elif current == PipelineStage.LITERATURE_SEARCH:
            state = await stage_literature_search(state)

        elif current == PipelineStage.GENERATE_TESTS:
            state = await stage_generate_tests(state)

        # ── Phase 7: beam-search stages ──────────────────────────
        elif current == PipelineStage.GENERATE_HYPOTHESES:
            state = await stage_generate_hypotheses(state)

        elif current == PipelineStage.EVIDENCE_GATHERING:
            state = await stage_evidence_gathering(state)

        elif current == PipelineStage.HYPOTHESIS_SCORING:
            state = await stage_hypothesis_scoring(state)
        # ─────────────────────────────────────────────────────────

        elif current == PipelineStage.DRAFT:
            state = await stage_draft(state)

        elif current == PipelineStage.ELIMINATE:
            state = await stage_eliminate(state)

        elif current == PipelineStage.TOOL_GROUNDING:
            state = await stage_tool_grounding(state)

        elif current == PipelineStage.CRITIQUE:
            state.iteration += 1
            state, _score, _delta = await stage_critique(state)
            if state.iteration >= COMPRESS_AFTER_ITER and not state.compressed:
                state.compress_state()

        elif current == PipelineStage.REVISE:
            is_verify_revision = (
                state.final_answer != ""
                and any(
                    f.iteration == state.iteration
                    and ("Code check" in f.flaw or f.severity >= 8)
                    for f in state.findings
                )
            )
            if is_verify_revision:
                state.revision_loop_count += 1
                log.info(f"  [state-machine] revision_loop_count → "
                         f"{state.revision_loop_count}")
            state = await stage_revise(state)

        elif current == PipelineStage.SYNTHESIZE:
            state = await stage_synthesize(state)

        elif current == PipelineStage.VERIFY:
            state = await stage_verify(state)

        elif current == PipelineStage.ADVERSARIAL:
            state = await stage_adversarial(state)

        current = determine_next_stage(state, current)

    total_time = time.time() - t_start
    record_run(state, total_time)
    print_report(state, total_time)
    save_run(state, total_time)
    append_metrics(state, total_time)
    state.emit("done", state.final_answer[:200])
    return state.final_answer
