"""
core/router.py
==============
Stage gate definitions, complexity routing guardrail, and the pure
determine_next_stage() state machine router.

PRESERVED INTACT (Phase 3 constraint):
  - Infinite loop guard: `if state.revision_loop_count >= MAX_REVISION_LOOPS`
  - V10-P1 VERIFY branch predicate fix (proper `or` grouping with parentheses)
"""

from __future__ import annotations

import logging

from core.schemas import (
    Complexity, PipelineStage, TERMINAL_STAGES,
    COMPLEXITY_KEYWORDS, COMPLEXITY_TOKEN_FLOOR, RESEARCH_KEYWORDS,
    MAX_REVISION_LOOPS, MAX_CRITIQUE_ITER, MIN_SEVERITY_REVISE, DELTA_STOP,
    _COMPLEXITY_ORDER,
)
from core.state import PipelineState

log = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════
# STAGE GATES
# ══════════════════════════════════════════════════════════════════

STAGE_GATES = {
    Complexity.SIMPLE:   ["draft_single", "synthesize"],
    Complexity.MODERATE: ["draft_parallel", "tests", "eliminate", "critique",
                          "revise", "synthesize", "verify"],
    # Phase 7: COMPLEX and RESEARCH use the beam-search hypothesis flow.
    # "adversarial_pre_synthesize" signals that ADVERSARIAL runs BEFORE SYNTHESIZE
    # (challenging hypotheses + evidence rather than a final answer).
    Complexity.COMPLEX:  ["generate_hypotheses", "evidence_gathering",
                          "hypothesis_scoring", "adversarial_pre_synthesize",
                          "synthesize"],
    Complexity.RESEARCH: ["generate_hypotheses", "evidence_gathering",
                          "hypothesis_scoring", "adversarial_pre_synthesize",
                          "synthesize"],
}

# ══════════════════════════════════════════════════════════════════
# COMPLEXITY FLOOR  (F3 + V10-P3)
# ══════════════════════════════════════════════════════════════════

def _complexity_floor(problem: str, llm_result: Complexity) -> Complexity:
    """Deterministic guardrail; RESEARCH keywords override floor."""
    words  = problem.lower().split()
    tokens = len(words)

    if any(kw in problem.lower() for kw in RESEARCH_KEYWORDS):
        floor = Complexity.RESEARCH
    elif any(kw in problem.lower() for kw in COMPLEXITY_KEYWORDS):
        floor = Complexity.MODERATE
    elif tokens > COMPLEXITY_TOKEN_FLOOR:
        floor = Complexity.MODERATE
    else:
        floor = Complexity.SIMPLE

    llm_idx   = _COMPLEXITY_ORDER.index(llm_result)
    floor_idx = _COMPLEXITY_ORDER.index(floor)
    final     = _COMPLEXITY_ORDER[max(llm_idx, floor_idx)]
    if final != llm_result:
        log.info(f"  [guardrail] Complexity raised {llm_result} → {final}")
    return final

# ══════════════════════════════════════════════════════════════════
# STATE MACHINE ROUTER
# ══════════════════════════════════════════════════════════════════

def determine_next_stage(state: PipelineState,
                          current: PipelineStage) -> PipelineStage:
    """
    Pure routing function — no side effects, no awaits.

    V10-P1 FIX: VERIFY branch predicate now properly groups the `or`
      with parentheses so both sub-conditions share the iteration check:
        f.iteration == state.iteration and ("Code check" in f.flaw or f.severity >= 8)

    PRESERVED (Phase 3): infinite loop guard via revision_loop_count.

    Phase 7: COMPLEX and RESEARCH route through the beam-search flow:
      ROUTE → GENERATE_HYPOTHESES → EVIDENCE_GATHERING → HYPOTHESIS_SCORING
            → ADVERSARIAL → SYNTHESIZE → COMPLETE
    GENERATE_TESTS is handled by stage_route (batched) for all tiers.
    """
    stages = STAGE_GATES[state.complexity]

    if current == PipelineStage.ROUTE:
        # Phase 7: beam-search tiers enter hypothesis generation first
        if "generate_hypotheses" in stages:
            return PipelineStage.GENERATE_HYPOTHESES
        if "literature_search" in stages:
            return PipelineStage.LITERATURE_SEARCH
        return (PipelineStage.GENERATE_TESTS
                if "tests" in stages else PipelineStage.DRAFT)

    # ── Phase 7: beam-search chain ───────────────────────────────
    if current == PipelineStage.GENERATE_HYPOTHESES:
        return PipelineStage.EVIDENCE_GATHERING

    if current == PipelineStage.EVIDENCE_GATHERING:
        return PipelineStage.HYPOTHESIS_SCORING

    if current == PipelineStage.HYPOTHESIS_SCORING:
        # Adversarial debate before synthesis (pre-synthesize flag)
        if "adversarial_pre_synthesize" in stages:
            return PipelineStage.ADVERSARIAL
        return PipelineStage.SYNTHESIZE

    # ── Legacy chain ─────────────────────────────────────────────
    if current == PipelineStage.LITERATURE_SEARCH:
        return (PipelineStage.GENERATE_TESTS
                if "tests" in stages else PipelineStage.DRAFT)

    if current == PipelineStage.GENERATE_TESTS:
        return PipelineStage.DRAFT

    if current == PipelineStage.DRAFT:
        return (PipelineStage.ELIMINATE
                if "eliminate" in stages else PipelineStage.TOOL_GROUNDING)

    if current == PipelineStage.ELIMINATE:
        return PipelineStage.TOOL_GROUNDING

    if current == PipelineStage.TOOL_GROUNDING:
        return (PipelineStage.CRITIQUE
                if "critique" in stages else PipelineStage.SYNTHESIZE)

    if current == PipelineStage.CRITIQUE:
        critical   = [f for f in state.findings
                      if f.severity >= 9 and f.is_fundamental]
        if critical:
            return PipelineStage.REVISE
        actionable = [f for f in state.findings if f.severity >= MIN_SEVERITY_REVISE]
        if actionable and "revise" in stages and state.iteration < MAX_CRITIQUE_ITER:
            return PipelineStage.REVISE
        if len(state.critic_scores) >= 2:
            delta = state.critic_scores[-1] - state.critic_scores[-2]
            if abs(delta) < DELTA_STOP:
                return PipelineStage.SYNTHESIZE
        return PipelineStage.SYNTHESIZE

    if current == PipelineStage.REVISE:
        if (state.iteration < MAX_CRITIQUE_ITER
                and state.revision_loop_count == 0):
            return PipelineStage.CRITIQUE
        return PipelineStage.SYNTHESIZE

    if current == PipelineStage.SYNTHESIZE:
        if "verify" in stages:
            return PipelineStage.VERIFY
        if "adversarial" in stages:
            return PipelineStage.ADVERSARIAL
        return PipelineStage.COMPLETE

    if current == PipelineStage.VERIFY:
        # V10-P1 FIX: parentheses ensure both sub-conditions share iteration check
        # PRESERVED (Phase 3): infinite loop guard below
        fresh_verify_findings = [
            f for f in state.findings
            if f.iteration == state.iteration
            and ("Code check" in f.flaw or f.severity >= 8)
        ]
        if not fresh_verify_findings:
            if "adversarial" in stages:
                return PipelineStage.ADVERSARIAL
            return PipelineStage.COMPLETE

        # ── PRESERVED: Infinite Loop Guard ──────────────────────
        if state.revision_loop_count >= MAX_REVISION_LOOPS:
            log.warning(
                f"  [router] revision_loop_count={state.revision_loop_count} "
                f">= MAX_REVISION_LOOPS={MAX_REVISION_LOOPS} — "
                "forcing COMPLETE to prevent infinite loop")
            state.emit("warning",
                       f"Max revision loops ({MAX_REVISION_LOOPS}) reached; "
                       "completing with best available answer")
            return PipelineStage.COMPLETE
        # ────────────────────────────────────────────────────────

        return PipelineStage.REVISE

    if current == PipelineStage.ADVERSARIAL:
        # Phase 7: when adversarial runs BEFORE synthesis (pre-synthesize flag),
        # route to SYNTHESIZE.  Legacy flow (adversarial after verify) → COMPLETE.
        if "adversarial_pre_synthesize" in stages:
            return PipelineStage.SYNTHESIZE
        return PipelineStage.COMPLETE

    return PipelineStage.COMPLETE   # safety net
