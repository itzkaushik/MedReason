"""
core/state.py
=============
Pipeline state dataclasses: Fact, Finding, CrossPollNote, Draft, PipelineState.
Imports from core.schemas and core.graph only.

Phase 7 (Search-Based Scientific Belief Network):
  - New dataclass HypothesisPath: one beam-search reasoning path.
  - PipelineState gains `paths` and `pruned_paths` for beam-search flow.
  - All pre-Phase-7 fields are preserved unchanged (legacy compatibility).
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from core.schemas import (
    MAX_DRAFT_CHARS, STATE_TOKEN_BUDGET, MIN_SEVERITY_REVISE,
    COMPRESS_AFTER_ITER, Complexity, PaperResult,
)
from core.graph import ReasoningGraph, cosine_similarity  # Phase 7.2: moved to core.graph

log = logging.getLogger(__name__)

# cosine_similarity is re-exported here so existing callers (agents/stages.py)
# that import it from core.state continue to work without change.

# ══════════════════════════════════════════════════════════════════
# CORE DATA CLASSES  (legacy — preserved intact)
# ══════════════════════════════════════════════════════════════════

@dataclass
class Fact:
    claim:      str
    source:     str
    confidence: str
    iteration:  int = 0

@dataclass
class Finding:
    flaw:           str
    severity:       int
    is_fundamental: bool
    fix_suggestion: str
    iteration:      int = 0

@dataclass
class CrossPollNote:
    text:             str
    source_model:     str
    rejection_reason: str
    confidence:       float = 0.5

@dataclass
class Draft:
    model:             str
    answer:            str
    assumptions:       list[str]
    reasoning_steps:   list[str]
    uncertainties:     list[str]
    uncertainty_score: float = 5.0

    def truncated_answer(self) -> str:
        return self.answer[:MAX_DRAFT_CHARS]

    def composite_score(self) -> float:
        return (len(self.reasoning_steps)
                - len(self.assumptions) * 0.5
                - self.uncertainty_score)

# ══════════════════════════════════════════════════════════════════
# PHASE 7: HYPOTHESIS PATH
# ══════════════════════════════════════════════════════════════════

@dataclass
class HypothesisPath:
    """
    One beam-search reasoning path produced by stage_generate_hypotheses.

    Lifecycle:
      stage_generate_hypotheses  → creates paths (status="active")
      stage_evidence_gathering   → populates evidence_summary
      stage_hypothesis_scoring   → sets score; low-scoring paths → status="pruned"
                                   and are moved to state.pruned_paths
      stage_synthesize           → uses only active paths

    Fields:
      id               – short slug matching HypothesisItem.id (e.g. "h1")
      text             – the hypothesis text (immutable after creation)
      score            – net evidence score: Σ support_weight − Σ contest_weight
      status           – "active" | "pruned"
      evidence_summary – brief narrative from stage_evidence_gathering
    """
    id:               str
    text:             str
    score:            float = 0.0
    status:           str   = "active"   # "active" | "pruned"
    evidence_summary: str   = ""

# ══════════════════════════════════════════════════════════════════
# PIPELINE STATE
# ══════════════════════════════════════════════════════════════════

@dataclass
class PipelineState:
    problem:                str
    job_id:                 str                  = field(default_factory=lambda: str(uuid.uuid4())[:8])
    complexity:             Complexity           = Complexity.MODERATE
    iteration:              int                  = 0
    # ── legacy draft fields (preserved — do not remove) ──────────
    drafts:                 list[Draft]          = field(default_factory=list)
    working_draft:          Optional[Draft]      = None
    # ── Phase 7: beam-search hypothesis paths ────────────────────
    paths:                  list[HypothesisPath] = field(default_factory=list)
    pruned_paths:           list[HypothesisPath] = field(default_factory=list)
    # ── remaining legacy fields (preserved) ──────────────────────
    test_suite:             list[str]            = field(default_factory=list)
    validation_criteria:    list[str]            = field(default_factory=list)
    cross_pollination:      list[CrossPollNote]  = field(default_factory=list)
    findings:               list[Finding]        = field(default_factory=list)
    verified_facts:         list[Fact]           = field(default_factory=list)
    tool_facts:             list[Fact]           = field(default_factory=list)
    unresolved_questions:   list[str]            = field(default_factory=list)
    graph:                  ReasoningGraph       = field(default_factory=ReasoningGraph)
    final_answer:           str                  = ""
    monoculture_warning:    str                  = ""
    compressed:             bool                 = False
    local_model_active:     bool                 = False
    stage_timings:          dict[str, float]     = field(default_factory=dict)
    stage_tokens:           dict[str, int]       = field(default_factory=dict)
    critic_scores:          list[float]          = field(default_factory=list)
    draft_divergence:       float                = 0.0
    revisions_skipped:      int                  = 0
    tool_calls_made:        int                  = 0
    safety_reroutes:        int                  = 0
    revision_loop_count:    int                  = 0
    initial_graph:          Optional[ReasoningGraph] = None
    literature_papers:      list[PaperResult]    = field(default_factory=list)
    error_caught_by:        dict[str, int]       = field(default_factory=lambda: {
                                                         "critic": 0, "tool": 0,
                                                         "adversarial": 0, "verifier": 0})
    _sse_events:            deque                = field(default_factory=deque)

    def __post_init__(self):
        """V9-3: seed graph from initial_graph if supplied."""
        if self.initial_graph is not None:
            self.graph = self.initial_graph
            log.info(f"  [state] Seeded from initial_graph: "
                     f"{len(self.graph.nodes)} nodes, "
                     f"{len(self.graph.edges)} edges")

    def emit(self, event_type: str, message: str):
        self._sse_events.append({"type": event_type,
                                  "message": message, "t": time.time()})

    def estimate_tokens(self) -> int:
        parts = [self.problem,
                 " ".join(f.claim for f in self.verified_facts),
                 " ".join(f.claim for f in self.tool_facts),
                 " ".join(f.flaw for f in self.findings),
                 " ".join(self.unresolved_questions),
                 " ".join(n.claim for n in self.graph.nodes)]
        if self.working_draft:
            parts += [self.working_draft.answer]
            parts += self.working_draft.reasoning_steps
            parts += self.working_draft.assumptions
        # Phase 7: include hypothesis texts in token estimate
        parts += [p.text for p in self.paths]
        return sum(len(p) for p in parts) // 4

    def compress_state(self):
        log.info("  [compress] Migrating state to reasoning graph")
        for f in self.verified_facts:
            self.graph.add_claim(
                f.claim, 0.9 if f.confidence == "deterministic" else 0.6,
                f.source, "verified")
        for f in self.tool_facts:
            self.graph.add_claim(
                f.claim, 0.95 if f.confidence == "deterministic" else 0.5,
                f.source, "verified")
        for f in self.findings:
            if f.severity >= MIN_SEVERITY_REVISE:
                self.graph.add_claim(
                    f"FLAW: {f.flaw} → FIX: {f.fix_suggestion}",
                    0.8, "critic", "active")
                self.graph.invalidate(f.flaw[:40])
        for note in self.cross_pollination:
            self.graph.add_claim(
                f"SALVAGED[conf={note.confidence:.1f}|"
                f"rejected_because='{note.rejection_reason[:60]}']: {note.text}",
                note.confidence, "cross_poll", "active")
        self.verified_facts       = []
        self.findings             = [f for f in self.findings if f.severity >= 8]
        self.unresolved_questions = self.unresolved_questions[-3:]
        if self.working_draft:
            self.working_draft.reasoning_steps = self.working_draft.reasoning_steps[:5]
            self.working_draft.assumptions     = self.working_draft.assumptions[:4]
        self.compressed = True
        log.info(f"  [compress] Graph: {len(self.graph.nodes)} nodes")

    def trim_to_budget(self):
        if self.estimate_tokens() < STATE_TOKEN_BUDGET:
            return
        if not self.compressed and self.iteration >= COMPRESS_AFTER_ITER:
            self.compress_state()
            return
        log.info(f"  [budget] Hard trim (~{self.estimate_tokens()} tok)")
        self.findings             = sorted(self.findings, key=lambda f: -f.severity)[:5]
        self.verified_facts       = self.verified_facts[-5:]
        self.tool_facts           = self.tool_facts[-5:]
        self.unresolved_questions = self.unresolved_questions[-4:]
        if self.working_draft:
            self.working_draft.reasoning_steps = self.working_draft.reasoning_steps[:6]
            self.working_draft.assumptions     = self.working_draft.assumptions[:4]

    def synthesis_input(self) -> str:
        if self.graph.nodes:
            return self.graph.to_synthesis_prompt()
        ctx: dict = {
            "problem":           self.problem,
            "solution_skeleton": (self.working_draft.reasoning_steps[:8]
                                  if self.working_draft else []),
            "assumptions":       (self.working_draft.assumptions[:6]
                                  if self.working_draft else []),
            "tool_verified":     [f.claim for f in self.tool_facts
                                  if f.confidence == "deterministic"][:5],
            "llm_verified":      [f.claim for f in self.verified_facts][:4],
            "invalidated":       [f.flaw for f in self.findings
                                  if f.is_fundamental][:4],
            "required_changes":  [f.fix_suggestion for f in self.findings
                                  if f.severity >= MIN_SEVERITY_REVISE][:5],
            "open_constraints":  self.unresolved_questions[:4],
        }
        if self.cross_pollination:
            ctx["salvaged_insights"] = [
                {"text": n.text, "confidence": n.confidence,
                 "rejected_because": n.rejection_reason}
                for n in self.cross_pollination[:5]
            ]
        return json.dumps(ctx, indent=2)

    def reconcile(self):
        seen, deduped = set(), []
        for f in self.findings:
            k = f.flaw[:60]
            if k not in seen:
                seen.add(k); deduped.append(f)
        self.findings = [f for f in deduped
                         if f.severity >= 5 or f.iteration == self.iteration][-10:]
        seen_f, deduped_f = set(), []
        for f in self.verified_facts:
            k = f.claim[:60]
            if k not in seen_f:
                seen_f.add(k); deduped_f.append(f)
        self.verified_facts       = deduped_f[-10:]
        self.unresolved_questions = list(set(self.unresolved_questions))[-8:]
