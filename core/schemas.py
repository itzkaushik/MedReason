"""
core/schemas.py
===============
All Pydantic models, Enums (Complexity, PipelineStage), the PaperResult
dataclass, and global constants.  Every other module imports from here;
this file MUST NOT import from any other internal module to avoid cycles.

Phase 7 (Search-Based Scientific Belief Network):
  - NodeStatus enum (HYPOTHESIS → CANONICAL → VERIFIED → CONTESTED/SUPERSEDED)
  - StudyType enum + STUDY_TYPE_WEIGHTS dict for EBM evidence weighting
  - New PipelineStage values: GENERATE_HYPOTHESES, EVIDENCE_GATHERING,
    HYPOTHESIS_SCORING
  - Updated PaperClaimItem: study_type + evidence_weight fields
  - New Pydantic output schemas: HypothesesOutput, EvidenceGatheringOutput,
    HypothesisScoringOutput
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from pydantic import BaseModel

# ══════════════════════════════════════════════════════════════════
# GLOBAL CONSTANTS
# ══════════════════════════════════════════════════════════════════

MAX_DRAFT_CHARS           = 6_000
LLM_TIMEOUT_SECS          = 45
STATE_TOKEN_BUDGET        = 10_000
MIN_SEVERITY_REVISE       = 6
COMPRESS_AFTER_ITER       = 1
DIVERGENCE_WARN_THRESHOLD = 0.85

COMPLEXITY_KEYWORDS = {
    "design", "architecture", "diagnose", "optimize", "algorithm",
    "distributed", "system", "scalab", "trade", "failure", "debug",
    "implement", "engineer", "bottleneck", "latency", "consistency",
}
COMPLEXITY_TOKEN_FLOOR = 80

RESEARCH_KEYWORDS = {
    "literature", "survey", "review", "paper", "study", "citation",
    "published", "journal", "arxiv", "pubmed", "research", "evidence",
    "empirical", "experiment", "hypothesis", "findings", "dataset",
    "meta-analysis", "systematic", "peer-reviewed",
}

MAX_REVISION_LOOPS = 3
MAX_CRITIQUE_ITER  = 2
DELTA_STOP         = 0.5

# Phase 7: Beam-search hypothesis pruning thresholds
HYPOTHESIS_SCORE_THRESHOLD = 0.3   # net score below this → path pruned
HYPOTHESIS_BEAM_WIDTH      = 3     # max surviving paths after scoring
LOCALIZED_SUBGRAPH_THRESHOLD = 0.55  # cosine threshold for get_localized_subgraph

# ══════════════════════════════════════════════════════════════════
# ENUMS
# ══════════════════════════════════════════════════════════════════

class Complexity(str, Enum):
    SIMPLE   = "simple"
    MODERATE = "moderate"
    COMPLEX  = "complex"
    RESEARCH = "research"

_COMPLEXITY_ORDER = [
    Complexity.SIMPLE, Complexity.MODERATE, Complexity.COMPLEX, Complexity.RESEARCH
]

# ── Phase 7: Evidence-Based Medicine node lifecycle ───────────────

class NodeStatus(str, Enum):
    """
    Epistemic lifecycle of a graph node.

    Transition diagram:
      HYPOTHESIS  →  CANDIDATE  →  VERIFIED
                               ↘  CONTESTED   (support exists, but contradiction present)
                               ↘  SUPERSEDED  (contradiction outweighs support)
      Any node may be CANONICAL — canonical nodes are immutable claim identifiers
      that accumulate evidence signals via add_signal().

    Backward-compatibility note:
      Legacy string literals "active" and "invalidated" may still appear on nodes
      created by the pre-Phase-7 pipeline.  All new code should use NodeStatus values.
    """
    HYPOTHESIS  = "hypothesis"
    CANDIDATE   = "candidate"
    VERIFIED    = "verified"
    CANONICAL   = "canonical"   # claim text frozen; only evidence_weight changes
    CONTESTED   = "contested"
    SUPERSEDED  = "superseded"

# ── Phase 7: Study-type hierarchy (EBM pyramid) ──────────────────

class StudyType(str, Enum):
    META_ANALYSIS     = "meta_analysis"
    SYSTEMATIC_REVIEW = "systematic_review"
    RCT               = "rct"
    COHORT            = "cohort"
    OBSERVATIONAL     = "observational"
    CASE_REPORT       = "case_report"
    EXPERT_OPINION    = "expert_opinion"

STUDY_TYPE_WEIGHTS: dict[str, float] = {
    StudyType.META_ANALYSIS.value:     1.0,
    StudyType.SYSTEMATIC_REVIEW.value: 0.9,
    StudyType.RCT.value:               0.8,
    StudyType.COHORT.value:            0.5,
    StudyType.OBSERVATIONAL.value:     0.4,
    StudyType.CASE_REPORT.value:       0.2,
    StudyType.EXPERT_OPINION.value:    0.1,
}

class PipelineStage(str, Enum):
    # ── Legacy stages (preserved) ─────────────────────────────────
    ROUTE             = "route"
    LITERATURE_SEARCH = "literature_search"
    GENERATE_TESTS    = "generate_tests"
    DRAFT             = "draft"
    ELIMINATE         = "eliminate"
    TOOL_GROUNDING    = "tool_grounding"
    CRITIQUE          = "critique"
    REVISE            = "revise"
    SYNTHESIZE        = "synthesize"
    VERIFY            = "verify"
    ADVERSARIAL       = "adversarial"
    COMPLETE          = "complete"
    FAILED            = "failed"
    # ── Phase 7: new beam-search stages ───────────────────────────
    GENERATE_HYPOTHESES = "generate_hypotheses"
    EVIDENCE_GATHERING  = "evidence_gathering"
    HYPOTHESIS_SCORING  = "hypothesis_scoring"

TERMINAL_STAGES = {PipelineStage.COMPLETE, PipelineStage.FAILED}

# ══════════════════════════════════════════════════════════════════
# PAPER RESULT  (dataclass, not Pydantic, to avoid heavy deps in rag.py)
# ══════════════════════════════════════════════════════════════════

@dataclass
class PaperResult:
    """Normalised record returned by every research provider."""
    title:          str
    abstract:       str
    authors:        list[str]
    year:           Optional[int]
    doi:            Optional[str]
    citation_count: int = 0
    source:         str = ""   # "arxiv" | "pubmed" | "crossref" | "local"

    def citation_id(self) -> str:
        first = self.authors[0].split()[-1] if self.authors else "Unknown"
        yr    = str(self.year) if self.year else "n.d."
        return f"{first}{yr}"

    def safe_text(self) -> str:
        """Wrap external text in <paper_text> XML tags (prompt-injection guard)."""
        return (
            f"<paper_text source='{self.source}' citation='{self.citation_id()}'>\n"
            f"Title: {self.title}\n"
            f"Authors: {', '.join(self.authors[:4])}\n"
            f"Year: {self.year or 'unknown'}\n"
            f"Abstract: {self.abstract[:1200]}\n"
            f"Citations: {self.citation_count}\n"
            f"</paper_text>"
        )

# ══════════════════════════════════════════════════════════════════
# PYDANTIC SCHEMAS — LEGACY (preserved unchanged)
# ══════════════════════════════════════════════════════════════════

class RouteOutput(BaseModel):
    complexity:        str
    verification_path: str
    reasoning:         str

class RouteAndTestsOutput(BaseModel):
    """Phase 7.4 batch: ROUTE + GENERATE_TESTS in one LLM call."""
    complexity:          str
    verification_path:   str
    reasoning:           str
    test_cases:          list[str] = []
    validation_criteria: list[str] = []

class TestSuiteOutput(BaseModel):
    test_cases:          list[str]
    validation_criteria: list[str]

class DraftOutput(BaseModel):
    answer:            str
    assumptions:       list[str]
    reasoning_steps:   list[str]
    uncertainties:     list[str]
    uncertainty_score: float = 5.0

class BatchedDraftOutput(BaseModel):
    """Phase 7.4 batch: DRAFT_NORMAL + DRAFT_ADVERSARIAL in one LLM call."""
    draft_normal:      str
    draft_adversarial: str
    assumptions:       list[str]
    reasoning_steps:   list[str]
    uncertainties:     list[str]
    uncertainty_score: float = 5.0

class EliminatorOutput(BaseModel):
    verdict:          str
    reason:           str
    strengths:        list[str] = []
    rejection_reason: str       = ""

class FindingItem(BaseModel):
    flaw:           str
    severity:       int
    is_fundamental: bool
    fix_suggestion: str

class CritiqueOutput(BaseModel):
    overall_score:        float
    findings:             list[FindingItem]
    verified_points:      list[str]
    unresolved_questions: list[str]

class CombinedCritiqueOutput(BaseModel):
    """Phase 7.4 batch: CRITIQUE + ELIMINATE salvage in one LLM call."""
    overall_score:        float
    findings:             list[FindingItem]
    verified_points:      list[str]
    unresolved_questions: list[str]
    salvageable_insights: list[str] = []

class ChallengeQualityOutput(BaseModel):
    is_substantive:         bool
    strengthened_challenge: str
    reasoning:              str

class AdversarialOutput(BaseModel):
    verdict:        str
    reasoning:      str
    updated_answer: Optional[str] = None

class VerificationOutput(BaseModel):
    verdict:    str
    issues:     list[str]
    confidence: str

class PaperClaimItem(BaseModel):
    """
    Phase 7: extended with study_type and evidence_weight for EBM scoring.
    evidence_weight is derived from study_type via STUDY_TYPE_WEIGHTS;
    callers may pass it explicitly or leave it at 0.0 to be resolved by
    the graph's add_signal() method.
    """
    claim:           str
    methodology:     str
    limitations:     str
    citation_id:     str
    exact_quote:     str          # V7.1: verbatim snippet used to ground the claim
    study_type:      str = StudyType.OBSERVATIONAL.value
    evidence_weight: float = 0.0  # 0.0 → resolved by STUDY_TYPE_WEIGHTS at ingest

class LiteratureOutput(BaseModel):
    extracted_claims: list[PaperClaimItem]
    key_consensus:    list[str]
    key_disputes:     list[str]

# ══════════════════════════════════════════════════════════════════
# PYDANTIC SCHEMAS — PHASE 7 (new beam-search stages)
# ══════════════════════════════════════════════════════════════════

class HypothesisItem(BaseModel):
    """One distinct reasoning angle produced by stage_generate_hypotheses."""
    id:                str    # short slug, e.g. "h1", "h2"
    hypothesis_text:   str    # the testable claim / angle
    angle:             str    # e.g. "mechanistic", "epidemiological", "therapeutic"
    initial_rationale: str    # LLM's brief justification for exploring this angle

class HypothesesOutput(BaseModel):
    """LLM output schema for GENERATE_HYPOTHESES stage."""
    hypotheses: list[HypothesisItem]  # 3–5 items expected

class EvidenceClaimItem(BaseModel):
    """
    A single evidence claim extracted during EVIDENCE_GATHERING.
    Carries enough metadata for add_signal() to ingest it into the graph.
    """
    claim:                    str
    study_type:               str    # must be a StudyType value
    citation_id:              str
    exact_quote:              str    # verbatim fragment for V7.1 validation
    supports_hypothesis_id:   str    # which HypothesisPath this supports
    contradicts_hypothesis_id: str = ""  # optionally flags a contradiction

class EvidenceGatheringOutput(BaseModel):
    """LLM output schema for EVIDENCE_GATHERING stage (per hypothesis path)."""
    claims:  list[EvidenceClaimItem]
    summary: str = ""  # brief narrative of what the evidence collectively shows

class HypothesisScoreItem(BaseModel):
    """Score record for one hypothesis path after the beam cut."""
    hypothesis_id:        str
    support_weight:       float
    contradiction_weight: float
    net_score:            float
    verdict:              str    # "keep" | "prune"
    reasoning:            str    # justification for the verdict

class HypothesisScoringOutput(BaseModel):
    """LLM output schema for HYPOTHESIS_SCORING stage."""
    scores:                    list[HypothesisScoreItem]
    surviving_hypothesis_ids:  list[str]
    contested_areas:           list[str] = []  # claims flagged as CONTESTED in the graph
