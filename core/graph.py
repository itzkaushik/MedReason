"""
core/graph.py
=============
Epistemic reasoning graph.
V10-P4: citations on GraphNode, expanded edge relations, Graphviz export.

Phase 7 (Search-Based Scientific Belief Network):
  - GraphNode: new EBM fields (evidence_weight, study_types, is_canonical,
    canonical_id, embedding).
  - ReasoningGraph.add_signal(): ingest an evidence signal with EBM weighting;
    canonicalises on cosine > 0.85.  Canonical node claim text is immutable.
  - ReasoningGraph.resolve_status(): promote/demote nodes to VERIFIED /
    CONTESTED / SUPERSEDED based on accumulated support vs contradiction weights.
  - ReasoningGraph.get_localized_subgraph(): return cosine-relevant nodes plus
    their 1-hop neighbours.
  - to_synthesis_prompt() and export_graphviz() extended for new NodeStatus values.
  - load_from_json() extended with graceful defaults for new fields (backward-compat).

PRESERVED INTACT (Phase 3 constraints — do not touch):
  - All existing public methods: add_claim, add_or_merge_claim, get_contradictions,
    add_edge, propagate_confidence, invalidate, to_synthesis_prompt (extended, not
    replaced), save_to_json, load_from_json (extended), export_graphviz (extended).
  - cosine_similarity and _token_vector at module level (imported by core/state.py).
  - _DEDUP_THRESHOLD = 0.85
"""

from __future__ import annotations

import json
import logging
import math
import pathlib
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Literal, Optional

log = logging.getLogger(__name__)

try:
    import graphviz as gviz
    HAS_GRAPHVIZ = True
except ImportError:
    HAS_GRAPHVIZ = False

# ══════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════

EDGE_DIRECTION_INSTRUCTION = (
    "GRAPH EDGE CONVENTION: for 'depends_on' edges, "
    "from_id = the foundational PREMISE, "
    "to_id = the CONCLUSION that depends on it. "
    "Never reverse this direction."
)

EdgeRelation = Literal[
    "supports",
    "contradicts",
    "depends_on",
    "derived_from",
    "evidence_for",
    "invalidates",
]

_CONFIDENCE_PROPAGATING = {"depends_on", "derived_from", "evidence_for"}
_INVALIDATING_RELATIONS  = {"depends_on", "derived_from", "invalidates"}

# Relations that count as *support* in resolve_status()
_SUPPORT_RELATIONS      = {"supports", "evidence_for", "derived_from"}
# Relations that count as *contradiction* in resolve_status()
_CONTRADICTION_RELATIONS = {"contradicts", "invalidates"}

# ══════════════════════════════════════════════════════════════════
# SIMILARITY HELPERS  (moved here from core/state.py — Phase 7.2)
# Kept at module level so both ReasoningGraph and core/state.py can
# import them without introducing a circular dependency.
# ══════════════════════════════════════════════════════════════════

def _token_vector(text: str) -> dict[str, int]:
    words = re.findall(r'\w+', text.lower())
    vec: dict[str, int] = {}
    for w in words:
        vec[w] = vec.get(w, 0) + 1
    return vec

def cosine_similarity(a: str, b: str) -> float:
    va, vb = _token_vector(a), _token_vector(b)
    if not va or not vb:
        return 0.0
    keys  = set(va) | set(vb)
    dot   = sum(va.get(k, 0) * vb.get(k, 0) for k in keys)
    mag_a = math.sqrt(sum(v * v for v in va.values()))
    mag_b = math.sqrt(sum(v * v for v in vb.values()))
    return dot / (mag_a * mag_b) if mag_a and mag_b else 0.0

_DEDUP_THRESHOLD = 0.85   # cosine similarity above which two claims are considered duplicates

# ══════════════════════════════════════════════════════════════════
# FIX 3: Evidence weight ceiling
# ══════════════════════════════════════════════════════════════════

MAX_EVIDENCE_WEIGHT = 5.0   # prevents unbounded weight growth across many runs

# ══════════════════════════════════════════════════════════════════
# FIX 2: Dense embedding support (lazy-loaded MiniLM)
# ══════════════════════════════════════════════════════════════════

try:
    from sentence_transformers import SentenceTransformer as _SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False

# Module-level singleton — loaded once on first call to _get_embedding_model()
_MINIML_MODEL = None

def _get_embedding_model():
    """
    Lazily load sentence-transformers/all-MiniLM-L6-v2.
    Returns the model instance, or None if the package is unavailable or fails.
    The model is cached globally so it is loaded at most once per process.
    """
    global _MINIML_MODEL
    if _MINIML_MODEL is not None:
        return _MINIML_MODEL
    if not HAS_SENTENCE_TRANSFORMERS:
        return None
    try:
        _MINIML_MODEL = _SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2")
        log.info("  [graph] MiniLM-L6-v2 embedding model loaded")
    except Exception as exc:
        log.warning(f"  [graph] Failed to load MiniLM model: {exc}")
    return _MINIML_MODEL

def _embedding_cosine(a: list[float], b: list[float]) -> float:
    """
    Cosine similarity between two dense float vectors.
    Returns 0.0 for mismatched lengths or zero-magnitude vectors.
    """
    if not a or not b or len(a) != len(b):
        return 0.0
    dot   = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(y * y for y in b))
    return dot / (mag_a * mag_b) if mag_a and mag_b else 0.0

# ══════════════════════════════════════════════════════════════════
# DATA CLASSES
# ══════════════════════════════════════════════════════════════════

@dataclass
class GraphNode:
    """
    A single belief node in the epistemic reasoning graph.

    Legacy fields (V10 and earlier):
        id, claim, confidence, source, status, citations

    Phase 7 EBM fields (all default-safe for backward compatibility):
        evidence_weight  – cumulative EBM weight from add_signal() calls.
        study_types      – list of StudyType values that contributed signals.
        is_canonical     – True iff this node was created by add_signal() and
                           serves as an immutable claim identifier.  Canonical
                           nodes accumulate evidence but never change their
                           claim text.
        canonical_id     – self-referential for canonical nodes; points to the
                           canonical node for regular nodes that were merged.
        embedding        – optional dense vector (reserved for future semantic
                           search; not populated by default).
    """
    id:             str
    claim:          str
    confidence:     float
    source:         str
    status:         str             = "active"
    citations:      list[str]       = field(default_factory=list)
    # ── Phase 7 EBM additions ─────────────────────────────────────
    evidence_weight: float          = 0.0
    study_types:     list[str]      = field(default_factory=list)
    is_canonical:    bool           = False
    canonical_id:    Optional[str]  = None
    embedding:       Optional[list[float]] = None

@dataclass
class GraphEdge:
    from_id:  str
    to_id:    str
    relation: str

# ══════════════════════════════════════════════════════════════════
# REASONING GRAPH
# ══════════════════════════════════════════════════════════════════

@dataclass
class ReasoningGraph:
    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)

    # ── LEGACY: create a node directly ───────────────────────────

    def add_claim(self, claim: str, confidence: float,
                  source: str, status: str = "active",
                  citations: list[str] | None = None) -> str:
        nid = f"n{len(self.nodes):03d}"
        self.nodes.append(GraphNode(
            nid, claim, confidence, source, status,
            citations=citations or []))
        return nid

    # ── LEGACY: semantic dedup (Phase 7.2) ───────────────────────

    def add_or_merge_claim(self, claim: str, confidence: float,
                            source: str,
                            citations: list[str] | None = None) -> str:
        """
        Phase 7.2: Semantic deduplication.

        Merges into an existing *non-invalidated / non-superseded* node when
        cosine similarity exceeds _DEDUP_THRESHOLD (0.85):
          - Citations union-merged (order-preserving dedup).
          - Source string extended if distinct.
          - Confidence boosted by 10 % of incoming (capped at 0.95).
        Returns the id of the merged or newly created node.

        Phase 7 note: also skips SUPERSEDED nodes so stale evidence is not
        accidentally reactivated by new signals.
        """
        _skip_statuses = {"invalidated", "superseded"}
        incoming_cites = citations or []
        for node in self.nodes:
            if node.status in _skip_statuses:
                continue
            if cosine_similarity(claim, node.claim) > _DEDUP_THRESHOLD:
                merged_cites    = list(dict.fromkeys(node.citations + incoming_cites))
                node.citations  = merged_cites
                if source and source not in node.source:
                    node.source = f"{node.source}; {source}"
                node.confidence = min(0.95, node.confidence + confidence * 0.1)
                log.info(f"  [graph] Merged '{claim[:40]}' → {node.id} "
                         f"(sim>{_DEDUP_THRESHOLD}, conf={node.confidence:.2f}, "
                         f"cites={len(node.citations)})")
                return node.id
        return self.add_claim(claim, confidence, source,
                              status="active", citations=incoming_cites)

    # ── Phase 7 EBM additions ─────────────────────────────────────

    def _embed_claim(self, text: str) -> Optional[list[float]]:
        """
        FIX 2: Generate a normalised dense embedding for `text` using
        sentence-transformers/all-MiniLM-L6-v2 (the same model used by
        PaperMemoryStore).

        Returns a list[float] on success, or None when:
          - sentence-transformers is not installed, or
          - the model fails to load / encode for any reason.

        The caller (add_signal) falls back to token cosine_similarity when
        None is returned.
        """
        model = _get_embedding_model()
        if model is None:
            return None
        try:
            vec = model.encode(text, normalize_embeddings=True)
            return vec.tolist()
        except Exception as exc:
            log.warning(f"  [graph] _embed_claim failed: {exc}")
            return None

    # ── Phase 7: EBM signal ingest ────────────────────────────────

    def add_signal(self, claim: str, study_type: str,
                   citation: str = "") -> str:
        """
        Phase 7 EBM: Ingest one evidence signal into the graph.

        Algorithm:
          1. Integrity pre-checks (Part 5):
             a. Reject claims with fewer than 10 tokens (too short to be meaningful).
             b. Reject claims with no detectable biomedical entities (noise guard).
          2. Look up evidence_weight from STUDY_TYPE_WEIGHTS (default 0.1).
          3. FIX 2: Compute a MiniLM embedding for the incoming claim.
             Falls back to token cosine_similarity when unavailable.
          4. Scan existing *canonical* nodes for semantic similarity
             (cosine > _DEDUP_THRESHOLD = 0.85, using embeddings when possible).
          5. If a matching canonical exists → merge:
               • FIX 3: evidence_weight = min(old + weight, MAX_EVIDENCE_WEIGHT)
               • study_types  ← union (no duplicates)
               • citations    ← union (order-preserving)
               • confidence   = min(0.95, old + weight × 0.1)
             Canonical nodes are immutable identifiers: their claim text
             NEVER changes after creation.
          6. FIX 1: If no match → create a new canonical node with
             status = NodeStatus.CANONICAL (not CANDIDATE).

        Returns the node id (existing or newly created).
        Raises ValueError when a claim fails integrity checks so callers can
        log and discard gracefully.
        """
        from core.schemas import STUDY_TYPE_WEIGHTS, NodeStatus

        # ── Part 5a: minimum token length guard ──────────────────────
        tokens = re.findall(r'\w+', claim)
        if len(tokens) < 10:
            log.info(
                f"  [graph] rejected short claim ({len(tokens)} tokens): "
                f"'{claim[:80]}'"
            )
            raise ValueError(f"Claim too short ({len(tokens)} tokens < 10): {claim[:80]}")

        # ── Part 5b: biomedical entity guard ─────────────────────────
        # A lightweight heuristic — at least one term from a curated vocabulary
        # must appear in the claim.  This blocks pure methodology/ML sentences
        # without pulling in heavy NLP dependencies.
        _BIOMED_TERMS = {
            # diseases & conditions
            "diabetes", "insulin", "obesity", "cancer", "tumor", "tumour",
            "hypertension", "cardiovascular", "cardiac", "stroke", "alzheimer",
            "parkinson", "asthma", "copd", "hepatitis", "cirrhosis", "sepsis",
            "inflammation", "fibrosis", "atherosclerosis", "arrhythmia",
            # biological molecules & processes
            "glucose", "lipid", "cholesterol", "triglyceride", "cytokine",
            "protein", "enzyme", "receptor", "hormone", "antibody", "antigen",
            "cell", "gene", "dna", "rna", "mrna", "expression", "mutation",
            "pathway", "signaling", "metabolism", "oxidative", "mitochondria",
            "adipose", "hepatic", "pancreatic", "renal", "vascular", "neural",
            # interventions & outcomes
            "drug", "therapy", "treatment", "intervention", "medication",
            "trial", "dose", "clinical", "patient", "biomarker", "risk",
            "mortality", "morbidity", "efficacy", "adverse", "placebo",
            # study-level terms that imply biomedical content
            "randomized", "cohort", "meta-analysis", "systematic review",
            "fasting", "exercise", "diet", "microbiome", "gut", "blood",
        }
        claim_lower = claim.lower()
        has_biomed  = any(term in claim_lower for term in _BIOMED_TERMS)
        if not has_biomed:
            log.info(
                f"  [graph] rejected non-biomedical claim: '{claim[:80]}'"
            )
            raise ValueError(f"No biomedical entities detected in claim: {claim[:80]}")

        weight = STUDY_TYPE_WEIGHTS.get(study_type, 0.1)

        # FIX 2: generate embedding for the incoming claim once
        incoming_embedding: Optional[list[float]] = self._embed_claim(claim)

        # ── Scan canonical nodes for a merge target ───────────────
        for node in self.nodes:
            if not node.is_canonical:
                continue
            if node.status in {"invalidated", "superseded"}:
                continue

            # FIX 2: prefer embedding cosine; fall back to token cosine
            sim: float
            if incoming_embedding is not None:
                # FIX 2 (Patch 2): Only regenerate node.embedding when it is absent.
                # Canonical nodes created in the current session already carry an
                # embedding from their creation call; nodes loaded from old JSON have
                # embedding=None and need one generated here.  Re-computing for nodes
                # that already have an embedding would waste a model round-trip.
                if node.embedding is None:
                    node.embedding = self._embed_claim(node.claim)
                if node.embedding is not None:
                    sim = _embedding_cosine(incoming_embedding, node.embedding)
                else:
                    sim = cosine_similarity(claim, node.claim)  # fallback
            else:
                sim = cosine_similarity(claim, node.claim)      # fallback

            if sim > _DEDUP_THRESHOLD:
                # ── Merge into existing canonical ─────────────────
                # FIX 3: clamp accumulated weight to MAX_EVIDENCE_WEIGHT
                node.evidence_weight = min(
                    node.evidence_weight + weight,
                    MAX_EVIDENCE_WEIGHT,
                )
                if study_type and study_type not in node.study_types:
                    node.study_types.append(study_type)
                if citation and citation not in node.citations:
                    node.citations.append(citation)
                node.confidence = min(0.95, node.confidence + weight * 0.1)
                log.info(
                    f"  [graph] Signal merged → canonical {node.id} "
                    f"(weight_total={node.evidence_weight:.2f}, "
                    f"sim={sim:.3f}, study_type={study_type}, "
                    f"citations={len(node.citations)})"
                )
                return node.id

        # ── No matching canonical — create one ────────────────────
        nid = f"n{len(self.nodes):03d}"
        initial_confidence = min(0.5 + weight * 0.4, 0.95)
        # FIX 1: canonical nodes carry NodeStatus.CANONICAL, not CANDIDATE
        self.nodes.append(GraphNode(
            id=nid,
            claim=claim,
            confidence=initial_confidence,
            source=study_type or "unknown",
            status=NodeStatus.CANONICAL.value,   # FIX 1
            citations=[citation] if citation else [],
            evidence_weight=weight,
            study_types=[study_type] if study_type else [],
            is_canonical=True,
            canonical_id=nid,                    # self-referential
            embedding=incoming_embedding,        # FIX 2: store at creation
        ))
        log.info(
            f"  [graph] New canonical node {nid} "
            f"(study_type={study_type}, weight={weight:.2f}, "
            f"embedding={'yes' if incoming_embedding else 'no'}, "
            f"claim='{claim[:50]}')"
        )
        return nid

    # ── Phase 7: status resolution ────────────────────────────────

    def resolve_status(self) -> None:
        """
        Phase 7 EBM: Re-evaluate each node's status based on accumulated
        support vs contradiction evidence weights.

        Rules (applied in priority order):
          • Node already "invalidated"         → skip (legacy invalidation wins).
          • total_contradiction > total_support → SUPERSEDED
          • total_contradiction > 0            → CONTESTED
          • total_support >= 1.0               → VERIFIED
            (threshold: 1 meta-analysis, 2 systematic reviews, or ~2 RCTs)
          • Otherwise                          → status unchanged (CANDIDATE /
                                                 HYPOTHESIS stays as-is).

        Support and contradiction weights are summed from:
          • The node's own evidence_weight (self-support).
          • Incoming edges whose relation is in _SUPPORT_RELATIONS /
            _CONTRADICTION_RELATIONS, weighted by the source node's
            evidence_weight.
        """
        from core.schemas import NodeStatus

        node_map: dict[str, GraphNode] = {n.id: n for n in self.nodes}

        # Initialise accumulators from each node's own evidence_weight
        support_w:       dict[str, float] = {n.id: n.evidence_weight for n in self.nodes}
        contradiction_w: dict[str, float] = {n.id: 0.0               for n in self.nodes}

        # Accumulate from edges
        for edge in self.edges:
            src = node_map.get(edge.from_id)
            if not src:
                continue
            if edge.relation in _SUPPORT_RELATIONS:
                support_w[edge.to_id] = (
                    support_w.get(edge.to_id, 0.0) + src.evidence_weight)
            elif edge.relation in _CONTRADICTION_RELATIONS:
                contradiction_w[edge.to_id] = (
                    contradiction_w.get(edge.to_id, 0.0) + src.evidence_weight)

        counts = {"verified": 0, "contested": 0, "superseded": 0, "unchanged": 0}

        for node in self.nodes:
            # Respect legacy invalidation — never promote an invalidated node
            if node.status == "invalidated":
                continue

            s = support_w.get(node.id, node.evidence_weight)
            c = contradiction_w.get(node.id, 0.0)

            if c > s:
                node.status = NodeStatus.SUPERSEDED.value
                counts["superseded"] += 1
            elif c > 0.0:
                node.status = NodeStatus.CONTESTED.value
                counts["contested"] += 1
            elif s >= 1.0 and not node.is_canonical:
                # Non-canonical nodes are promoted to VERIFIED when weight meets threshold.
                # Canonical nodes are immutable identifiers — they must NEVER be
                # relabelled VERIFIED; their identity is expressed by CANONICAL status.
                node.status = NodeStatus.VERIFIED.value
                counts["verified"] += 1
            else:
                counts["unchanged"] += 1

            # Safety re-clamp: if any earlier branch accidentally set a canonical
            # node to VERIFIED (e.g. from a loaded JSON or legacy code path),
            # restore it to CANONICAL now.
            if node.is_canonical and node.status == NodeStatus.VERIFIED.value:
                node.status = NodeStatus.CANONICAL.value

        log.info(
            f"  [graph] resolve_status: verified={counts['verified']}, "
            f"contested={counts['contested']}, superseded={counts['superseded']}, "
            f"unchanged={counts['unchanged']}"
        )

    # ── Phase 7: localized subgraph extraction ────────────────────

    def get_localized_subgraph(
        self,
        query_text: str = "",
        query_embedding: Optional[list[float]] = None,
        threshold: Optional[float] = None,
        similarity_threshold: Optional[float] = None,  # preferred alias (Phase 7-C)
        max_nodes: Optional[int] = None,               # cap direct matches (Phase 7-C)
    ) -> "ReasoningGraph":
        """
        Phase 7: Return a subgraph of nodes relevant to a query, plus their
        1-hop neighbours.

        Matching strategy:
          • Primary: cosine similarity on claim text vs query_text
            (uses the same bag-of-words cosine as the rest of the graph).
          • query_embedding is reserved for future dense-vector lookup and is
            currently ignored (plug in a vector store when available).
          • Nodes with similarity > threshold are "direct matches".
          • All nodes connected to a direct match by one edge in either
            direction are included as 1-hop neighbours.

        Parameters:
          threshold / similarity_threshold – cosine floor; similarity_threshold
            takes precedence when both are supplied.  Falls back to the schema
            default (LOCALIZED_SUBGRAPH_THRESHOLD = 0.55) when neither is given.
          max_nodes – if set, only the top-N highest-similarity direct matches
            are kept (1-hop neighbours of those top-N are still included).

        If neither query_text nor query_embedding is provided, returns self
        (no-op, avoids accidental empty subgraphs).
        """
        from core.schemas import LOCALIZED_SUBGRAPH_THRESHOLD

        if not query_text and not query_embedding:
            log.warning("  [graph] get_localized_subgraph called without query — returning full graph")
            return self

        # similarity_threshold takes precedence over legacy threshold param
        effective_threshold = (
            similarity_threshold if similarity_threshold is not None
            else threshold if threshold is not None
            else LOCALIZED_SUBGRAPH_THRESHOLD
        )

        # Stale nodes must never appear in reasoning contexts
        _excluded_from_retrieval = {"invalidated", "superseded"}

        # Collect (node_id, similarity) for all matches above threshold
        scored_matches: list[tuple[str, float]] = []
        for node in self.nodes:
            if node.status in _excluded_from_retrieval:
                continue
            if query_text:
                sim = cosine_similarity(query_text, node.claim)
                if sim > effective_threshold:
                    scored_matches.append((node.id, sim))

        # Apply max_nodes cap — keep highest-similarity matches
        if max_nodes is not None and len(scored_matches) > max_nodes:
            scored_matches.sort(key=lambda x: x[1], reverse=True)
            scored_matches = scored_matches[:max_nodes]

        matched_ids: set[str] = {nid for nid, _ in scored_matches}

        # 1-hop neighbourhood
        neighbour_ids: set[str] = set()
        for edge in self.edges:
            if edge.from_id in matched_ids:
                neighbour_ids.add(edge.to_id)
            if edge.to_id in matched_ids:
                neighbour_ids.add(edge.from_id)

        all_ids    = matched_ids | neighbour_ids
        sub_nodes  = [n for n in self.nodes if n.id in all_ids]
        sub_edges  = [e for e in self.edges
                      if e.from_id in all_ids and e.to_id in all_ids]

        log.info(
            f"  [graph] Localized subgraph: {len(sub_nodes)} nodes "
            f"({len(matched_ids)} direct + {len(neighbour_ids)} 1-hop), "
            f"{len(sub_edges)} edges  "
            f"(threshold={effective_threshold:.2f}, max_nodes={max_nodes})"
        )
        return ReasoningGraph(nodes=sub_nodes, edges=sub_edges)

    # ── LEGACY: contradiction query (Phase 7.3) ──────────────────

    def get_contradictions(self) -> list[str]:
        """
        Phase 7.3: Return human-readable strings for every edge whose
        relation is 'contradicts' or 'invalidates'.
        Used by stage_critique to surface known graph tensions to the LLM.
        """
        node_map = {n.id: n for n in self.nodes}
        result   = []
        for edge in self.edges:
            if edge.relation not in ("contradicts", "invalidates"):
                continue
            from_node = node_map.get(edge.from_id)
            to_node   = node_map.get(edge.to_id)
            if from_node and to_node:
                result.append(
                    f"Node '{from_node.claim[:120]}' "
                    f"CONTRADICTS Node '{to_node.claim[:120]}'"
                )
        return result

    def add_edge(self, from_id: str, to_id: str, relation: str):
        if from_id == to_id:
            log.warning(f"  [graph] Self-loop edge ignored: {from_id}")
            return
        self.edges.append(GraphEdge(from_id, to_id, relation))

    # ── LEGACY: confidence propagation (F2 + V10-P4) ─────────────

    def propagate_confidence(self):
        """F2 + V10-P4: decay along all confidence-propagating relations."""
        node_map = {n.id: n for n in self.nodes}
        changed, passes = True, 0
        while changed and passes < 10:
            changed = False
            passes += 1
            for edge in self.edges:
                if edge.relation not in _CONFIDENCE_PROPAGATING:
                    continue
                premise    = node_map.get(edge.from_id)
                conclusion = node_map.get(edge.to_id)
                if not premise or not conclusion:
                    continue
                new_conf = min(conclusion.confidence, premise.confidence)
                if new_conf < conclusion.confidence - 0.001:
                    conclusion.confidence = new_conf
                    changed = True

    # ── LEGACY: invalidation cascade (E5 + V10-P4) ───────────────

    def invalidate(self, substr: str):
        """E5 + V10-P4: cascade through all invalidating relations."""
        node_map      = {n.id: n for n in self.nodes}
        to_invalidate = set()
        for n in self.nodes:
            if substr.lower() in n.claim.lower() and n.status not in (
                "invalidated", "superseded"
            ):
                to_invalidate.add(n.id)
        if not to_invalidate:
            return
        queue = deque(to_invalidate)
        while queue:
            nid = queue.popleft()
            node_map[nid].status = "invalidated"
            for edge in self.edges:
                if (edge.from_id == nid
                        and edge.relation in _INVALIDATING_RELATIONS):
                    dep = node_map.get(edge.to_id)
                    if dep and dep.status not in ("invalidated", "superseded"):
                        to_invalidate.add(dep.id)
                        queue.append(dep.id)
        log.info(f"  [graph] Invalidated {len(to_invalidate)} nodes "
                 f"(cascade from '{substr[:40]}')")

    # ── Synthesis prompt (extended for Phase 7 statuses) ─────────

    def to_synthesis_prompt(self) -> str:
        """
        Build a structured text prompt from the graph for the SYNTHESIZE stage.

        Phase 7: Handles NodeStatus values (VERIFIED, CANONICAL, CONTESTED,
        SUPERSEDED, CANDIDATE, HYPOTHESIS) in addition to the legacy string
        statuses "verified", "active", "invalidated".
        """
        self.propagate_confidence()

        # Treat both old "verified" and new NodeStatus.VERIFIED as ground truth;
        # treat NodeStatus.CANONICAL similarly (canonical = well-established claim).
        _verified_statuses  = {"verified", "canonical"}
        _active_statuses    = {"active", "candidate", "hypothesis"}
        _contested_statuses = {"contested"}
        _excluded_statuses  = {"invalidated", "superseded"}

        verified   = [n for n in self.nodes if n.status in _verified_statuses]
        active     = [n for n in self.nodes if n.status in _active_statuses]
        contested  = [n for n in self.nodes if n.status in _contested_statuses]
        excluded   = [n for n in self.nodes if n.status in _excluded_statuses]

        lines = ["REASONING GRAPH (confidence-propagated):\n"]

        if verified:
            lines.append("VERIFIED / CANONICAL (ground truth — include unconditionally):")
            for n in verified:
                cites  = f" [cites: {', '.join(n.citations[:3])}]" if n.citations else ""
                weight = f" [EBM_w={n.evidence_weight:.2f}]" if n.evidence_weight else ""
                lines.append(f"  ✓ [{n.source}][conf={n.confidence:.2f}]{weight}{cites} {n.claim}")

        if active:
            lines.append("\nACTIVE / CANDIDATE / HYPOTHESIS (incorporate if not contradicted):")
            for n in active:
                if n.confidence < 0.4:
                    continue
                cites  = f" [cites: {', '.join(n.citations[:3])}]" if n.citations else ""
                weight = f" [EBM_w={n.evidence_weight:.2f}]" if n.evidence_weight else ""
                lines.append(f"  · [{n.source}][conf={n.confidence:.2f}]{weight}{cites} {n.claim}")

        if contested:
            lines.append("\nCONTESTED (mention explicitly as areas of ongoing debate):")
            for n in contested:
                cites  = f" [cites: {', '.join(n.citations[:3])}]" if n.citations else ""
                weight = f" [EBM_w={n.evidence_weight:.2f}]" if n.evidence_weight else ""
                lines.append(f"  ⚡ [{n.source}][conf={n.confidence:.2f}]{weight}{cites} {n.claim}")

        if excluded:
            lines.append("\nSUPERSEDED / INVALIDATED (exclude — do not cite):")
            lines += [f"  ✗ [{n.status}] {n.claim}" for n in excluded]

        return "\n".join(lines)

    # ── Serialisation ─────────────────────────────────────────────

    def save_to_json(self, path: str) -> None:
        """
        Serialise all nodes and edges to JSON.
        Phase 7 fields are included automatically via vars(n).
        The `embedding` field (Optional[list[float]]) is excluded when None
        to keep file sizes manageable.
        """
        def _node_dict(n: GraphNode) -> dict:
            d = vars(n).copy()
            if d.get("embedding") is None:
                d.pop("embedding", None)
            return d

        payload = {
            "nodes": [_node_dict(n) for n in self.nodes],
            "edges": [vars(e) for e in self.edges],
        }
        pathlib.Path(path).write_text(
            json.dumps(payload, indent=2), encoding="utf-8")
        log.info(f"  [graph] Saved {len(self.nodes)} nodes / "
                 f"{len(self.edges)} edges → {path}")

    @classmethod
    def load_from_json(cls, path: str) -> "ReasoningGraph":
        """
        Deserialise from JSON.
        Phase 7: new fields have safe defaults so pre-Phase-7 JSON files
        load without errors.
        """
        raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        nodes = [
            GraphNode(
                id=d["id"],
                claim=d["claim"],
                confidence=float(d["confidence"]),
                source=d["source"],
                status=d.get("status", "active"),
                citations=d.get("citations", []),
                # Phase 7 fields — default-safe for legacy JSON
                evidence_weight=float(d.get("evidence_weight", 0.0)),
                study_types=d.get("study_types", []),
                is_canonical=bool(d.get("is_canonical", False)),
                canonical_id=d.get("canonical_id"),
                embedding=d.get("embedding"),
            )
            for d in raw.get("nodes", [])
        ]
        edges = [
            GraphEdge(from_id=d["from_id"], to_id=d["to_id"], relation=d["relation"])
            for d in raw.get("edges", [])
        ]
        g = cls(nodes=nodes, edges=edges)
        log.info(f"  [graph] Loaded {len(nodes)} nodes / {len(edges)} edges ← {path}")
        return g

    # ── V10-P4: Graphviz export (extended for Phase 7 statuses) ──

    def export_graphviz(self, filepath: str = "reasoning_graph.dot") -> str:
        """
        V10-P4 + Phase 7: Export the argument tree to Graphviz DOT format.
        If the graphviz Python package is installed, also renders to SVG.
        Returns the DOT source string.
        """
        status_colors = {
            # Legacy statuses
            "verified":    "lightgreen",
            "active":      "lightyellow",
            "invalidated": "lightcoral",
            # Phase 7 NodeStatus values
            "hypothesis":  "lavender",
            "candidate":   "lightyellow",
            "canonical":   "lightcyan",
            "contested":   "lightsalmon",
            "superseded":  "lightcoral",
        }
        relation_styles = {
            "supports":     "solid",
            "contradicts":  "dashed",
            "depends_on":   "bold",
            "derived_from": "solid",
            "evidence_for": "dotted",
            "invalidates":  "dashed",
        }

        lines = ['digraph ReasoningGraph {', '  rankdir=TB;',
                 '  node [shape=box, style=filled, fontsize=10];']

        for n in self.nodes:
            color = status_colors.get(n.status, "white")
            label = (n.claim[:60].replace('"', "'") + "..."
                     if len(n.claim) > 60 else n.claim.replace('"', "'"))
            if n.citations:
                label += f"\n[{', '.join(n.citations[:2])}]"
            if n.evidence_weight:
                label += f"\nEBM_w={n.evidence_weight:.2f}"
            canonical_marker = " ★" if n.is_canonical else ""
            lines.append(
                f'  {n.id} [label="{label}{canonical_marker}", '
                f'fillcolor="{color}", '
                f'tooltip="status={n.status} conf={n.confidence:.2f} '
                f'ebm_w={n.evidence_weight:.2f} src={n.source}"];')

        for e in self.edges:
            style = relation_styles.get(e.relation, "solid")
            lines.append(
                f'  {e.from_id} -> {e.to_id} '
                f'[label="{e.relation}", style="{style}"];')

        lines.append("}")
        dot_src = "\n".join(lines)

        dot_path = pathlib.Path(filepath)
        dot_path.write_text(dot_src, encoding="utf-8")
        log.info(f"  [graphviz] DOT written → {filepath}")

        if HAS_GRAPHVIZ:
            try:
                g = gviz.Source(dot_src)
                svg_path = str(dot_path.with_suffix(""))
                g.render(svg_path, format="svg", cleanup=True)
                log.info(f"  [graphviz] SVG rendered → {svg_path}.svg")
            except Exception as e:
                log.warning(f"  [graphviz] render failed: {e}")

        return dot_src
