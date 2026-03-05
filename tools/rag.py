"""
tools/rag.py
============
V10-P2: Pluggable RAG & Memory layer.
  - AsyncResearchProvider ABC with ArxivProvider, PubMedProvider, CrossRefProvider
  - Concurrent search via asyncio.gather with fallback to PaperMemoryStore
  - PaperMemoryStore: ChromaDB + sentence-transformers, with in-memory fallback
  - ingest_local_papers() for offline PDF ingestion
"""

from __future__ import annotations

import logging
import math
import re
import uuid
import pathlib
from abc import ABC, abstractmethod
from typing import Optional

from core.schemas import PaperResult

log = logging.getLogger(__name__)

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    HAS_CHROMA = True
except ImportError:
    HAS_CHROMA = False

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False

try:
    import pypdf
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

import asyncio

# ══════════════════════════════════════════════════════════════════
# ABSTRACT BASE PROVIDER
# ══════════════════════════════════════════════════════════════════

class AsyncResearchProvider(ABC):
    @abstractmethod
    async def search(self, query: str, max_results: int = 5) -> list[PaperResult]:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...

# ══════════════════════════════════════════════════════════════════
# ARXIV PROVIDER
# ══════════════════════════════════════════════════════════════════

class ArxivProvider(AsyncResearchProvider):
    _BASE = "https://export.arxiv.org/api/query"

    @property
    def name(self) -> str:
        return "arxiv"

    async def search(self, query: str, max_results: int = 5) -> list[PaperResult]:
        if not HAS_HTTPX:
            return []
        params = {"search_query": f"all:{query}", "max_results": max_results,
                  "sortBy": "relevance"}
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(self._BASE, params=params)
                r.raise_for_status()
        except Exception as e:
            log.warning(f"  [arxiv] search failed: {e}")
            return []

        results = []
        entries = re.findall(r"<entry>(.*?)</entry>", r.text, re.DOTALL)
        for entry in entries[:max_results]:
            title    = re.search(r"<title>(.*?)</title>", entry, re.DOTALL)
            abstract = re.search(r"<summary>(.*?)</summary>", entry, re.DOTALL)
            authors  = re.findall(r"<name>(.*?)</name>", entry)
            year_m   = re.search(r"<published>(\d{4})", entry)
            doi_m    = re.search(r'doi\.org/(10\.\S+)"', entry)
            if not title or not abstract:
                continue
            results.append(PaperResult(
                title=title.group(1).strip(),
                abstract=abstract.group(1).strip(),
                authors=authors,
                year=int(year_m.group(1)) if year_m else None,
                doi=doi_m.group(1) if doi_m else None,
                source="arxiv",
            ))
        log.info(f"  [arxiv] {len(results)} results for '{query[:50]}'")
        return results

# ══════════════════════════════════════════════════════════════════
# PUBMED PROVIDER
# ══════════════════════════════════════════════════════════════════

class PubMedProvider(AsyncResearchProvider):
    _SEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    _FETCH  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

    @property
    def name(self) -> str:
        return "pubmed"

    async def search(self, query: str, max_results: int = 5) -> list[PaperResult]:
        if not HAS_HTTPX:
            return []
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                sr = await client.get(self._SEARCH, params={
                    "db": "pubmed", "term": query, "retmax": max_results,
                    "retmode": "json",
                })
                sr.raise_for_status()
                pmids = sr.json().get("esearchresult", {}).get("idlist", [])
                if not pmids:
                    return []
                fr = await client.get(self._FETCH, params={
                    "db": "pubmed", "id": ",".join(pmids),
                    "rettype": "abstract", "retmode": "text",
                })
                fr.raise_for_status()
                raw = fr.text
        except Exception as e:
            log.warning(f"  [pubmed] search failed: {e}")
            return []

        results: list[PaperResult] = []
        blocks = re.split(r"\n\n\d+\.", "\n\n1." + raw)[1:]
        for block in blocks[:max_results]:
            title_m    = re.search(r"^(.+?)(?:\n|Authors?:)", block, re.DOTALL)
            year_m     = re.search(r"\b(19|20)\d{2}\b", block)
            authors_m  = re.search(r"Author[s]?:\s*(.*?)(?:\n\n|\nAffil)", block, re.DOTALL)
            abstract_m = re.search(r"Abstract\s*\n(.*?)(?:\n\nCopyright|\Z)", block, re.DOTALL)
            if not title_m:
                continue
            authors = (re.split(r",\s*", authors_m.group(1).strip())
                       if authors_m else [])
            results.append(PaperResult(
                title=title_m.group(1).strip()[:200],
                abstract=(abstract_m.group(1).strip() if abstract_m else "")[:1200],
                authors=authors[:6],
                year=int(year_m.group(0)) if year_m else None,
                doi=None,
                source="pubmed",
            ))
        log.info(f"  [pubmed] {len(results)} results for '{query[:50]}'")
        return results

# ══════════════════════════════════════════════════════════════════
# CROSSREF PROVIDER
# ══════════════════════════════════════════════════════════════════

class CrossRefProvider(AsyncResearchProvider):
    _BASE = "https://api.crossref.org/works"

    @property
    def name(self) -> str:
        return "crossref"

    async def search(self, query: str, max_results: int = 5) -> list[PaperResult]:
        if not HAS_HTTPX:
            return []
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(self._BASE, params={
                    "query": query, "rows": max_results,
                    "select": "title,abstract,author,published,DOI,is-referenced-by-count",
                })
                r.raise_for_status()
                items = r.json().get("message", {}).get("items", [])
        except Exception as e:
            log.warning(f"  [crossref] search failed: {e}")
            return []

        results = []
        for item in items[:max_results]:
            title_parts = item.get("title", [])
            if not title_parts:
                continue
            title    = title_parts[0]
            abstract = re.sub(r"<[^>]+>", "", item.get("abstract", ""))
            authors  = [
                f"{a.get('family', '')} {a.get('given', '')}".strip()
                for a in item.get("author", [])[:6]
            ]
            dp   = item.get("published", {}).get("date-parts", [[None]])[0]
            year = dp[0] if dp else None
            results.append(PaperResult(
                title=title[:200],
                abstract=abstract[:1200],
                authors=authors,
                year=year,
                doi=item.get("DOI"),
                citation_count=item.get("is-referenced-by-count", 0),
                source="crossref",
            ))
        log.info(f"  [crossref] {len(results)} results for '{query[:50]}'")
        return results

# ══════════════════════════════════════════════════════════════════
# DEFAULT REGISTRY
# ══════════════════════════════════════════════════════════════════

DEFAULT_PROVIDERS: list[AsyncResearchProvider] = [
    ArxivProvider(),
    PubMedProvider(),
    CrossRefProvider(),
]

# ══════════════════════════════════════════════════════════════════
# PAPER MEMORY STORE  (ChromaDB + sentence-transformers)
# ══════════════════════════════════════════════════════════════════

class PaperMemoryStore:
    COLLECTION_NAME = "research_papers"
    _EMBED_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self):
        self._client            = None
        self._collection        = None
        self._embedder          = None
        self._fallback_papers: list[PaperResult] = []
        self._init()

    def _init(self):
        if not HAS_CHROMA:
            log.info("  [memory] ChromaDB not installed — using in-memory fallback")
            return
        try:
            self._client = chromadb.PersistentClient(
                path=".chroma_research",
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            log.info(f"  [memory] ChromaDB ready ({self._collection.count()} docs)")
        except Exception as e:
            log.warning(f"  [memory] ChromaDB init failed: {e} — using fallback")
            self._client = None

        if HAS_SENTENCE_TRANSFORMERS:
            try:
                self._embedder = SentenceTransformer(self._EMBED_MODEL)
                log.info("  [memory] SentenceTransformer loaded")
            except Exception as e:
                log.warning(f"  [memory] SentenceTransformer failed: {e}")

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if self._embedder:
            return self._embedder.encode(texts, show_progress_bar=False).tolist()
        import hashlib
        dim    = 256
        result = []
        for text in texts:
            vec = [0.0] * dim
            for word in text.lower().split():
                idx = int(hashlib.md5(word.encode()).hexdigest(), 16) % dim
                vec[idx] += 1.0
            mag = math.sqrt(sum(v * v for v in vec)) or 1.0
            result.append([v / mag for v in vec])
        return result

    def add_paper(self, paper: PaperResult) -> None:
        doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, paper.title.lower()[:80]))
        text   = f"{paper.title} {paper.abstract}"

        if self._collection:
            try:
                self._collection.upsert(
                    ids=[doc_id],
                    documents=[text],
                    embeddings=self._embed([text]),
                    metadatas=[{
                        "title":          paper.title[:200],
                        "authors":        ", ".join(paper.authors[:4]),
                        "year":           str(paper.year or ""),
                        "doi":            paper.doi or "",
                        "citation_count": paper.citation_count,
                        "source":         paper.source,
                    }],
                )
                return
            except Exception as e:
                log.warning(f"  [memory] upsert failed: {e}")

        if not any(p.title.lower() == paper.title.lower()
                   for p in self._fallback_papers):
            self._fallback_papers.append(paper)

    async def search_papers(self, query: str,
                             n_results: int = 5) -> list[PaperResult]:
        if self._collection and self._collection.count() > 0:
            try:
                q_embed = self._embed([query])
                raw     = self._collection.query(
                    query_embeddings=q_embed,
                    n_results=min(n_results * 2, self._collection.count()),
                )
                papers = []
                for i, doc_id in enumerate(raw["ids"][0]):
                    meta       = raw["metadatas"][0][i]
                    dist       = raw["distances"][0][i]
                    sem_score  = 1.0 - dist
                    cite_score = math.log1p(
                        int(meta.get("citation_count", 0))) / 10.0
                    combined   = sem_score + cite_score
                    papers.append((combined, PaperResult(
                        title=meta.get("title", ""),
                        abstract=raw["documents"][0][i][:1200],
                        authors=meta.get("authors", "").split(", "),
                        year=int(meta["year"]) if meta.get("year") else None,
                        doi=meta.get("doi") or None,
                        citation_count=int(meta.get("citation_count", 0)),
                        source="local:" + meta.get("source", ""),
                    )))
                papers.sort(key=lambda x: -x[0])
                return [p for _, p in papers[:n_results]]
            except Exception as e:
                log.warning(f"  [memory] search failed: {e}")

        q_words = set(query.lower().split())
        scored  = []
        for p in self._fallback_papers:
            text  = (p.title + " " + p.abstract).lower()
            score = sum(1 for w in q_words if w in text)
            scored.append((score, p))
        scored.sort(key=lambda x: -x[0])
        return [p for _, p in scored[:n_results]]

    async def ingest_local_papers(self, directory: str = "./papers") -> int:
        dir_path = pathlib.Path(directory)
        if not dir_path.exists():
            log.info(f"  [ingest] Directory '{directory}' not found, skipping")
            return 0
        if not HAS_PYPDF:
            log.warning("  [ingest] pypdf not installed; cannot ingest PDFs")
            return 0

        count = 0
        for pdf_file in dir_path.glob("*.pdf"):
            try:
                reader   = pypdf.PdfReader(str(pdf_file))
                raw_text = "\n".join(
                    page.extract_text() or "" for page in reader.pages[:20])
                if not raw_text.strip():
                    continue
                lines    = [l.strip() for l in raw_text.split("\n") if l.strip()]
                title    = lines[0][:200] if lines else pdf_file.stem
                abstract = " ".join(lines[1:8])[:1200]
                paper    = PaperResult(
                    title=title, abstract=abstract,
                    authors=["Unknown"], year=None, doi=None,
                    source=f"local_pdf:{pdf_file.name}",
                )
                self.add_paper(paper)
                count += 1
                log.info(f"  [ingest] {pdf_file.name}")
            except Exception as e:
                log.warning(f"  [ingest] Failed {pdf_file.name}: {e}")

        log.info(f"  [ingest] Ingested {count} PDFs from '{directory}'")
        return count


# Module-level singleton
_PAPER_MEMORY = PaperMemoryStore()

# ══════════════════════════════════════════════════════════════════
# CONCURRENT MULTI-PROVIDER SEARCH
# ══════════════════════════════════════════════════════════════════

async def search_all_providers(
        query: str,
        providers: list[AsyncResearchProvider] | None = None,
        max_per_provider: int = 5,
) -> list[PaperResult]:
    if providers is None:
        providers = DEFAULT_PROVIDERS

    tasks   = [p.search(query, max_per_provider) for p in providers]
    batches = await asyncio.gather(*tasks, return_exceptions=True)

    combined: list[PaperResult] = []
    for batch in batches:
        if isinstance(batch, Exception):
            log.warning(f"  [search] provider error: {batch}")
            continue
        combined.extend(batch)

    if not combined:
        log.warning("  [search] All providers failed — falling back to PaperMemoryStore")
        combined = await _PAPER_MEMORY.search_papers(query, n_results=max_per_provider)

    seen: set[str] = set()
    deduped: list[PaperResult] = []
    for p in combined:
        key = p.title.lower()[:80]
        if key not in seen:
            seen.add(key)
            deduped.append(p)

    deduped.sort(key=lambda p: p.citation_count, reverse=True)
    return deduped
