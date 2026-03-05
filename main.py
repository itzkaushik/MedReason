"""
main.py
=======
Entry point for the Reasoning Engine v10.
  - CLI argument parsing
  - Docker pre-pull + PDF ingestion on startup
  - Mounts FastAPI routes
  - Mounts frontend/ as static files at / (AFTER all API routes)
"""

from __future__ import annotations

import asyncio
import logging
import sys

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")

from fastapi.staticfiles import StaticFiles

from api.routes import app
from api.dev_routes import router as dev_router   # Phase 7 developer panel
from core.engine import export_dataset
from tools.sandbox import _check_docker_available, docker_pre_pull
from tools.rag import _PAPER_MEMORY

# Register developer testing routes (MUST be before static-file mount)
app.include_router(dev_router)

# ══════════════════════════════════════════════════════════════════
# STARTUP EVENT
# ══════════════════════════════════════════════════════════════════

@app.on_event("startup")
async def startup():
    _check_docker_available()
    asyncio.create_task(docker_pre_pull())
    # V10-P2: ingest any PDFs in ./papers/ on startup
    asyncio.create_task(_PAPER_MEMORY.ingest_local_papers("./papers"))

# ══════════════════════════════════════════════════════════════════
# STATIC FILES — MUST be mounted AFTER all API routes
# See Phase 2 requirement: serves ui/ at /
# ══════════════════════════════════════════════════════════════════

app.mount("/", StaticFiles(directory="ui", html=True), name="frontend")

# ══════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════

async def _cli_main():
    import argparse
    from core.engine import run_pipeline

    parser = argparse.ArgumentParser(description="Reasoning Engine v10")
    parser.add_argument(
        "--export-dataset", action="store_true",
        help="Export research_runs/ to finetune_dataset.jsonl and exit",
    )
    parser.add_argument("--output", default="finetune_dataset.jsonl",
                        help="Output path for --export-dataset")
    parser.add_argument(
        "--tier", default="moderate",
        choices=["simple", "moderate", "complex", "research"],
    )
    args = parser.parse_args()

    if args.export_dataset:
        n = export_dataset(args.output)
        print(f"Exported {n} records → {args.output}")
        return

    _check_docker_available()
    asyncio.create_task(docker_pre_pull())
    asyncio.create_task(_PAPER_MEMORY.ingest_local_papers("./papers"))

    problems = {
        "simple":   "What are the tradeoffs between REST and GraphQL APIs?",
        "moderate": (
            "Design a rate-limiting strategy for a public API serving free "
            "and paid tiers, handling burst traffic without degrading paid users."
        ),
        "complex":  (
            "A fintech startup using event-sourced architecture is experiencing "
            "data consistency issues under high load. Diagnose the most likely "
            "failure modes and propose a technically rigorous solution."
        ),
        "research": (
            "Conduct a literature review on the effectiveness of transformer "
            "architectures for protein structure prediction, comparing "
            "AlphaFold2 with subsequent approaches, identifying key "
            "consensus findings and open disputes."
        ),
    }
    problem = problems[args.tier]

    print(f"\n{'═'*68}\n  PROBLEM ({args.tier.upper()})  v10\n{'═'*68}")
    print(problem)
    print(f"{'═'*68}\n")

    answer = await run_pipeline(problem)
    print(f"\n{'═'*68}\n  FINAL ANSWER\n{'═'*68}")
    print(answer)

    print("\nWeb UI available at http://localhost:8000")
    print("API endpoints:")
    print("  POST   /solve")
    print("  GET    /jobs/{id}")
    print("  GET    /stream/{id}          (SSE)")
    print("  GET    /tuning")
    print("  GET    /dlq")
    print("  DELETE /dlq")
    print("  POST   /dlq/{id}/resume      (HITL repair)")
    print("  POST   /export-dataset")
    print("  GET    /graph/{id}/dot")
    print("  GET    /health")
    print("\n  uvicorn main:app --reload --port 8000")


if __name__ == "__main__":
    asyncio.run(_cli_main())
