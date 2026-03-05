"""
tools/sandbox.py
================
Deterministic code execution checks.

PRESERVED (Phase 3 constraint):
  run_code_checks() MUST maintain exact tier order:
    1. check_syntax_ast
    2. check_restricted_python_async
    3. check_docker_sandbox  (or check_subprocess_sandbox fallback)
  Do NOT flatten or reorder these tiers.
"""

from __future__ import annotations

import asyncio
import logging
import re
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger(__name__)

try:
    from RestrictedPython import compile_restricted, safe_globals
    HAS_RESTRICTED_PYTHON = True
except ImportError:
    HAS_RESTRICTED_PYTHON = False

try:
    import ast as _ast
    HAS_AST = True
except ImportError:
    HAS_AST = False

import ast

_DOCKER_AVAILABLE: Optional[bool] = None
_DOCKER_IMAGE     = "python:3.11-slim"

# ══════════════════════════════════════════════════════════════════
# DOCKER HELPERS
# ══════════════════════════════════════════════════════════════════

def _check_docker_available() -> bool:
    global _DOCKER_AVAILABLE
    if _DOCKER_AVAILABLE is not None:
        return _DOCKER_AVAILABLE
    try:
        result = subprocess.run(["docker", "info"], capture_output=True, timeout=3)
        _DOCKER_AVAILABLE = result.returncode == 0
    except Exception:
        _DOCKER_AVAILABLE = False
    log.info(f"  [init] Docker available: {_DOCKER_AVAILABLE}")
    return _DOCKER_AVAILABLE

async def docker_pre_pull():
    if not _check_docker_available():
        return
    log.info(f"  [startup] Pre-pulling Docker image {_DOCKER_IMAGE}...")
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker", "pull", _DOCKER_IMAGE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL)
        await asyncio.wait_for(proc.wait(), timeout=120)
        log.info("  [startup] Docker image ready.")
    except Exception as e:
        log.warning(f"  [startup] Docker pre-pull failed: {e}")

# ══════════════════════════════════════════════════════════════════
# RESULT DATACLASS
# ══════════════════════════════════════════════════════════════════

@dataclass
class CodeCheckResult:
    source: str
    passed: bool
    error:  Optional[str] = None
    output: Optional[str] = None

# ══════════════════════════════════════════════════════════════════
# TIER 1: AST syntax check
# ══════════════════════════════════════════════════════════════════

def check_syntax_ast(code: str) -> CodeCheckResult:
    try:
        ast.parse(textwrap.dedent(code))
        return CodeCheckResult("ast", True)
    except SyntaxError as e:
        return CodeCheckResult("ast", False, f"SyntaxError L{e.lineno}: {e.msg}")

# ══════════════════════════════════════════════════════════════════
# TIER 2: RestrictedPython sandbox
# ══════════════════════════════════════════════════════════════════

async def check_restricted_python_async(code: str,
                                         timeout: float = 3.0) -> CodeCheckResult:
    if not HAS_RESTRICTED_PYTHON:
        return CodeCheckResult("restricted_python", False,
                               "RestrictedPython not installed")

    def _run():
        try:
            bc = compile_restricted(textwrap.dedent(code), "<sandbox>", "exec")
            if bc is None:
                return False, "compile_restricted returned None"
            g = safe_globals.copy()
            g["__builtins__"] = safe_globals["__builtins__"]
            exec(bc, g)  # noqa: S102
            return True, None
        except Exception as ex:
            return False, str(ex)

    try:
        passed, error = await asyncio.wait_for(
            asyncio.to_thread(_run), timeout=timeout)
        return CodeCheckResult("restricted_python", passed, error)
    except asyncio.TimeoutError:
        return CodeCheckResult("restricted_python", False,
                               "Timeout (possible infinite loop)")

# ══════════════════════════════════════════════════════════════════
# TIER 3a: Docker sandbox
# ══════════════════════════════════════════════════════════════════

def check_docker_sandbox(code: str, timeout: int = 10,
                          test_code: str = "") -> CodeCheckResult:
    if not _check_docker_available():
        return CodeCheckResult("docker", False, "Docker not available")
    try:
        full_code = textwrap.dedent(code)
        if test_code:
            full_code += "\n\n" + textwrap.dedent(test_code)
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
            f.write(full_code)
            fname = f.name
        result = subprocess.run([
            "docker", "run", "--rm", "--network", "none",
            "--memory", "128m", "--cpus", "0.5",
            "-v", f"{fname}:/sandbox/code.py:ro",
            _DOCKER_IMAGE, "python", "/sandbox/code.py",
        ], capture_output=True, text=True, timeout=timeout)
        output = (result.stdout or result.stderr or "").strip()[:800]
        return CodeCheckResult("docker", result.returncode == 0,
                               None if result.returncode == 0 else output, output)
    except subprocess.TimeoutExpired:
        return CodeCheckResult("docker", False, "Docker execution timed out")
    except Exception as e:
        return CodeCheckResult("docker", False, str(e))

# ══════════════════════════════════════════════════════════════════
# TIER 3b: Subprocess fallback (when Docker unavailable)
# ══════════════════════════════════════════════════════════════════

def check_subprocess_sandbox(code: str, timeout: int = 5,
                              test_code: str = "") -> CodeCheckResult:
    dangerous = ["import os","import sys","import subprocess","open(",
                 "__import__","eval(","exec("]
    if any(p in code for p in dangerous):
        return CodeCheckResult("subprocess", False,
                               "Skipped: dangerous import pattern detected")
    try:
        full_code = textwrap.dedent(code)
        if test_code:
            full_code += "\n\n" + textwrap.dedent(test_code)
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
            f.write(full_code)
            fname = f.name
        result = subprocess.run(
            [sys.executable, fname], capture_output=True, text=True, timeout=timeout)
        output = (result.stdout or result.stderr or "").strip()[:800]
        return CodeCheckResult("subprocess", result.returncode == 0,
                               None if result.returncode == 0 else output, output)
    except subprocess.TimeoutExpired:
        return CodeCheckResult("subprocess", False, "Timeout")
    except Exception as e:
        return CodeCheckResult("subprocess", False, str(e))

# ══════════════════════════════════════════════════════════════════
# ORCHESTRATOR — TIER ORDER IS PRESERVED (Phase 3 constraint)
# ══════════════════════════════════════════════════════════════════

async def run_code_checks(code: str,
                           test_code: str = "") -> list[CodeCheckResult]:
    """
    PRESERVED tier order (Phase 3):
      Tier 1  check_syntax_ast
      Tier 2  check_restricted_python_async
      Tier 3  check_docker_sandbox  (falls back to check_subprocess_sandbox)
    """
    results = []

    # Tier 1
    r1 = check_syntax_ast(code)
    results.append(r1)
    if not r1.passed:
        return results   # no point running further tiers on broken syntax

    # Tier 2
    r2 = await check_restricted_python_async(code)
    results.append(r2)

    # Tier 3
    if _check_docker_available():
        results.append(check_docker_sandbox(code, test_code=test_code))
    else:
        results.append(check_subprocess_sandbox(code, test_code=test_code))

    return results

# ══════════════════════════════════════════════════════════════════
# UTILITY
# ══════════════════════════════════════════════════════════════════

def extract_code_blocks(text: str) -> list[tuple[str, str]]:
    return [(lang or "text", code.strip())
            for lang, code in re.findall(r"```(\w+)?\n(.*?)```", text, re.DOTALL)]
