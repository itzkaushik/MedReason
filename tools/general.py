"""
tools/general.py
================
ToolLayer: math solver, complexity estimator, code block checker, web search stub.
F6: Restricted tool access in local-model mode.
"""

from __future__ import annotations

import ast
import logging
import re
import textwrap
from dataclasses import dataclass
from typing import Optional

from core.state import Fact, PipelineState
from tools.sandbox import run_code_checks, extract_code_blocks

log = logging.getLogger(__name__)

try:
    import sympy
    HAS_SYMPY = True
except ImportError:
    HAS_SYMPY = False

# ══════════════════════════════════════════════════════════════════
# F6: RESTRICTED TOOL ACCESS
# ══════════════════════════════════════════════════════════════════

RESTRICTED_TOOLS_FOR_LOCAL = {"web_search", "subprocess"}

def tool_allowed(tool_name: str, state: PipelineState) -> bool:
    if state.local_model_active and tool_name in RESTRICTED_TOOLS_FOR_LOCAL:
        log.warning(f"  [F6] Tool '{tool_name}' blocked in local model mode")
        return False
    return True

# ══════════════════════════════════════════════════════════════════
# TOOL RESULT
# ══════════════════════════════════════════════════════════════════

@dataclass
class ToolResult:
    tool:       str
    success:    bool
    output:     str
    confidence: str
    as_fact:    Optional[Fact] = None

# ══════════════════════════════════════════════════════════════════
# TOOL LAYER
# ══════════════════════════════════════════════════════════════════

class ToolLayer:

    @staticmethod
    async def check_code_blocks(text: str, test_code: str = "") -> list[ToolResult]:
        results   = []
        py_blocks = [(lang, code) for lang, code in extract_code_blocks(text)
                     if lang in ("python", "py", "")]
        for i, (_, code) in enumerate(py_blocks):
            checks  = await run_code_checks(code, test_code=test_code)
            passed  = all(c.passed for c in checks)
            tiers   = [c.source for c in checks]
            errors  = [c.error for c in checks if c.error]
            summary = (f"Code block {i+1}: passed {tiers}" if passed else
                       f"Code block {i+1}: FAILED at "
                       f"{[c.source for c in checks if not c.passed]} — "
                       f"{errors[0] if errors else 'unknown'}")
            fact = Fact(summary, "code_checker", "deterministic")
            results.append(ToolResult("code_checker", passed, summary,
                                      "deterministic", fact))
        return results

    @staticmethod
    def solve_math(expression: str) -> ToolResult:
        if not HAS_SYMPY:
            return ToolResult("math_solver", False, "sympy not installed",
                              "deterministic",
                              Fact("Math solver unavailable", "math_solver",
                                   "deterministic"))
        try:
            result = sympy.simplify(sympy.sympify(expression))
            fact   = Fact(f"Math: {expression} = {result}",
                          "math_solver", "deterministic")
            return ToolResult("math_solver", True, str(result),
                              "deterministic", fact)
        except Exception as e:
            return ToolResult("math_solver", False, str(e), "deterministic",
                              Fact(f"Math error: {e}", "math_solver", "deterministic"))

    @staticmethod
    def estimate_complexity(code: str) -> ToolResult:
        try:
            tree = ast.parse(textwrap.dedent(code))

            class NV(ast.NodeVisitor):
                def __init__(self): self.max_d = 0; self._d = 0
                def visit_For(self, n):
                    self._d += 1; self.max_d = max(self.max_d, self._d)
                    self.generic_visit(n); self._d -= 1
                visit_While = visit_For

            v = NV(); v.visit(tree)
            classes = {0: "O(1)/O(n)", 1: "O(n)", 2: "O(n²)", 3: "O(n³)"}
            est  = classes.get(v.max_d, f"O(n^{v.max_d})+")
            fact = Fact(f"Complexity: {est} (nesting={v.max_d})",
                        "complexity_estimator", "probabilistic")
            return ToolResult("complexity_estimator", True, est,
                              "probabilistic", fact)
        except Exception as e:
            return ToolResult("complexity_estimator", False, str(e),
                              "probabilistic",
                              Fact(f"Complexity error: {e}",
                                   "complexity_estimator", "probabilistic"))

    @staticmethod
    def web_search(query: str) -> ToolResult:
        fact = Fact(f"[WEB STUB] '{query}' — plug in SerpAPI/Tavily",
                    "web_search", "probabilistic")
        return ToolResult("web_search", False, "Not implemented",
                          "probabilistic", fact)

    @classmethod
    async def run_all_applicable(cls, problem: str, text: str,
                                  test_code: str = "",
                                  state: Optional[PipelineState] = None,
                                  ) -> list[ToolResult]:
        results  = []
        combined = (problem + text).lower()

        if "```python" in text or "```py" in text:
            if not state or tool_allowed("subprocess", state):
                results.extend(await cls.check_code_blocks(text, test_code=test_code))

        if HAS_SYMPY and any(k in combined for k in ["o(n", "complexity", "runtime"]):
            for expr in re.findall(r'\b(\d[\d \+\-\*\/\^\(\)]+\d)\b', text)[:2]:
                if any(op in expr for op in "+-*/"):
                    results.append(cls.solve_math(expr.strip()))

        if "def " in text and "for " in text:
            m = re.search(r'(def \w+.*?)(?=\ndef |\Z)', text, re.DOTALL)
            if m:
                results.append(cls.estimate_complexity(m.group(1)))

        # web_search stub — enable when SerpAPI/Tavily plugged in
        if not state or tool_allowed("web_search", state):
            pass

        return results
