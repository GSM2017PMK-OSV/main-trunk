"""SMT-based verification of integer patches using Z3.

Requires: pip install z3-solver
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

try:
    import z3
    Z3_AVAILABLE = True
except ImportError:
    Z3_AVAILABLE = False


@dataclass
class SmtResult:
    ok: bool
    counterexample: Optional[dict] = None
    solver: str = "z3"


def verify_patch_smt(
    patch_expr: str,
    expected_expr: str,
    var_name: str = "x",
    bits: int = 32,
) -> SmtResult:
    """Prove that patch_expr == expected_expr for all bit-vector inputs.

    patch_expr / expected_expr: Python expressions using var_name,
    e.g. "(x * 100) // 2500" and "(x * 4) // 100".

    Uses Z3 BitVec to model exact machine arithmetic (no overflow).
    """
    if not Z3_AVAILABLE:
        raise RuntimeError("z3-solver not installed: pip install z3-solver")

    x = z3.BitVec(var_name, bits)
    # Build Z3 expressions from Python strings via eval in a sandboxed namespace
    ns = {var_name: x, "z3": z3}
    try:
        patch_z3 = eval(patch_expr, {"__builtins__": {}}, ns)
        expected_z3 = eval(expected_expr, {"__builtins__": {}}, ns)
    except Exception as e:
        raise ValueError(f"failed to parse expression: {e}") from e

    solver = z3.Solver()
    # Check if there exists x such that patch != expected
    solver.add(patch_z3 != expected_z3)

    if solver.check() == z3.unsat:
        return SmtResult(ok=True, solver="z3")
    else:
        model = solver.model()
        ce = {var_name: model.eval(x, model_completion=True).as_long()}
        return SmtResult(ok=False, counterexample=ce, solver="z3")
