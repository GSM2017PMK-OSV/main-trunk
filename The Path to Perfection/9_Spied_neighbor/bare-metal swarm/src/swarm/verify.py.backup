"""SMT-style patch verifier (structural check + property-based testing)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable


@dataclass
class VerifyResult:
    ok: bool
    passed: int
    total: int
    failures: list[tuple[int, int, int]] = field(default_factory=list)
    """failures: (input, expected, actual)"""


def verify_patch(
    fn: Callable[[int], int],
    inputs: Iterable[int],
    expected: Callable[[int], int],
    max_failures: int = 10,
) -> VerifyResult:
    """Run fn on inputs, compare to expected.

    Stops collecting after max_failures but continues counting.
    """
    passed = 0
    total = 0
    failures: list[tuple[int, int, int]] = []

    for x in inputs:
        total += 1
        try:
            y = fn(x)
        except Exception as e:  # noqa: BLE001
            if len(failures) < max_failures:
                failures.append((x, expected(x), -1))
            continue
        want = expected(x)
        if y == want:
            passed += 1
        else:
            if len(failures) < max_failures:
                failures.append((x, want, y))

    return VerifyResult(ok=(passed == total), passed=passed, total=total, failures=failures)


def two_way_verify(
    fn: Callable[[int], int],
    expected: Callable[[int], int],
    lo: int = 0,
    hi: int = 1_000_000,
    step: int = 1,
) -> VerifyResult:
    """Verify in forward and reverse direction (property-based)."""
    forward = verify_patch(fn, range(lo, hi, step), expected)
    if not forward.ok:
        return forward
    reverse = verify_patch(fn, range(hi - step, lo - 1, -step), expected)
    return VerifyResult(
        ok=reverse.ok,
        passed=forward.passed + reverse.passed,
        total=forward.total + reverse.total,
        failures=reverse.failures,
    )
