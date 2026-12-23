"""SMT-style patch verifier (structural check + property-based testing)."""

from dataclasses import dataclass, field
from typing import Callable, Iterable


@dataclass
class VerifyResult:
    ok: bool
    passed: 
    total: 
    failures: list[tuple[, , ]] = field(default_factory=list)
    """failures: (input, expected, actual)"""


def verify_patch(
    fn: Callable[[], ],
    inputs: Iterable[],
    expected: Callable[[], ],
    max_failures:  = 10,
) -> VerifyResult:
    """Run fn on inputs, compare to expected.

    Stops collecting after max_failures but continues counting.
    """
    passed = 0
    total = 0
    failures: list[tuple[, , ]] = []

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
    fn: Callable[[], ],
    expected: Callable[[], ],
    lo:  = 0,
    hi:  = 1_000_000,
    step:  = 1,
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
