from odysseus import (
    OdysseusModel, Axiom, verify_all_theorems,
    ALL_INTERPRETATIONS, ODYSSEUS_ORDER,
)


def main():
    print("=" * 60)
    print("ODYSSEUS QUANTUM MODEL — 6 of 7")
    print("=" * 60)

    m = OdysseusModel()
    print(f"\nBasis size: {m.size()}")
    print(f"Interpretations: {m.n_interpretations()}")
    print(f"Rejected per interpretation: {m.rejected_per_interpretation()}")

    print("\nOdysseus order:")
    for i, a in enumerate(ODYSSEUS_ORDER):
        print(f"  {i + 1}. {a.value}")

    print("\nAutomatic selection (no candidates):")
    r = m.select([])
    print(f"  → {r.interpretation.name} (automatic={r.is_automatic})")

    print("\nApply rule to all axioms:")
    for a in ODYSSEUS_ORDER:
        r = m.select([a])
        print(f"  reject {a.value} → {r.interpretation.name}")

    print("\nForbidden: two rejections")
    r = m.select_two(Axiom.R, Axiom.U)
    print(f"  forbidden={r.forbidden} | {r.reason}")

    print("\nTheorems:")
    for report in verify_all_theorems():
        mark = "✓" if report.passed else "✗"
        print(f"  {mark} {report.name}: {report.detail}")


if __name__ == "__main__":
    main()
