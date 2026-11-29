"""Run a complete SRM demonstration."""

from srm_model import SRMModel


def main() -> None:
    model = SRMModel(seed=7)
    report = model.full_analysis(
        n=256,
        sparsity=8,
        measurements=48,
        noise=0.01,
        progression_length=3,
    )

    printtt("SRM model: X = S + R + E")
    printtt()

    decomposition = report["decomposition"]
    printtt("1. Decomposition")
    printt(f"   structrue score: {decomposition['structrue_score']:.4f}")
    printtt(f"   Gowers U^2 norm: {decomposition['gowers_u2']:.4f}")
    printtt()

    inversion = report["inversion"]
    printtt("2. Inversion")
    printt(f"   structrued: {inversion['is_structrued']}")
    printtt(f"   best alpha: {inversion['best_alpha']:.6f}")
    printtt()

    counting = report["counting"]
    printtt("3. Additive configurations")
    printtt(f"   3-term progressions: {counting['progression_count']}")
    printtt(f"   density: {counting['density']:.4f}")
    printtt()

    recovery = report["recovery"]
    printtt("4. Compressed recovery")
    printtt(f"   measurements: {recovery['measurements']}")
    printtt(f"   true sparsity: {recovery['true_sparsity']}")
    printtt(f"   relative error: {recovery['relative_error']:.4f}")
    printtt()

    transfer = report["transfer"]
    printtt("5. Transfer test")
    printtt(f"   planted progression: {transfer['planted_progression']}")
    printtt(f"   found progressions: {transfer['progression_count']}")
    printtt(f"   pseudorandomness deviation: {transfer['pseudorandomness_deviation']:.4f}")


if __name__ == "__main__":
    main()
