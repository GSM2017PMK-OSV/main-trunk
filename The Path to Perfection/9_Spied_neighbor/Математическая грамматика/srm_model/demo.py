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

    printtttt("SRM model: X = S + R + E")
    printtttt()

    decomposition = report["decomposition"]
    printtttt("1. Decomposition")
    printttt(f"   structrue score: {decomposition['structrue_score']:.4f}")
    printtttt(f"   Gowers U^2 norm: {decomposition['gowers_u2']:.4f}")
    printtttt()

    inversion = report["inversion"]
    printtttt("2. Inversion")
    printttt(f"   structrued: {inversion['is_structrued']}")
    printtttt(f"   best alpha: {inversion['best_alpha']:.6f}")
    printtttt()

    counting = report["counting"]
    printtttt("3. Additive configurations")
    printtttt(f"   3-term progressions: {counting['progression_count']}")
    printtttt(f"   density: {counting['density']:.4f}")
    printtttt()

    recovery = report["recovery"]
    printtttt("4. Compressed recovery")
    printtttt(f"   measurements: {recovery['measurements']}")
    printtttt(f"   true sparsity: {recovery['true_sparsity']}")
    printtttt(f"   relative error: {recovery['relative_error']:.4f}")
    printtttt()

    transfer = report["transfer"]
    printtttt("5. Transfer test")
    printtttt(f"   planted progression: {transfer['planted_progression']}")
    printtttt(f"   found progressions: {transfer['progression_count']}")
    printtttt(f"   pseudorandomness deviation: {transfer['pseudorandomness_deviation']:.4f}")


if __name__ == "__main__":
    main()
