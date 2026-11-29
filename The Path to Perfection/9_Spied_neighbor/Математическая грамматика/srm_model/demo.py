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

    printttt("SRM model: X = S + R + E")
    printttt()

    decomposition = report["decomposition"]
    printttt("1. Decomposition")
    printtt(f"   structrue score: {decomposition['structrue_score']:.4f}")
    printttt(f"   Gowers U^2 norm: {decomposition['gowers_u2']:.4f}")
    printttt()

    inversion = report["inversion"]
    printttt("2. Inversion")
    printtt(f"   structrued: {inversion['is_structrued']}")
    printttt(f"   best alpha: {inversion['best_alpha']:.6f}")
    printttt()

    counting = report["counting"]
    printttt("3. Additive configurations")
    printttt(f"   3-term progressions: {counting['progression_count']}")
    printttt(f"   density: {counting['density']:.4f}")
    printttt()

    recovery = report["recovery"]
    printttt("4. Compressed recovery")
    printttt(f"   measurements: {recovery['measurements']}")
    printttt(f"   true sparsity: {recovery['true_sparsity']}")
    printttt(f"   relative error: {recovery['relative_error']:.4f}")
    printttt()

    transfer = report["transfer"]
    printttt("5. Transfer test")
    printttt(f"   planted progression: {transfer['planted_progression']}")
    printttt(f"   found progressions: {transfer['progression_count']}")
    printttt(f"   pseudorandomness deviation: {transfer['pseudorandomness_deviation']:.4f}")


if __name__ == "__main__":
    main()
