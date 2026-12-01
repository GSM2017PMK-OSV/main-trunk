"""Run a complete SRM demonstration"""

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

    ("SRM model: X = S + R + E")
    ()

    decomposition = report["decomposition"]
    ("1. Decomposition")
    (f"   structrue score: {decomposition['structrue_score']:.4f}")
    (f"   Gowers U^2 norm: {decomposition['gowers_u2']:.4f}")
    ()

    inversion = report["inversion"]
    ("2. Inversion")
    (f"   structrued: {inversion['is_structrued']}")
    (f"   best alpha: {inversion['best_alpha']:.6f}")
    ()

    counting = report["counting"]
    ("3. Additive configurations")
    (f"   3-term progressions: {counting['progression_count']}")
    (f"   density: {counting['density']:.4f}")
    ()

    recovery = report["recovery"]
    ("4. Compressed recovery")
    (f"   measurements: {recovery['measurements']}")
    (f"   true sparsity: {recovery['true_sparsity']}")
    (f"   relative error: {recovery['relative_error']:.4f}")
    ()

    transfer = report["transfer"]
    ("5. Transfer test")
    (f"   planted progression: {transfer['planted_progression']}")
    (f"   found progressions: {transfer['progression_count']}")
    (f"   pseudorandomness deviation: {transfer['pseudorandomness_deviation']:.4f}")


if __name__ == "__main__":
    main()
