import json
from odysseus.compare import compare_models


def main():
    for c in compare_models():
        print(json.dumps({
            "model": c.model,
            "basis": c.basis_size,
            "accept": c.accept,
            "reject": c.reject,
            "n_interpretations": c.n_interpretations,
            "has_copenhagen": c.has_copenhagen,
            "has_bijection": c.has_bijection,
            "class_distribution": c.class_distribution,
        }, indent=2, ensure_ascii=False))
        print("-" * 40)


if __name__ == "__main__":
    main()
