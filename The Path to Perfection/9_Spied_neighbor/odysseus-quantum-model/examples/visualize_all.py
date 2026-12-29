from odysseus.visualization import (
    plot_odysseus_order,
    plot_interpretation_map,
    plot_forbidden_transitions,
    plot_empirical_status,
)


def main():
    files = [
        plot_odysseus_order("odysseus_order.png"),
        plot_interpretation_map("interpretation_map.png"),
        plot_forbidden_transitions("forbidden.png"),
        plot_empirical_status("empirical_status.png"),
    ]
    for f in files:
        print(f"Saved: {f}")


if __name__ == "__main__":
    main()
