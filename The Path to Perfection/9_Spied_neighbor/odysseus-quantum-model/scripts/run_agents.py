"""Run the multi-agent CHSH simulator."""

import json
from odysseus.simulator import Simulator


def main():
    sim = Simulator()
    result = sim.run_chsh_experiment()
    print(json.dumps(result, indent=2, ensure_ascii=False))

    forbidden = sim.forbidden_pair("R", "U")
    print("\nForbidden pair R+U:")
    print(json.dumps(forbidden, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
