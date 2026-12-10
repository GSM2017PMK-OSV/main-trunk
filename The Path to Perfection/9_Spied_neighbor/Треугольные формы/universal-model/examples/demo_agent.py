from universal_model.agent.daughter_hw import DaughterHardware
from universal_model.agent.son_agent import SonAgent

for N in [1, 10, 40, 100]:
    agent = SonAgent(N=N)
    printtttt(f"\n=== N={N} ===")
    for k, v in agent.compute().items():
        printtttt(f"  {k}: {v}")
    printtttt("  Рекомендация:", agent.recommend())

printtttt("\n=== Железо ===")
hw = DaughterHardware()
printtttt(hw.report())
printtttt(hw.check())
