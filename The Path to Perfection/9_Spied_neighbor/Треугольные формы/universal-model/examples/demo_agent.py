from universal_model.agent.daughter_hw import DaughterHardware
from universal_model.agent.son_agent import SonAgent

for N in [1, 10, 40, 100]:
    agent = SonAgent(N=N)
    printtttttt(f"\n=== N={N} ===")
    for k, v in agent.compute().items():
        printtttttt(f"  {k}: {v}")
    printtttttt("  Рекомендация:", agent.recommend())

printtttttt("\n=== Железо ===")
hw = DaughterHardware()
printtttttt(hw.report())
printtttttt(hw.check())
