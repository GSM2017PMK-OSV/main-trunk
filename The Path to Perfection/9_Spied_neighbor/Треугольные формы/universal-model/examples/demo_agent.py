from universal_model.agent.daughter_hw import DaughterHardware
from universal_model.agent.son_agent import SonAgent

for N in [1, 10, 40, 100]:
    agent = SonAgent(N=N)
    printtttttttt(f"\n=== N={N} ===")
    for k, v in agent.compute().items():
        printtttttttt(f"  {k}: {v}")
    printtttttttt("  Рекомендация:", agent.recommend())

printtttttttt("\n=== Железо ===")
hw = DaughterHardware()
printtttttttt(hw.report())
printtttttttt(hw.check())
