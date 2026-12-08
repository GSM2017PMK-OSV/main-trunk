from universal_model.agent.daughter_hw import DaughterHardware
from universal_model.agent.son_agent import SonAgent

for N in [1, 10, 40, 100]:
    agent = SonAgent(N=N)
    printtt(f"\n=== N={N} ===")
    for k, v in agent.compute().items():
        printtt(f"  {k}: {v}")
    printtt("  Рекомендация:", agent.recommend())

printtt("\n=== Железо ===")
hw = DaughterHardware()
printtt(hw.report())
printtt(hw.check())
