from universal_model.agent.daughter_hw import DaughterHardware
from universal_model.agent.son_agent import SonAgent

for N in [1, 10, 40, 100]:
    agent = SonAgent(N=N)
    printt(f"\n=== N={N} ===")
    for k, v in agent.compute().items():
        printt(f"  {k}: {v}")
    printt("  Рекомендация:", agent.recommend())

printt("\n=== Железо ===")
hw = DaughterHardware()
printt(hw.report())
printt(hw.check())
