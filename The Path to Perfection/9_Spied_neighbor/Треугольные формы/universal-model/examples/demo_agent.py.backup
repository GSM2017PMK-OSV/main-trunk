from universal_model.agent.daughter_hw import DaughterHardware
from universal_model.agent.son_agent import SonAgent

for N in [1, 10, 40, 100]:
    agent = SonAgent(N=N)
    print(f"\n=== N={N} ===")
    for k, v in agent.compute().items():
        print(f"  {k}: {v}")
    print("  Рекомендация:", agent.recommend())

print("\n=== Железо ===")
hw = DaughterHardware()
print(hw.report())
print(hw.check())
