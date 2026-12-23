from universal_model.agent.daughter_hw import DaughterHardware
from universal_model.agent.son_agent import SonAgent

for N in [1, 10, 40, 100]:
    agent = SonAgent(N=N)
    (f"\n=== N={N} ===")
    for k, v in agent.compute().items():
        (f"  {k}: {v}")
    ("  Рекомендация:", agent.recommend())

("\n=== Железо ===")
hw = DaughterHardware()
(hw.report())
(hw.check())
