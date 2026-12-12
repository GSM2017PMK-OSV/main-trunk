import unittest
from ure.memory import MemoryStore, MemoryRecord
from ure.control import ActionPolicy, ActionRequest
from ure.health import health_score

class CoreTests(unittest.TestCase):
    def test_critical_memory_does_not_decay(self):
        r = MemoryRecord("safety", "rule", 0, critical=True)
        self.assertEqual(r.score(1000), 1.0)

    def test_external_effect_requires_approval(self):
        p = ActionPolicy({"send_command"})
        self.assertFalse(p.permits(ActionRequest("send_command", 0.1, True, False)))
        self.assertTrue(p.permits(ActionRequest("send_command", 0.1, True, True)))

    def test_health_score(self):
        self.assertAlmostEqual(health_score({"cpu": 1, "ram": 0.5},
                                            {"cpu": 1, "ram": 1}), 0.75)

if __name__ == "__main__":
    unittest.main()
