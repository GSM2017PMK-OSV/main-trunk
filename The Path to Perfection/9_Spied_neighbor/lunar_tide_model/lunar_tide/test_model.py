import unittest
import numpy as np
from lunar_tide.harmonics import predict_tide, prediction_metrics
from lunar_tide.potential import moon_sun_equilibrium_height

class TestTideModel(unittest.TestCase):
    def test_zero_constituents_constant_level(self):
        y = predict_tide(["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"], {}, mean_level=1.25)
        np.testing.assert_allclose(y, [1.25, 1.25])

    def test_single_constituent_bounded(self):
        y = predict_tide(
            ["2000-01-01T00:00:00Z", "2000-01-01T06:00:00Z"],
            {"M2": {"amplitude_m": 1.0, "phase_deg": 0.0}}
        )
        self.assertTrue(np.all(np.abs(y) <= 1.0 + 1e-12))

    def test_metrics(self):
        m = prediction_metrics([1, 2, 3], [1, 2, 4])
        self.assertAlmostEqual(m["mae_m"], 1/3)
        self.assertAlmostEqual(m["rmse_m"], np.sqrt(1/3))

    def test_equilibrium_potential_finite(self):
        h = moon_sun_equilibrium_height(55.0, 20.0, 5.0, 30.0, 0.0)
        self.assertTrue(np.isfinite(h))

if __name__ == "__main__":
    unittest.main()
