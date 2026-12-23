import numpy as np
from navsim.gnss_space import SpaceGNSS, dilution_of_precision, dop_matrix
from navsim.orbit import kepler_to_rv


def test_dop_simple():
    r_rx = np.zeros(3)
    sats = np.array(
        [
            [20000e3, 0, 0],
            [0, 20000e3, 0],
            [0, 0, 20000e3],
            [-20000e3, 0, 0],
        ],
        dtype=float,
    )
    H = dop_matrix(r_rx, sats)
    dop = dilution_of_precision(H)
    assert dop["GDOP"] > 0
    assert np.isfinite(dop["GDOP"])


def test_space_gnss_returns():
    rng = np.random.default_rng(0)
    gnss = SpaceGNSS(["GPS"], sigma_code=0.3, rng=rng)
    r_leo, _ = kepler_to_rv(6778e3, 0.0, 0.9, 0.0, 0.0, 0.0)
    rhos, H, sats = gnss.measure(r_leo, t=1000.0)
    assert rhos.ndim == 1
    assert H.shape[0] == rhos.shape[0]
    assert H.shape[1] == 4
