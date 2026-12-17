import numpy as np
from navsim.rtk import RTK
from navsim.dvl import DVL
from navsim.echo import EchoSounder
from navsim.acoustic import USBL, LBL
from navsim.imu import IMU

def test_rtk_noise_level():
    rng = np.random.default_rng(0)
    rtk = RTK(sigma=0.01, rng=rng)
    errs = [np.linalg.norm(rtk.measure(np.zeros(3))[0]) for _ in range(1000)]
    assert 0.005 < np.mean(errs) < 0.05

def test_dvl():
    rng = np.random.default_rng(1)
    dvl = DVL(sigma=0.02, rng=rng)
    z, R = dvl.measure(np.array([1.0, 2.0, 3.0]))
    assert z.shape == (3,)
    assert R.shape == (3, 3)

def test_echo():
    rng = np.random.default_rng(2)
    echo = EchoSounder(sigma=0.5, seafloor_z=-50.0, rng=rng)
    z, R = echo.measure(np.array([0, 0, -20.0]))
    assert np.isclose(z[0], 30.0, atol=2.0)

def test_lbl_trilateration():
    rng = np.random.default_rng(3)
    beacons = np.array([
        [0, 0, 0], [100, 0, 0], [0, 100, 0], [0, 0, 50]
    ], dtype=float)
    lbl = LBL(beacons, sigma_range=0.1, rng=rng)
    true_r = np.array([30.0, 40.0, 20.0])
    z, _ = lbl.measure(true_r)
    r_est = lbl.trilaterate(z, init=np.array([0.0, 0.0, 0.0]), iters=20)
    assert np.linalg.norm(r_est - true_r) < 1.0

def test_usbl_roundtrip():
    rng = np.random.default_rng(4)
    buoy_pos = np.array([0, 0, 0], dtype=float)
    buoy_rot = np.eye(3)
    usbl = USBL(buoy_pos, buoy_rot, 0.1, 0.01, rng)
    true_r = np.array([10.0, 20.0, -30.0])
    (R_m, a_m, b_m), _ = usbl.measure(true_r)
    r_est = usbl.to_ned(R_m, a_m, b_m)
    assert np.linalg.norm(r_est - true_r) < 1.0
