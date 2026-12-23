from navsim.transition import Phase, TransitionManager


def test_phases():
    tm = TransitionManager()
    tm.update(-10.0, 0.1)
    assert tm.phase == Phase.UNDERWATER
    tm.update(0.0, 0.1)
    assert tm.phase == Phase.SURFACE
    tm.update(5000.0, 0.1)
    assert tm.phase == Phase.ASCENT
    tm.update(400000.0, 0.1)
    assert tm.phase == Phase.ORBIT


def test_sensor_availability():
    tm = TransitionManager()
    tm.update(-10.0, 0.1)
    assert "rtk" not in tm.available_sensors()
    tm.update(0.0, 0.1)
    assert "rtk" in tm.available_sensors()
    tm.update(400000.0, 0.1)
    assert "gnss" in tm.available_sensors()
    assert "sttracker" in tm.available_sensors()
    assert "xnav" in tm.available_sensors()
