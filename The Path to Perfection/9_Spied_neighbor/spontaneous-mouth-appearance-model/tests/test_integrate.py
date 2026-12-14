from smam.integrate import run_full_model


def test_full_model(default_cfg):
    res = run_full_model(default_cfg)
    assert 0.0 <= res.p_tunnel <= 1.0
    assert res.entropy >= 0
    assert res.acoustic_duration > 0
    assert isinstance(res.not_in_time, bool)
    assert res.R0 > 0
    assert res.landauer > 0
