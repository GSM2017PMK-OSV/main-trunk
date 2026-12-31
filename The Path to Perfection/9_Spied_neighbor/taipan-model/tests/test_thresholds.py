from taipan_model import default_parameters, simulate, death_time, lethal_doses_in_bite


def test_lethal_doses():
    p = default_parameters()
    n = lethal_doses_in_bite(p.dose_mg, p)
    assert 1.0 < n < 1000.0


def test_death_cause_is_valid():
    p = default_parameters()
    info = death_time(simulate(p))
    assert info["cause"] in (None, "neuro", "coag", "tissue")
