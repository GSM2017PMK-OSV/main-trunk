from river_house.simulate import simulate


def test_simulation_runs():
    result = simulate(steps=50)
    assert "final_state" in result
    assert result["final_state"].n.min() >= 0
    assert result["final_state"].p.max() <= 1.0


def test_order_has_all_agents():
    result = simulate(steps=50)
    assert len(result["order"]) == 5
