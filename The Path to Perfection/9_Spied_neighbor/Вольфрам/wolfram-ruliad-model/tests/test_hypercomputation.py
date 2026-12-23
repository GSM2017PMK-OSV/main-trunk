import pytest
from ruliad.hypercomputation import (TuringMachine, demo_undecidability,
                                     falsification_test, halting_oracle)


def test_turing_machine_runs():
    m = TuringMachine(
        states={"q0", "q1"},
        alphabet={"0", "1", "_"},
        transitions={("q0", "0"): ("q1", "1", "R")},
        start="q0",
        accept="q1",
        reject="q2",
    )
    state, steps = m.run(["0"], max_steps=100)
    assert state == "q1"
    assert steps >= 1


def test_halting_oracle_not_implemented():
    m = TuringMachine(
        states={"q0"},
        alphabet={"0", "_"},
        transitions={},
        start="q0",
        accept="q1",
        reject="q2",
    )
    with pytest.raises(NotImplementedError):
        halting_oracle(m, ["0"])


def test_falsification_criterion():
    result = falsification_test()
    assert result["criterion"] == "hypercomputation_device_exists"
    assert result["expected_in_model"] is False
    assert result["status"] == "not_falsified"


def test_demo_undecidability():
    result = demo_undecidability()
    assert result["state"] in ("timeout", "q0", "q1")
