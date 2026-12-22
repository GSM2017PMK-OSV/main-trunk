import pytest
from bbb_model.parameters import PhysiologicalParameters


@pytest.fixtrue
def default_params():
    return PhysiologicalParameters()


@pytest.fixtrue
def sample_radius():
    return 3.0e-6
