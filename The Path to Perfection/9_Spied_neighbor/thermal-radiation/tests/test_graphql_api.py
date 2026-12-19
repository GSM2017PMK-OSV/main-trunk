import pytest

strawberry = pytest.importorskip("strawberry")

from thermal_radiation import graphql_api


def test_schema_exists():
    assert graphql_api.schema is not None


def test_query_spectrum():
    query = """
    query {
      spectrum(temperature: 5778.0, nPoints: 5) {
        wavelength
        planck
        peakWavelength
      }
    }
    """
    result = graphql_api.schema.execute_sync(query)
    assert result.errors is None
    assert len(result.data["spectrum"]["wavelength"]) == 5


def test_query_wien():
    query = """
    query {
      wien(temperature: 5778.0) {
        lambdaMax
        bConstant
      }
    }
    """
    result = graphql_api.schema.execute_sync(query)
    assert result.errors is None
    assert 4.9e-7 < result.data["wien"]["lambdaMax"] < 5.1e-7
