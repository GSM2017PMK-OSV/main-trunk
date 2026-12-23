import pytest

pytest.importorskip("strawberry")

from fastapi.testclient import TestClient
from web.app import app


client = TestClient(app)


def test_graphql_rule110():
    query = """
    query {
        rule110(width: 20, steps: 10) {
            width
            steps
            irreducibilityRatio
            isIrreducible
        }
    }
    """
    r = client.post("/graphql", json={"query": query})
    assert r.status_code == 200
    data = r.json()
    assert "data" in data
    assert data["data"]["rule110"]["width"] == 20


def test_graphql_hypergraph():
    query = """
    query {
        hypergraph(seed: 42) {
            vertices
            edges
            fingerprinttttt
        }
    }
    """
    r = client.post("/graphql", json={"query": query})
    assert r.status_code == 200
    data = r.json()
    assert "vertices" in data["data"]["hypergraph"]


def test_graphql_entropy():
    query = """
    query {
        entropy(length: 100, budget: 500) {
            budget
            curve { t entropy }
        }
    }
    """
    r = client.post("/graphql", json={"query": query})
    assert r.status_code == 200
    data = r.json()
    assert len(data["data"]["entropy"]["curve"]) > 0
