import numpy as np
from navsim.swarm import (
    consensus_mean, formation_offsets,
    comm_graph, laplacian, connectivity,
)

def test_consensus_converges_to_mean():
    values = [np.array([1.0, 0.0, 0.0]),
              np.array([0.0, 1.0, 0.0]),
              np.array([0.0, 0.0, 1.0])]
    neighbors = [[1, 2], [0, 2], [0, 1]]
    out = consensus_mean(values, neighbors, eps=0.3, iters=200)
    mean = np.mean(values, axis=0)
    for x in out:
        assert np.allclose(x, mean, atol=1e-2)

def test_formation_line():
    offsets = formation_offsets("line", 4, 5.0)
    assert offsets.shape == (4, 3)
    assert np.allclose(offsets[1] - offsets[0], [5.0, 0.0, 0.0])

def test_formation_circle():
    offsets = formation_offsets("circle", 6, 10.0)
    radii = np.linalg.norm(offsets[:, :2], axis=1)
    assert np.allclose(radii, 10.0, atol=1e-6)

def test_comm_graph_connectivity():
    positions = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0]], dtype=float)
    A = comm_graph(positions, comm_range=15.0)
    assert A[0, 1] == 1
    assert A[0, 2] == 0
    L = laplacian(A)
    assert connectivity(L) > 0
