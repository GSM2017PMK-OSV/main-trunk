"""[NEW] Surrogate neural network trained on the mechanistic simulator.

What it is: an MLP that learns the map (fiber F, stress T, initial Akkermansia A0,
start-state flag s) -> equilibrium inflammation I of the ODE in model.py.
s=0 starts from the healthy state, s=1 from the sick state, so the network can
reproduce the model's hysteresis (same F, T, different outcome).

What it is NOT: it is trained on synthetic data from the illustrative ODE, so it
inherits every limitation of that ODE. It learns the model, not human biology.
Replace `generate_dataset` with real measurements to make it a real predictor.
"""
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .model import Params, equilibrate

HEALTHY = [0.9, 0.05, 0.2, 0.5, 0.3]
SICK = [0.1, 2.0, 1.5, 0.15, 0.3]

def generate_dataset(n, seed=0, t_end=150.0):
    rng = np.random.default_rng(seed)
    X = np.empty((n, 4)); y = np.empty(n)
    for k in range(n):
        F = rng.uniform(0.2, 2.5); T = rng.uniform(0, 2.0)
        A0 = rng.uniform(0, 1); s = int(rng.integers(0, 2))
        x0 = list(SICK if s else HEALTHY); x0[3] = A0
        y[k] = equilibrate(x0, F, T, 0.0, Params(), t_end)[1]
        X[k] = (F, T, A0, s)
    return X, y

def train(n_train=3000, seed=0, hidden=(64, 64)):
    X, y = generate_dataset(n_train, seed)
    model = make_pipeline(StandardScaler(),
                          MLPRegressor(hidden, max_iter=1500, random_state=seed,
                                       early_stopping=True, n_iter_no_change=30))
    return model.fit(X, y)

def predict_inflammation(model, F, T, A0=0.5, sick_start=False):
    return float(model.predict([[F, T, A0, int(sick_start)]])[0])
