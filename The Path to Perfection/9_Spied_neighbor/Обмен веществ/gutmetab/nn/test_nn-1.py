"""[NEW] Surrogate checks (small dataset to keep runtime short)."""
import numpy as np
from sklearn.metrics import r2_score
from gutmetab.nn import train, generate_dataset, predict_inflammation

def test_surrogate_matches_simulator_and_hysteresis():
    model = train(n_train=1200, seed=1)
    Xte, yte = generate_dataset(200, seed=99)
    assert r2_score(yte, model.predict(Xte)) > 0.85
    healthy = predict_inflammation(model, 1.0, 0.8, 0.5, sick_start=False)
    sick = predict_inflammation(model, 1.0, 0.8, 0.5, sick_start=True)
    assert sick - healthy > 0.5      # hysteresis reproduced
