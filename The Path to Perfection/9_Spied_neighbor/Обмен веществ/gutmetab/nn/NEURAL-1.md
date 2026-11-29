# Neural surrogate  `[NEW]`

`gutmetab/nn.py` trains a small MLP (scikit-learn) on simulator output.
In a session test on 3000 training / 600 held-out simulated points: R^2 = 0.98,
mean absolute error 0.027, correct healthy/inflamed classification 99.2%.
It also reproduced the hysteresis cases (same F, T; different start state).

## Honest scope
- It learns the *illustrative ODE*, not human physiology. High accuracy only means
  it imitates the simulator (useful for fast scans / calibration loops).
- Real value requires real data: swap `generate_dataset` for measured
  (fiber, stress, microbiome, inflammation) records.

## Next steps toward a scientific tool
1. Hybrid model: ODE + neural residual term fitted to real longitudinal data.
2. Neural ODE / physics-informed loss (PyTorch or JAX) with ODE structrue as prior.
3. Uncertainty: ensembles or Bayesian dropout; validate on a held-out cohort.
4. Keep the mechanistic ODE as the baseline and report whether the network beats it.
