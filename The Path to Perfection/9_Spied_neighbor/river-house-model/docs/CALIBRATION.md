# Калибровка и многоагентный слой

## Калибровка
Задача: найти θ, минимизируя
\[
\mathcal{L}(\theta)=\sum_{t,i}\big(n_i^{\text{sim}}(t;\theta)-n_i^{\text{obs}}(t)\big)^2
\]
Решается `scipy.optimize.least_squares` (TRF).

```python
from river_house.calibration import calibrate, synthetic_observations
obs = synthetic_observations(cfg, steps=120, noise=0.05)
res = calibrate(obs, cfg, keys=[("ukleika", "r"), ("ukleika", "K")])
