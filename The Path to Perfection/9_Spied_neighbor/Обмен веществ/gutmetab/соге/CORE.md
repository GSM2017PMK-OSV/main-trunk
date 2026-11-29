# Minimal testable core  `[NEW]`

## Model
dI/dt = alpha - beta F (1 + gamma A) - I + kappa I^2/(1 + I^2)   (delta = 1, K = 1 by scaling)

Observed: I (e.g. standardized CRP). Inputs: F (fiber, g/day, standardized), A (Akkermansia
relative abundance from metagenomics). 4 free parameters.

## Falsifiable hypotheses
| ID | Claim | Rejected if |
|---|---|---|
| H1 | beta > 0: fiber lowers inflammation | CI of beta includes 0 or is negative |
| H2 | gamma > 0: fiber effect larger at higher Akkermansia | CI of gamma includes 0 |
| H3 | kappa > 2: bistability / hysteresis | CI of kappa lies below 2, or no history dependence in data |
| M | Model adequacy | a linear model (kappa=0) fits equally well by AIC/BIC on held-out subjects |

## Data design required (shown by the synthetic tests)
- Akkermansia must **vary across subjects**. With A constant, beta and gamma are collinear
  (condition number ~1e8 in the session run), so H2 cannot be tested.
- Repeated measures per person, with fiber changes during follow-up.
- Different starting inflammation levels (to see history dependence for H3).

## Synthetic validation (session result, 60 subjects, noise sd 0.05)
True (0.35, 0.30, 1.0, 1.6) -> estimated (0.348, 0.296, 1.045, 1.604); condition number ~44.
This shows the *procedure* works if the model is right, NOT that the model is right.

## Protocol
1. Pre-register hypotheses and rejection rules above.
2. Fit on cohort 1; evaluate on cohort 2 (no refitting).
3. Compare with a linear baseline (kappa = 0) and report both.
4. Report profile-likelihood intervals, not only point estimates.
