# Model description  `[DUPLICATE]`

Variables (dimensionless): B barrier, I inflammation, C cortisol, A *Akkermansia*, G GLP-1.
Inputs: F fiber, T stress, Ab constant influx of A.

```
dB/dt = 0.8 F (1-B) + 0.5 A (1-B) - 0.6 B (I + 0.5 C)
dI/dt = 0.5 (1-B) + 1.6 I^3/(0.5^3 + I^3) - I (1 + 0.5 G)
dC/dt = T + 0.6 I - C
dA/dt = 0.5 (0.3 + 0.7 B)(1-A) - 0.4 A (1+I) + Ab
dG/dt = 0.5 (0.6 F + 0.5 A) - 0.5 G
```

Biological grounding (qualitative): SCFA from fiber fermentation support the barrier and
GLP-1/PYY release; Amuc_1100 (TLR2) and P9 (Amuc_1631) are proposed *Akkermansia* effectors;
bile acids act through FXR/TGR5; chronic stress raises cortisol and gut permeability.
The link "GLP-1 speeds resolution of inflammation" is a **hypothesis of this model**.

Extended formalism (not implemented numerically): reaction-diffusion in the mucus layer,
SDDE with HPA delay (Hopf), cusp normal form (`gutmetab/cusp.py`), Fokker-Planck /
quasi-potential, Pontryagin optimal control.

Session results (illustrative): at fixed A, the stress threshold of collapse grows with both
fiber and A (fiber dominates); with dynamic A, inflammation lowers A (~0.56 to 0.16-0.22) and the
threshold is slightly lower; hysteresis is strong; no single intervention exits the sick state,
very high fiber (F>=3) or a combination does.
