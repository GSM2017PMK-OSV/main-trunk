# Recommendations  `[NEW]`

## For using the code
1. Treat outputs as qualitative. Do not interpret "F=3" or "Ab=1" as grams or doses.
2. Before any real-world claim, fit parameters to data (e.g. Bayesian estimation) and report uncertainty.
3. Run a sensitivity analysis (vary every coefficient +/-50%) and check which conclusions survive; the strong hysteresis likely depends on `kI_self`.
4. Add a unit-conversion layer only after calibration.

## For extending the model
- Make G's effect on inflammation an explicit, testable option (currently a hypothesis).
- Add bile-acid state (FXR/TGR5 branch) and a separate insulin-resistance variable R.
- Use `gutmetab/stochastic.py` to study escape rates; compare with Kramers scaling.
- Add continuation (e.g. with `pycont`/AUTO) to compute true bifurcation diagrams.

## For communication
- State that *Akkermansia* is an amplifier in the model; human evidence is limited and causality is not established.
- Keep the model separate from medical advice. Insulin resistance should be managed with a physician.
