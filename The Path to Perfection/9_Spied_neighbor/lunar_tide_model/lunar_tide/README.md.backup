# Lunar Tide Model 3.0

A more useful and scientifically honest next step: a modular tide toolkit separating
(1) fundamental Earth–Moon–Sun tide-generating potential from
(2) local ocean response represented by harmonic constants.

## Why this architecture?

The gravitational potential is global and can be derived from Newtonian mechanics.
The actual coastal water level is strongly controlled by bathymetry, coastlines,
resonance, friction and basin geometry. Therefore a local tide forecast needs
station-specific harmonic constants or a validated hydrodynamic ocean model.

This version implements:
- Newtonian degree-2 lunar and solar tide-generating potential;
- equilibrium-height calculation;
- harmonic synthesis for Q1, O1, P1, K1, N2, M2, S2 and K2;
- CSV prediction workflow;
- optional validation against observed levels (bias, MAE, RMSE, correlation).

It intentionally does NOT claim that example harmonic constants are real data.

## Install

```bash
python -m pip install -r requirements.txt
```

## Run example

```bash
python -m lunar_tide.cli --input example_times.csv --config example_station.json --output prediction.csv
```

## Input format

CSV must contain `time_utc` in ISO-8601 with timezone, e.g. `2026-12-10T12:00:00Z`.
Optionally include `observed_level_m` to calculate validation metrics.

JSON station config:
- `epoch`: phase reference epoch (UTC);
- `mean_level_m`: chosen datum offset;
- `constituents`: amplitude (m) and phase (degrees) for each constituent.

Phase convention:
`eta(t) = mean_level + sum(H * cos(speed * elapsed_hours - phase))`.
Harmonic constants must be converted to this convention and reference epoch.

## Important limits

- No nodal corrections or astronomical equilibrium arguments are applied in this simple
  harmonic synthesizer. For multi-year predictions, nodal modulation matters.
- No meteorological surge, atmospheric pressure, wind setup, river discharge or waves.
- No bathymetry/coastline hydrodynamic solver in this version.
- Synthetic example constants are not a forecast for any real port.
- A robust local forecast requires quality-controlled gauge data and harmonic analysis,
  or trusted local harmonic constants, then validation on withheld observations.

## Recommended next development stage (3.1)

1. Add harmonic-constant estimation from multi-month/hourly tide-gauge observations
   using least squares and standard astronomical arguments.
2. Add nodal corrections and satellite constituents.
3. Add comparison plots and residual diagnostics.
4. For global physics, couple a validated ocean model to real bathymetry and coastline
   data rather than treating a uniform-depth sphere as the real ocean.
