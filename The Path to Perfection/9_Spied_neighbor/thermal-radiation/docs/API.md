# API Reference

## `thermal_radiation.planck`
- `B_nu(nu, T)` — спектральная яркость по частоте
- `B_lambda(lam, T)` — спектральная яркость по длине волны
- `u_nu(nu, T)` — плотность энергии
- `peak_frequency(T)`, `peak_wavelength(T)`

## `thermal_radiation.wien`
- `B_nu_wien(nu, T)` — коротковолновый предел
- `wien_shift(T)`, `wien_shift_inverse(lam)`, `b_value()`

## `thermal_radiation.rayleigh_jeans`
- `B_nu_rj(nu, T)`, `B_lambda_rj(lam, T)`, `divergence_note()`

## `thermal_radiation.stefan_boltzmann`
- `energy_luminosity(T)`, `sigma_value()`

## `thermal_radiation.limits`
- `regime(nu, T)` — `'classical' | 'quantum' | 'transition'`
- `relative_error_planck_vs_rj(nu, T)`
- `relative_error_planck_vs_wien(nu, T)`
- `correspondence_check(T, nu_low, nu_high)`

## `thermal_radiation.gray_body`
- `B_lambda_gray(lam, T, epsilon)`
- `energy_luminosity_gray(T, epsilon)`

## `thermal_radiation.integrals`
- `total_energy_density(T)`
- `fraction_below_wavelength(lam_cut, T)`
- `fraction_above_wavelength(lam_cut, T)`
- `fraction_in_band(lam_min, lam_max, T)`
- `photon_number_density(T)`
- `mean_photon_energy(T)`

## `thermal_radiation.statistics`
- `bose_einstein(nu, T)`, `boltzmann_classical(nu, T)`
- `occupation_ratio(nu, T)`, `degeneracy_parameter(nu, T)`
- `check_classical_limit(nu, T)`
