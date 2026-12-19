//! # thermal_radiation
//!
//! Формула Планка, закон Вина, Рэлея—Джинса, Стефана—Больцмана.

pub const H: f64 = 6.62607015e-34;
pub const K: f64 = 1.380649e-23;
pub const C: f64 = 299792458.0;
pub const SIGMA: f64 = 5.670374419e-8;
pub const B_WIEN: f64 = 2.897771955e-3;
pub const X_MAX: f64 = 4.965114231744276;

/// B(ν,T) = (2hν³/c²) / (exp(hν/kT) − 1)
pub fn b_nu(nu: f64, t: f64) -> f64 {
    let x = H * nu / (K * t);
    let denom = x.exp_m1();
    if denom == 0.0 {
        return 0.0;
    }
    (2.0 * H / (C * C)) * nu.powi(3) / denom
}

/// B(λ,T) = (2hc²/λ⁵) / (exp(hc/(λkT)) − 1)
pub fn b_lambda(lam: f64, t: f64) -> f64 {
    let x = H * C / (lam * K * t);
    let denom = x.exp_m1();
    if denom == 0.0 {
        return 0.0;
    }
    (2.0 * H * C * C) / (lam.powi(5) * denom)
}

/// λ_max = b / T
pub fn wien_shift(t: f64) -> f64 {
    B_WIEN / t
}

/// M = σ T⁴
pub fn stefan_boltzmann(t: f64) -> f64 {
    SIGMA * t.powi(4)
}

/// B_rj(ν,T) = 2ν²kT/c²
pub fn rayleigh_jeans(nu: f64, t: f64) -> f64 {
    2.0 * nu * nu * K * t / (C * C)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_b_nu_zero() {
        assert_eq!(b_nu(0.0, 5778.0), 0.0);
    }

    #[test]
    fn test_wien_shift_sun() {
        let lam = wien_shift(5778.0);
        assert!((lam - 5.014e-7).abs() < 1e-9);
    }

    #[test]
    fn test_stefan_boltzmann_sun() {
        let m = stefan_boltzmann(5778.0);
        assert!((m - 6.32e7).abs() / m < 0.01);
    }

    #[test]
    fn test_rayleigh_jeans_positive() {
        assert!(rayleigh_jeans(1e9, 300.0) > 0.0);
    }
}
