//! WASM-версия формулы Планка для браузера.

use wasm_bindgen::prelude::*;

const H: f64 = 6.62607015e-34;
const K: f64 = 1.380649e-23;
const C: f64 = 299792458.0;
const B_WIEN: f64 = 2.897771955e-3;

/// B(ν,T) — одна точка.
#[wasm_bindgen]
pub fn b_nu_scalar(nu: f64, t: f64) -> f64 {
    let x = H * nu / (K * t);
    let denom = x.exp_m1();
    if denom == 0.0 {
        return 0.0;
    }
    (2.0 * H / (C * C)) * nu.powi(3) / denom
}

/// B(λ,T) — одна точка.
#[wasm_bindgen]
pub fn b_lambda_scalar(lam: f64, t: f64) -> f64 {
    let x = H * C / (lam * K * t);
    let denom = x.exp_m1();
    if denom == 0.0 {
        return 0.0;
    }
    (2.0 * H * C * C) / (lam.powi(5) * denom)
}

/// λ_max = b/T.
#[wasm_bindgen]
pub fn wien_shift(t: f64) -> f64 {
    B_WIEN / t
}

/// Спектр Планка по массиву длин волн (возвращает Float64Array).
#[wasm_bindgen]
pub fn b_lambda_array(lam: &[f64], t: f64) -> Vec<f64> {
    lam.iter().map(|&l| b_lambda_scalar(l, t)).collect()
}

/// Спектр Рэлея—Джинса по массиву длин волн.
#[wasm_bindgen]
pub fn b_rj_array(lam: &[f64], t: f64) -> Vec<f64> {
    lam.iter().map(|&l| 2.0 * C * K * t / l.powi(4)).collect()
}
