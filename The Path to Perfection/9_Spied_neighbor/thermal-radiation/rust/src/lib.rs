//! Rust-ядро для thermal-radiation (PyO3).
//!
//! Экспортирует быстрые реализации формулы Планка.

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

const H: f64 = 6.62607015e-34;
const K: f64 = 1.380649e-23;
const C: f64 = 299792458.0;

/// B(ν,T) = (2hν³/c²) / (exp(hν/kT) − 1)
#[pyfunction]
fn b_nu_rs<'py>(
    py: Python<'py>,
    nu: PyReadonlyArray1<'py, f64>,
    T: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let nu = nu.as_array();
    let mut out = Vec::with_capacity(nu.len());
    let prefactor = 2.0 * H / (C * C);
    for &v in nu.iter() {
        let x = H * v / (K * T);
        let denom = x.exp_m1(); // expm1 для точности
        let val = if denom == 0.0 { 0.0 } else { prefactor * v.powi(3) / denom };
        out.push(val);
    }
    Ok(PyArray1::from_vec_bound(py, out))
}

/// B(λ,T) = (2hc²/λ⁵) / (exp(hc/(λkT)) − 1)
#[pyfunction]
fn b_lambda_rs<'py>(
    py: Python<'py>,
    lam: PyReadonlyArray1<'py, f64>,
    T: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let lam = lam.as_array();
    let mut out = Vec::with_capacity(lam.len());
    let prefactor = 2.0 * H * C * C;
    for &l in lam.iter() {
        let x = H * C / (l * K * T);
        let denom = x.exp_m1();
        let val = if denom == 0.0 { 0.0 } else { prefactor / (l.powi(5) * denom) };
        out.push(val);
    }
    Ok(PyArray1::from_vec_bound(py, out))
}

/// λ_max = b / T, b ≈ 2.897771955e-3 м·К
#[pyfunction]
fn wien_shift_rs(T: f64) -> f64 {
    const B: f64 = 2.897771955e-3;
    B / T
}

#[pymodule]
fn thermal_radiation_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(b_nu_rs, m)?)?;
    m.add_function(wrap_pyfunction!(b_lambda_rs, m)?)?;
    m.add_function(wrap_pyfunction!(wien_shift_rs, m)?)?;
    Ok(())
}
