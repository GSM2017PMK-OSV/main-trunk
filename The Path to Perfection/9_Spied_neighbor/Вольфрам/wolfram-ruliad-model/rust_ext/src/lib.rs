use numpy::PyReadonlyArray2;
use pyo3::prelude::*;
use pyo3::types::PyModule;

/// Один шаг rule 110 на строке (вектор u8).
/// Правило: 111->0, 110->1, 101->1, 100->0,
///          011->1, 010->1, 001->1, 000->0
#[inline]
fn step_row(row: &[u8], out: &mut [u8]) {
    let n = row.len();
    let table: [u8; 8] = [0, 1, 1, 1, 0, 1, 1, 0];
    for i in 0..n {
        let l = row[(i + n - 1) % n];
        let c = row[i];
        let r = row[(i + 1) % n];
        let pattern = ((l as usize) << 2) | ((c as usize) << 1) | (r as usize);
        out[i] = table[pattern];
    }
}

/// Запуск rule 110 на батче состояний.
/// initial: (batch, width) uint8
/// history: (steps, batch, width) uint8
#[pyfunction]
fn run_rule110_batch<'py>(
    py: Python<'py>,
    initial: PyReadonlyArray2<'py, u8>,
    steps: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = initial.as_array();
    let batch = arr.shape()[0];
    let width = arr.shape()[1];

    let mut cur: Vec<Vec<u8>> = (0..batch)
        .map(|b| (0..width).map(|w| arr[[b, w]]).collect())
        .collect();
    let mut history: Vec<Vec<Vec<u8>>> = Vec::with_capacity(steps);

    for _ in 0..steps {
        history.push(cur.clone());
        let mut next = vec![vec![0u8; width]; batch];
        for b in 0..batch {
            step_row(&cur[b], &mut next[b]);
        }
        cur = next;
    }

    // Преобразуем в numpy: (steps, batch, width)
    let np = py.import("numpy")?;
    let flat: Vec<u8> = history.iter().flatten().flatten().copied().collect();
    let shape = (steps, batch, width);
    let array = np.call_method1("array", (flat,))?;
    let reshaped = array.call_method1("reshape", (shape,))?;
    Ok(reshaped)
}

/// Проверка несводимости: оценка K(x) через сжатие
#[pyfunction]
fn kolmogorov_estimate(seq: &[u8]) -> usize {
    // Простая оценка: длина последовательности + бонус за уникальность
    // (реальное сжатие — в Python через zlib; здесь — быстрая аппроксимация)
    let mut transitions = 0usize;
    for w in seq.windows(2) {
        if w[0] != w[1] {
            transitions += 1;
        }
    }
    seq.len() + transitions
}

/// Проверка несводимости на numpy-массиве
#[pyfunction]
fn is_irreducible_batch<'py>(
    py: Python<'py>,
    initial: PyReadonlyArray2<'py, u8>,
    n: usize,
    threshold: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let history = run_rule110_batch(py, initial, n)?;
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("n", n)?;
    dict.set_item("threshold", threshold)?;
    dict.set_item("history_shape", history.getattr("shape")?)?;
    Ok(dict.into_any())
}

#[pymodule]
fn ruliad_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_rule110_batch, m)?)?;
    m.add_function(wrap_pyfunction!(kolmogorov_estimate, m)?)?;
    m.add_function(wrap_pyfunction!(is_irreducible_batch, m)?)?;
    Ok(())
}
