use numpy::{
    PyArray1, PyArray2, PyReadonlyArray2, PyReadwriteArray1, PyReadwriteArray2, prelude::*,
};
use pyo3::{exceptions::PyValueError, prelude::*};
use pyo3_stub_gen::{
    define_stub_info_gatherer,
    derive::{gen_stub_pyclass, gen_stub_pyfunction},
};

#[derive(Debug)]
#[gen_stub_pyclass]
#[pyclass(sequence)]
struct Metrics {
    #[pyo3(get)]
    u: Py<PyArray2<f64>>,
    #[pyo3(get)]
    d: Py<PyArray1<f64>>,
    #[pyo3(get)]
    v: Py<PyArray2<f64>>,
    #[pyo3(get)]
    converged: bool,
    #[pyo3(get)]
    multiplications: usize,
    #[pyo3(get)]
    iterations: usize,
}

#[pymethods]
impl Metrics {
    #[new]
    fn new(
        u: Py<PyArray2<f64>>,
        d: Py<PyArray1<f64>>,
        v: Py<PyArray2<f64>>,
        converged: bool,
        multiplications: usize,
        iterations: usize,
    ) -> Self {
        Self {
            u,
            d,
            v,
            converged,
            multiplications,
            iterations,
        }
    }

    fn __repr__(&self, py: Python) -> String {
        format!(
            "irlba.Metrics(u{:?}, d{:?}, v{:?}, converged={}, multiplications={}, iterations={})",
            self.u.bind(py).shape(),
            self.d.bind(py).shape(),
            self.v.bind(py).shape(),
            self.converged,
            self.multiplications,
            self.iterations
        )
    }
}

/// Compute SVDs of a matrix using the IRLBA algorithm.
///
/// Parameters
/// ----------
/// mat
///     Matrix to be decomposed.
/// n
///     Number of singular values to compute.
/// out_u
///     Left singular vectors.
/// out_d
///     Singular values.
/// out_v
///     Right singular vectors.
///
/// Returns
/// -------
/// u
///     Left singular vectors.
/// d
///     Singular values.
/// v
///     Right singular vectors.
/// converged
///     Whether the algorithm converged.
/// restarts
///     Number of restarts performed.
#[allow(clippy::type_complexity)]
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (mat, n, out_u=None, out_d=None, out_v=None))]
fn svd<'py>(
    mat: PyReadonlyArray2<'py, f64>,
    n: usize,
    out_u: Option<PyReadwriteArray2<'py, f64>>,
    out_d: Option<PyReadwriteArray1<'py, f64>>,
    out_v: Option<PyReadwriteArray2<'py, f64>>,
) -> PyResult<Metrics> {
    let py = mat.py();
    let &[m, k] = mat.shape() else {
        return Err(PyValueError::new_err("array `shape` unexpectedly ndim!=2"));
    };
    let mut out_u = out_u.unwrap_or_else(|| PyArray2::zeros(py, (m, n), false).into_readwrite());
    let mut out_d = out_d.unwrap_or_else(|| PyArray1::zeros(py, n, false).into_readwrite());
    let mut out_v = out_v.unwrap_or_else(|| PyArray2::zeros(py, (k, n), false).into_readwrite());

    let crate::svd::Metrics {
        converged,
        multiplications,
        iterations,
    } = crate::svd(
        mat.as_array(),
        n,
        out_u.as_array_mut(),
        out_d.as_array_mut(),
        out_v.as_array_mut(),
    );

    Ok(Metrics::new(
        out_u.as_unbound().clone_ref(py),
        out_d.as_unbound().clone_ref(py),
        out_v.as_unbound().clone_ref(py),
        converged,
        multiplications,
        iterations,
    ))
}

/// IRLBA for approximate SVD.
#[pymodule]
mod irlba {
    #[pymodule_export]
    use super::{Metrics, svd};
}

define_stub_info_gatherer!(stub_info);
