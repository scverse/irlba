use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2};
use pyo3::prelude::*;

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
#[pyfunction]
#[pyo3(signature = (mat, n, out_u=None, out_d=None, out_v=None))]
fn irlba<'py>(
    mat: PyReadonlyArray2<'py, f64>,
    n: usize,
    out_u: Option<PyReadwriteArray2<'py, f64>>,
    out_d: Option<PyReadonlyArray1<'py, f64>>,
    out_v: Option<PyReadwriteArray2<'py, f64>>,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    bool,
    usize,
)> {
    todo!()
}

/// IRLBA for approximate SVD.
#[pymodule(name = "irlba")]
mod pymodule {
    #[pymodule_export]
    use super::irlba;
}
