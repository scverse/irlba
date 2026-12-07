use ndarray::{Array, Dimension};
use numpy::{
    IntoPyArray, PyArray, PyArray1, PyArray2, PyReadonlyArray2, PyReadwriteArray,
    PyReadwriteArray1, PyReadwriteArray2,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::Options;
use crate::compute::compute;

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
fn svds<'py>(
    mat: PyReadonlyArray2<'py, f64>,
    n: usize,
    out_u: Option<PyReadwriteArray2<'py, f64>>,
    out_d: Option<PyReadwriteArray1<'py, f64>>,
    out_v: Option<PyReadwriteArray2<'py, f64>>,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    bool,
    usize,
)> {
    let py = mat.py();
    let view = mat.as_array();
    let res =
        py.detach(|| compute(&view, n, &Options::default()).map_err(PyValueError::new_err))?;
    Ok((
        output(py, res.U, out_u, "out_u")?,
        output(py, res.D, out_d, "out_d")?,
        output(py, res.V, out_v, "out_v")?,
        res.metrics.converged,
        res.metrics.iterations,
    ))
}

/// Principal components analysis using the IRLBA algorithm.
///
/// Parameters
/// ----------
/// mat
///     Matrix with observations as rows and features as columns.
/// n
///     Number of principal components to compute.
/// center
///     Whether to center each column.
/// scale
///     Whether to scale each column to unit variance.
///
/// Returns
/// -------
/// scores
///     Principal component scores (observations × components).
/// rotation
///     Rotation matrix (features × components).
/// variances
///     Variance explained by each component.
/// converged
///     Whether the algorithm converged.
/// restarts
///     Number of restarts performed.
#[allow(clippy::type_complexity)]
#[pyfunction]
#[pyo3(signature = (mat, n, *, center=true, scale=false))]
fn pca<'py>(
    mat: PyReadonlyArray2<'py, f64>,
    n: usize,
    center: bool,
    scale: bool,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    bool,
    usize,
)> {
    let py = mat.py();
    let view = mat.as_array();
    let res = py.detach(|| {
        crate::pca::pca(view, center, scale, n, &Options::default()).map_err(PyValueError::new_err)
    })?;
    Ok((
        res.scores.into_pyarray(py),
        res.rotation.into_pyarray(py),
        res.variances.into_pyarray(py),
        res.metrics.converged,
        res.metrics.iterations,
    ))
}

/// Copy `arr` into `out` if given, otherwise hand `arr` over to Python.
fn output<'py, D: Dimension>(
    py: Python<'py>,
    arr: Array<f64, D>,
    out: Option<PyReadwriteArray<'py, f64, D>>,
    name: &str,
) -> PyResult<Bound<'py, PyArray<f64, D>>> {
    let Some(mut out) = out else {
        return Ok(arr.into_pyarray(py));
    };
    let mut view = out.as_array_mut();
    if view.shape() != arr.shape() {
        return Err(PyValueError::new_err(format!(
            "{name} has shape {:?}, expected {:?}",
            view.shape(),
            arr.shape()
        )));
    }
    view.assign(&arr);
    Ok((**out).clone())
}

/// IRLBA for approximate SVD.
#[pymodule(name = "irlba")]
mod pymodule {
    #[pymodule_export]
    use super::{pca, svds};
}
