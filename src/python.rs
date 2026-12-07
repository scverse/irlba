use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadwriteArray1, PyReadwriteArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::Options;
use crate::compute::compute;

mod convert;
use convert::{Input, output, with_matrix};

/// Compute SVDs of a matrix using the IRLBA algorithm.
///
/// Parameters
/// ----------
/// mat
///     Matrix to be decomposed: a dense array, or a sparse matrix from :mod:`scipy.sparse` or `sparse`.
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
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (mat, n, out_u=None, out_d=None, out_v=None))]
fn svds<'py>(
    py: Python<'py>,
    #[cfg_attr(feature = "stub-gen", gen_stub(override_type(
        type_repr = "numpy.typing.NDArray[numpy.float64] | scipy.sparse.sparray | scipy.sparse.spmatrix | sparse.COO | sparse.GCXS",
        imports = ("numpy", "numpy.typing", "scipy.sparse", "sparse")
    )))]
    mat: &Bound<'py, PyAny>,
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
    let input = Input::new(mat)?;
    let res = with_matrix!(input, |m| compute(m, n, &Options::default())
        .map_err(PyValueError::new_err))?;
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
///     Matrix with observations as rows and features as columns:
///     a dense array, or a sparse matrix from :mod:`scipy.sparse` or `sparse`.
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
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (mat, n, *, center=true, scale=false))]
fn pca<'py>(
    py: Python<'py>,
    #[cfg_attr(feature = "stub-gen", gen_stub(override_type(
        type_repr = "numpy.typing.NDArray[numpy.float64] | scipy.sparse.sparray | scipy.sparse.spmatrix | sparse.COO | sparse.GCXS",
        imports = ("numpy", "numpy.typing", "scipy.sparse", "sparse")
    )))]
    mat: &Bound<'py, PyAny>,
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
    let input = Input::new(mat)?;
    let res = with_matrix!(input, |m| crate::pca::pca(
        m,
        center,
        scale,
        n,
        &Options::default()
    )
    .map_err(PyValueError::new_err))?;
    Ok((
        res.scores.into_pyarray(py),
        res.rotation.into_pyarray(py),
        res.variances.into_pyarray(py),
        res.metrics.converged,
        res.metrics.iterations,
    ))
}

/// IRLBA for approximate SVD.
#[pymodule(name = "irlba")]
mod pymodule {
    #[pymodule_export]
    use super::{pca, svds};
}

#[cfg(feature = "stub-gen")]
pyo3_stub_gen::define_stub_info_gatherer!(stub_info);
