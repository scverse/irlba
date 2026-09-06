use numpy::{
    PyArray1, PyArray2, PyReadonlyArray2, PyReadwriteArray1, PyReadwriteArray2,
    PyUntypedArrayMethods as _,
};
use pyo3::prelude::*;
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
    let mut u = Out::new(out_u, (m, n))?;
    let mut d = Out::new(out_d, n)?;
    let mut v = Out::new(out_v, (k, n))?;

    let (converged, multiplications, iterations) = todo!();

    Ok(Metrics::new(
        u.into_pyarray(py).unbind(),
        d.into_pyarray(py).unbind(),
        v.into_pyarray(py).unbind(),
        converged,
        multiplications,
        iterations,
    ))
}

use numpy::{
    IntoPyArray, PyArray, PyReadwriteArray,
    ndarray::{Array, ArrayViewMut, Dimension, IntoDimension},
};
use pyo3::exceptions::PyValueError;

/// A Python-supplied `out=` array, or one we allocated because none was passed.
enum Out<'py, D: Dimension> {
    Borrowed(PyReadwriteArray<'py, f64, D>),
    Owned(Array<f64, D>),
}

impl<'py, D: Dimension> Out<'py, D> {
    fn new(
        out: Option<PyReadwriteArray<'py, f64, D>>,
        shape: impl IntoDimension<Dim = D>,
    ) -> PyResult<Self> {
        let dim = shape.into_dimension();
        Ok(match out {
            Some(a) if a.dims() != dim => {
                return Err(PyValueError::new_err(format!(
                    "expected shape {dim:?}, got {:?}",
                    a.dims()
                )));
            }
            Some(a) => Self::Borrowed(a),
            None => Self::Owned(Array::zeros(dim)),
        })
    }

    fn view_mut(&mut self) -> ArrayViewMut<'_, f64, D> {
        match self {
            Self::Borrowed(a) => a.as_array_mut(),
            Self::Owned(a) => a.view_mut(),
        }
    }

    /// Hand back the *same* object Python passed in, or wrap the fresh allocation.
    fn into_pyarray(self, py: Python<'py>) -> Bound<'py, PyArray<f64, D>> {
        match self {
            Self::Borrowed(a) => (*a).clone(),
            Self::Owned(a) => a.into_pyarray(py),
        }
    }
}

/// IRLBA for approximate SVD.
#[pymodule]
mod irlba {
    #[pymodule_export]
    use super::{Metrics, svd};
}

define_stub_info_gatherer!(stub_info);
