//! Conversion between Python objects and the Rust types the algorithms work on.

use ndarray::{Array, Dimension};
use numpy::random::{BitGenerator, PyBitGenerator, PyBitGeneratorMethods};
use numpy::{IntoPyArray, PyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(super) struct NumpyRng(pub BitGenerator);

impl<'a, 'py> FromPyObject<'a, 'py> for NumpyRng {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        let py = obj.py();
        static GEN_CLS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
        let gen_cls = GEN_CLS
            .import(py, "numpy.random", "Generator")
            .expect("Failed to get Generator type object");
        static BIT_GEN_CLS: PyOnceLock<Py<PyType>> = PyOnceLock::new();
        let bit_gen_cls = BIT_GEN_CLS
            .import(py, "numpy.random", "BitGenerator")
            .expect("Failed to get BitGenerator type object");

        let pbg: Bound<PyBitGenerator> = if obj.is_instance(gen_cls)? {
            obj.getattr("bit_generator")?.cast_into()?
        } else if obj.is_instance(bit_gen_cls)? {
            obj.to_owned().cast_into()?
        } else {
            // from seed
            bit_gen_cls.call1((obj,))?.cast_into()?
        };

        Ok(NumpyRng(pbg.spawn_one()?))
    }
}

/// The Python type of what [`Input::new`] accepts.
#[cfg(feature = "stub-gen")]
impl pyo3_stub_gen::PyStubType for NumpyRng {
    fn type_output() -> pyo3_stub_gen::TypeInfo {
        pyo3_stub_gen::TypeInfo {
            name: "numpy.random.Generator | numpy.random.BitGenerator | int | numpy.integer | collections.abc.Sequence[int] | numpy.random.SeedSequence".into(),
            source_module: None,
            import: ["numpy", "numpy.random", "collections.abc"].map(Into::into).into(),
            type_refs: Default::default(),
        }
    }
}

/// A dense array, or a CSR/CSC matrix with its buffers converted to the types Rust needs.
pub(super) enum Input<'py> {
    Dense(PyReadonlyArray2<'py, f64>),
    Sparse {
        shape: (usize, usize),
        data: PyReadonlyArray1<'py, f64>,
        indices: PyReadonlyArray1<'py, i32>,
        indptr: PyReadonlyArray1<'py, usize>,
        column_major: bool,
    },
}

impl<'py> Input<'py> {
    /// Accept a 2D float64 array, a scipy.sparse matrix/array, or a 2D pydata sparse array.
    fn new(mat: &Bound<'py, PyAny>) -> PyResult<Self> {
        let dense_err = match mat.extract::<PyReadonlyArray2<f64>>() {
            Ok(arr) => return Ok(Self::Dense(arr)),
            Err(e) => e,
        };
        let mut mat = mat.clone();
        let format = mat.getattr("format").and_then(|f| f.extract::<String>());
        if !matches!(format.as_deref(), Ok("csr" | "csc" | "gcxs")) {
            if !mat.hasattr("tocsr")? {
                return Err(dense_err);
            }
            // other scipy.sparse formats (incl. BSR, which has `indptr`) and pydata’s COO become scipy CSR
            mat = mat.call_method0("tocsr")?;
        }
        let column_major = if let Ok(axes) = mat.getattr("compressed_axes") {
            // pydata’s GCXS (incl. CSR/CSC)
            axes.extract::<(usize,)>()? == (1,)
        } else {
            // scipy.sparse: duplicate entries would break the column statistics in `pca`
            if !mat.getattr("has_canonical_format")?.is_truthy()? {
                mat = mat.call_method0("copy")?;
                mat.call_method0("sum_duplicates")?;
            }
            mat.getattr("format")?.extract::<String>()? == "csc"
        };
        let shape: (usize, usize) = mat.getattr("shape")?.extract()?;
        let secondary = if column_major { shape.0 } else { shape.1 };
        if i32::try_from(secondary).is_err() {
            return Err(PyValueError::new_err(format!(
                "sparse matrix with shape {shape:?} has too many {} for 32 bit indices",
                if column_major { "rows" } else { "columns" },
            )));
        }
        let np = mat.py().import("numpy")?;
        let buf = |name: &str, dtype: &str| {
            np.call_method1("ascontiguousarray", (mat.getattr(name)?, dtype))
        };
        Ok(Self::Sparse {
            shape,
            data: buf("data", "float64")?.extract()?,
            indices: buf("indices", "int32")?.extract()?,
            indptr: buf("indptr", "uintp")?.extract()?,
            column_major,
        })
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Input<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        Self::new(&obj)
    }
}

// The Python type of what [`Input::new`] accepts (stub-only, `irlba.Input` doesn’t exist at runtime).
#[cfg(feature = "stub-gen")]
pyo3_stub_gen::derive::gen_type_alias_from_python!(
    "irlba",
    r#"
    import numpy
    import numpy.typing
    import scipy.sparse
    import sparse
    from typing import TypeAlias

    Input: TypeAlias = numpy.typing.NDArray[numpy.float64] | scipy.sparse.sparray | scipy.sparse.spmatrix | sparse.COO | sparse.GCXS
    """A dense array, or a sparse matrix from :mod:`scipy.sparse` or `sparse`."""
    "#
);

#[cfg(feature = "stub-gen")]
impl pyo3_stub_gen::PyStubType for Input<'_> {
    fn type_output() -> pyo3_stub_gen::TypeInfo {
        pyo3_stub_gen::TypeInfo::locally_defined("Input", "irlba".into())
    }
}

/// Run `$body` with `$m` bound to a reference to the matrix in `$input`, without holding the GIL.
macro_rules! with_matrix {
    ($input:expr, |$m:ident| $body:expr) => {
        match &$input {
            $crate::python::convert::Input::Dense(arr) => {
                let $m = &arr.as_array();
                arr.py().detach(|| $body)
            }
            $crate::python::convert::Input::Sparse {
                shape,
                data,
                indices,
                indptr,
                column_major,
            } => {
                let $m = &$crate::matrix::sparse::ParallelSparseMatrix::new(
                    shape.0,
                    shape.1,
                    data.as_slice()?,
                    indices.as_slice()?,
                    indptr.as_slice()?,
                    *column_major,
                    rayon::current_num_threads() as i32,
                );
                data.py().detach(|| $body)
            }
        }
    };
}
use pyo3::sync::PyOnceLock;
use pyo3::types::PyType;
pub(super) use with_matrix;

/// Copy `arr` into `out` if given, otherwise hand `arr` over to Python.
pub(super) fn output<'py, D: Dimension>(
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
