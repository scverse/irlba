//! Options for IRLBA.

/// Defines [`Options`] with its `Default` and (with the `pyo3` feature) a Python class
/// whose keyword-only constructor has the same defaults, so each field is listed only once.
macro_rules! options {
    ($( $(#[$meta:meta])* $name:ident : $ty:ty = $default:tt ),* $(,)?) => {
        /// Options for running IRLBA in compute and pca.
        #[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyclass)]
        #[cfg_attr(feature = "pyo3", pyo3::pyclass(get_all, set_all, from_py_object))]
        #[derive(Debug, Clone)]
        pub struct Options { $( $(#[$meta])* pub $name: $ty, )* }

        impl Default for Options {
            fn default() -> Self { Self { $( $name: $default, )* } }
        }

        #[cfg(feature = "pyo3")]
        #[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pymethods)]
        #[pyo3::pymethods]
        impl Options {
            #[allow(clippy::too_many_arguments)]
            #[new]
            #[pyo3(signature = (*, $( $name = $default ),*))]
            fn new($( $name: $ty ),*) -> Self { Self { $( $name, )* } }
        }
    };
}

options! {
    /// Tolerance for defining invariant subspaces.
    /// This is used as the lower bound for the L2 norm for the subspace vectors;
    /// below this bound, vectors are treated as all-zero and are instead filled with random draws from a normal distribution.
    ///
    /// Any user-provided value should be non-negative.
    /// If unset, this defaults to the machine epsilon to the power of 0.8.
    invariant_subspace_tolerance: Option<f64> = None,

    /// Tolerance for algorithm convergence, based on the approximation error of each singular triplet.
    /// (See Equation 2.13 of Baglama and Reichel.)
    /// Lower values improve the accuracy of the decomposition.
    ///
    /// Any user-provided value should be non-negative.
    convergence_tolerance: f64 = 1e-5,

    /// Tolerance for algorithm convergence, based on the relative differences between singular values across iterations.
    /// Lower values improve the accuracy of the decomposition.
    ///
    /// Any user-provided value should be non-negative.
    /// If unset, the value in `convergence_tolerance` is used.
    singular_value_ratio_tolerance: Option<f64> = None,

    /// Number of extra dimensions to define the working subspace.
    /// Larger values can speed up convergence at the cost of increased memory usage.
    /// If unset, it defaults to the larger of 7 (the original default from the R package)
    /// and the requested number of singular triplets (for `compute()`) or principal components (for `pca()`).
    extra_work: Option<usize> = None,

    /// Maximum number of restart iterations.
    /// Larger values improve the chance of convergence.
    max_iterations: usize = 1000,

    /// Whether to perform an exact SVD if the matrix is too small (fewer than 6 elements in any dimension).
    /// This is more efficient and avoids inaccuracies from an insufficient workspace.
    exact_for_small_matrix: bool = true,

    /// Whether to perform an exact SVD if the requested number of singular values is too large (greater than or equal to half the smaller matrix dimension).
    /// This is more efficient and avoids inaccuracies from an insufficient workspace.
    exact_for_large_number: bool = true,

    /// Whether to automatically cap the requested number of singular values to the smaller dimension of the input matrix.
    /// If false, an error is thrown instead.
    cap_number: bool = false,
}

impl Options {
    pub fn invariant_tolerance(&self) -> f64 {
        match self.invariant_subspace_tolerance {
            Some(tol) if tol >= 0.0 => tol,
            _ => f64::EPSILON.powf(0.8),
        }
    }

    pub fn singular_value_tolerance(&self) -> f64 {
        match self.singular_value_ratio_tolerance {
            Some(svtol) if svtol >= 0.0 => svtol,
            _ => self.convergence_tolerance,
        }
    }
}
