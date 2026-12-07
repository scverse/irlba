//! Options for IRLBA.
use ndarray::Array1;
use rand_core::RngCore;

/// Options for running IRLBA in compute and pca.
#[derive(Debug, Clone)]
pub struct Options<R: RngCore> {
    /// Tolerance for defining invariant subspaces.
    /// This is used as the lower bound for the L2 norm for the subspace vectors;
    /// below this bound, vectors are treated as all-zero and are instead filled with random draws from a normal distribution.
    ///
    /// Any user-provided value should be non-negative.
    /// If unset, this defaults to the machine epsilon to the power of 0.8.
    pub invariant_subspace_tolerance: Option<f64>,

    /// Tolerance for algorithm convergence, based on the approximation error of each singular triplet.
    /// (See Equation 2.13 of Baglama and Reichel.)
    /// Lower values improve the accuracy of the decomposition.
    ///
    /// Any user-provided value should be non-negative.
    pub convergence_tolerance: f64,

    /// Tolerance for algorithm convergence, based on the relative differences between singular values across iterations.
    /// Lower values improve the accuracy of the decomposition.
    ///
    /// Any user-provided value should be non-negative.
    /// If unset, the value in `Options::convergence_tolerance` is used.
    pub singular_value_ratio_tolerance: Option<f64>,

    /// Number of extra dimensions to define the working subspace.
    /// Larger values can speed up convergence at the cost of increased memory usage.
    /// If unset, it defaults to the larger of 7 (the original default from the R package)
    /// and the requested number of singular triplets (for `compute()`) or principal components (for `pca()`).
    pub extra_work: Option<usize>,

    /// Maximum number of restart iterations.
    /// Larger values improve the chance of convergence.
    pub max_iterations: usize,

    /// Whether to perform an exact SVD if the matrix is too small (fewer than 6 elements in any dimension).
    /// This is more efficient and avoids inaccuracies from an insufficient workspace.
    pub exact_for_small_matrix: bool,

    /// Whether to perform an exact SVD if the requested number of singular values is too large (greater than or equal to half the smaller matrix dimension).
    /// This is more efficient and avoids inaccuracies from an insufficient workspace.
    pub exact_for_large_number: bool,

    /// Whether to automatically cap the requested number of singular values to the smaller dimension of the input matrix.
    /// If false, an error is thrown instead.
    pub cap_number: bool,

    /// Seed for the creation of random vectors, primarily during initialization of the IRLBA algorithm.
    pub rng: R,

    /// Pointer to the initial values of the first right singular vector.
    /// This should have length equal to the number of columns of the input `matrix` in `compute()` or `pca()`.
    pub initial: Option<Array1<f64>>,
}

impl<R: RngCore> Options<R> {
    pub fn with_rng(rng: R) -> Options<R> {
        Self {
            invariant_subspace_tolerance: None,
            convergence_tolerance: 1e-5,
            singular_value_ratio_tolerance: None,
            extra_work: None,
            max_iterations: 1000,
            exact_for_small_matrix: true,
            exact_for_large_number: true,
            cap_number: false,
            rng,
            initial: None,
        }
    }
}

pub fn choose_invariant_tolerance<R: RngCore>(options: &Options<R>) -> f64 {
    match options.invariant_subspace_tolerance {
        Some(tol) if tol >= 0.0 => tol,
        _ => f64::EPSILON.powf(0.8),
    }
}

pub fn choose_singular_value_tolerance<R: RngCore>(options: &Options<R>) -> f64 {
    match options.singular_value_ratio_tolerance {
        Some(svtol) if svtol >= 0.0 => svtol,
        _ => options.convergence_tolerance,
    }
}
