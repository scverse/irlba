//! Port of `include/irlba/Matrix/interface.hpp` from libscran/irlba.
//! Here the vectors are always `Array1<f64>` and the matrices `Array2<f64>`.

use ndarray::{Array1, Array2, ArrayView2};

/// Computes `output = A · right` for some matrix `A`, reusing any scratch space between calls.
/// (The C++ `AdjointWorkspace` is a `Workspace` whose `A` is the transpose, see [`Matrix::AdjointWork`].)
pub trait Workspace {
    fn multiply(&mut self, right: &Array1<f64>, output: &mut Array1<f64>);
}

/// Turns a matrix into a dense `Array2`.
pub trait RealizeWorkspace {
    /// Returns a view of the realized matrix.
    /// `buffer` may be used as storage, but implementations that are already dense
    /// can return a view of their own data and leave `buffer` untouched.
    fn realize<'a>(&'a mut self, buffer: &'a mut Array2<f64>) -> ArrayView2<'a, f64>;

    /// Like [`realize()`](Self::realize), but `buffer` is guaranteed to contain the realized matrix.
    fn realize_copy(&mut self, buffer: &mut Array2<f64>) {
        let out = self.realize(buffer).to_owned();
        *buffer = out;
    }
}

/// A matrix input to IRLBA, supporting matrix-vector multiplication and realization into a dense matrix.
///
/// The workspace types are associated types, so wrappers like
/// [`CenteredMatrix`](super::centered::CenteredMatrix) are statically dispatched.
/// (The C++ `new_known_*()` methods exist for the same reason.)
pub trait Matrix {
    type Work<'a>: Workspace
    where
        Self: 'a;
    type AdjointWork<'a>: Workspace
    where
        Self: 'a;
    type RealizeWork<'a>: RealizeWorkspace
    where
        Self: 'a;

    fn rows(&self) -> usize;

    // returns number of columns in the matrix.
    fn cols(&self) -> usize;

    fn new_workspace(&self) -> Self::Work<'_>;
    fn new_adjoint_workspace(&self) -> Self::AdjointWork<'_>;
    fn new_realize_workspace(&self) -> Self::RealizeWork<'_>;
}
