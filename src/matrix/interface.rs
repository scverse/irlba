//! Port of `include/irlba/Matrix/interface.hpp` from libscran/irlba.
//! Here the vectors are always `Array1<f64>` and the matrices `Array2<f64>`.

use ndarray::{Array1, Array2, ArrayView2};

pub trait Workspace {
    // * `right` - The right-hand side of the matrix product.
    // * `output` - The output vector to store the matrix product.
    fn multiply(&mut self, right: &Array1<f64>, output: &mut Array1<f64>);
}

pub trait AdjointWorkspace {
    // * `right` - The right-hand side of the matrix product.
    // * `output` - The output vector to store the matrix product.
    fn multiply(&mut self, right: &Array1<f64>, output: &mut Array1<f64>);
}

pub trait RealizeWorkspace {
    // param buffer in which to optionally store the realized matrix
    // returns reference to a realized matrix.

    fn realize<'a>(&'a mut self, buffer: &'a mut Array2<f64>) -> ArrayView2<'a, f64>;

    fn realize_copy(&mut self, buffer: &mut Array2<f64>) {
        let out = self.realize(buffer).to_owned();
        *buffer = out;
    }
}

// Defines an interface for a matrix input to IRLBA, supporting matrix-vector
// multiplication and realization into an Array2<f64>
pub trait Matrix {
    // returns number of rows in the matrix.
    fn rows(&self) -> usize;

    // returns number of columns in the matrix.
    fn cols(&self) -> usize;

    fn new_workspace(&self) -> impl Workspace;

    fn new_adjoint_workspace(&self) -> impl AdjointWorkspace;

    fn new_realize_workspace(&self) -> impl RealizeWorkspace;
}
