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
    // param buffer in which to optionally store the realized matrix (optionally)
    // returns reference to a realized matrix.

    fn realize<'a>(&'a mut self, buffer: &'a mut Array2<f64>) -> ArrayView2<'a, f64>;

    // Unlike `realize()`, this is guaranteed to contain the contents of the realized matrix.

    fn realize_copy(&mut self, buffer: &mut Array2<f64>) {
        let out = self.realize(buffer).to_owned();
        *buffer = out;
    }

}

// Defines an time interface for a matrix input to IRLBA, supporting matrix-vector 
// multiplication and realization into an `EigenMatrix_`.
pub trait Matrix {
    // returns number of rows in the matrix.
    fn rows(&self) -> usize;

    // reutrn number of columns in the matrix.
    fn cols(&self) -> usize;

    // return pointer to a new workspace for matrix multiplication.
    // The lifetime of this object should not exceed that of its parent `Matrix`.
    fn new_workspace(&self) -> Box<dyn Workspace + '_>;

    // return pointer to a new workspace for adjoint matrix multiplication.
    // The lifetime of this object should not exceed that of its parent `Matrix`.
    fn new_adjoint_workspace(&self) -> Box<dyn AdjointWorkspace + '_>;

    // return pointer to a new workspace for matrix realization.
    // The lifetime of this object should not exceed that of its parent `Matrix`.
    fn new_realize_workspace(&self) -> Box<dyn RealizeWorkspace + '_>;

    // returns a new workspace for matrix multiplication.
    // The lifetime of this object should not exceed that of its parent `Matrix`.
    //
    // Implementations may override this method.
    // If no override is provided, `new_workspace()` is called instead.
    fn new_known_workspace(&self) -> Box<dyn Workspace + '_> {
        self.new_workspace()
    }

    // returns a new workspace for adjoint matrix multiplication.
    // The lifetime of this object should not exceed that of its parent `Matrix`.
    fn new_known_adjoint_workspace(&self) -> Box<dyn AdjointWorkspace + '_> {
        self.new_adjoint_workspace()
    }

    // return a new workspace for matrix realization.
    //  The lifetime of this object should not exceed that of its parent `Matrix`.
    fn new_known_realize_workspace(&self) -> Box<dyn RealizeWorkspace + '_> {
        self.new_realize_workspace()
    }

}