//! Port of `include/irlba/Matrix/simple.hpp` from libscran/irlba.

use ndarray::linalg::general_mat_vec_mul;
use ndarray::{Array1, Array2, ArrayView2};

use super::interface::{Matrix, RealizeWorkspace, Workspace};

impl Workspace for ArrayView2<'_, f64> {
    fn multiply(&mut self, right: &Array1<f64>, output: &mut Array1<f64>) {
        general_mat_vec_mul(1.0, self, right, 0.0, output);
    }
}

impl RealizeWorkspace for ArrayView2<'_, f64> {
    fn realize<'a>(&'a mut self, _buffer: &'a mut Array2<f64>) -> ArrayView2<'a, f64> {
        // C++: `if constexpr(is_same) { return my_matrix; }`.
        // Here the matrix is always a dense f64 matrix, so it is always "the same" and never copied.
        self.view()
    }
}

impl Matrix for ArrayView2<'_, f64> {
    type Work<'a>
        = ArrayView2<'a, f64>
    where
        Self: 'a;
    type AdjointWork<'a>
        = ArrayView2<'a, f64>
    where
        Self: 'a;
    type RealizeWork<'a>
        = ArrayView2<'a, f64>
    where
        Self: 'a;

    fn rows(&self) -> usize {
        self.nrows()
    }

    fn cols(&self) -> usize {
        self.ncols()
    }

    fn new_workspace(&self) -> Self::Work<'_> {
        self.view()
    }

    fn new_adjoint_workspace(&self) -> Self::AdjointWork<'_> {
        self.t()
    }

    fn new_realize_workspace(&self) -> Self::RealizeWork<'_> {
        self.view()
    }
}
