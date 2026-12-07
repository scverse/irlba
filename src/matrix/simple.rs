//! Port of `include/irlba/Matrix/simple.hpp` from libscran/irlba.

use ndarray::linalg::general_mat_vec_mul;
use ndarray::{Array1, Array2, ArrayView2, Axis, Zip};

use super::interface::{Matrix, RealizeWorkspace, Workspace};
use crate::pca::ColumnStats;

/// `output = a · right`, reading `a` in memory order.
fn matvec(a: &ArrayView2<f64>, right: &Array1<f64>, output: &mut Array1<f64>) {
    if a.ncols() <= 1 || a.stride_of(Axis(1)) == 1 {
        // rows contiguous: one fast dot product per row
        general_mat_vec_mul(1.0, a, right, 0.0, output);
    } else {
        // ndarray would do a strided dot per row; accumulate contiguous columns instead
        output.fill(0.0);
        for (col, &r) in a.columns().into_iter().zip(right) {
            output.scaled_add(r, &col);
        }
    }
}

impl Workspace for ArrayView2<'_, f64> {
    fn multiply(&mut self, right: &Array1<f64>, output: &mut Array1<f64>) {
        matvec(self, right, output);
    }
}

impl RealizeWorkspace for ArrayView2<'_, f64> {
    fn realize<'a>(&'a mut self, _buffer: &'a mut Array2<f64>) -> ArrayView2<'a, f64> {
        // C++: `if constexpr(is_same) { return my_matrix; }`.
        // Here the matrix is always a dense f64 matrix, so it is always "the same" and never copied.
        self.view()
    }
}

impl ColumnStats for ArrayView2<'_, f64> {
    fn column_stats(&self, center: bool) -> (Array1<f64>, Array1<f64>) {
        let means = center
            .then(|| self.mean_axis(Axis(0)))
            .flatten()
            .unwrap_or_else(|| Array1::zeros(self.ncols()));
        let sum_sq = Zip::from(self.columns())
            .and(&means)
            .map_collect(|col, &m| col.fold(0.0, |acc, &x| acc + (x - m) * (x - m)));
        (means, sum_sq)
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
