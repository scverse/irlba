//! Port of `include/irlba/Matrix/simple.hpp` from libscran/irlba.

use ndarray::linalg::general_mat_vec_mul;
use ndarray::{Array1, Array2, ArrayView2};

use super::interface::{AdjointWorkspace, Matrix, RealizeWorkspace, Workspace};

struct SimpleWorkspace<'a> {
    my_matrix: ArrayView2<'a, f64>,
}

impl<'a> SimpleWorkspace<'a> {
    fn new(matrix: ArrayView2<'a, f64>) -> Self {
        Self { my_matrix: matrix }
    }
}

impl Workspace for SimpleWorkspace<'_> {
    fn multiply(&mut self, right: &Array1<f64>, output: &mut Array1<f64>) {
        general_mat_vec_mul(1.0, &self.my_matrix, right, 0.0, output);
    }
}

struct SimpleAdjointWorkspace<'a> {
    my_matrix: ArrayView2<'a, f64>,
}

impl<'a> SimpleAdjointWorkspace<'a> {
    fn new(matrix: ArrayView2<'a, f64>) -> Self {
        Self { my_matrix: matrix }
    }
}

impl AdjointWorkspace for SimpleAdjointWorkspace<'_> {
    fn multiply(&mut self, right: &Array1<f64>, output: &mut Array1<f64>) {
        general_mat_vec_mul(1.0, &self.my_matrix.t(), right, 0.0, output);
    }
}

struct SimpleRealizeWorkspace<'a> {
    my_matrix: ArrayView2<'a, f64>,
}

impl<'a> SimpleRealizeWorkspace<'a> {
    fn new(matrix: ArrayView2<'a, f64>) -> Self {
        Self { my_matrix: matrix }
    }
}

impl RealizeWorkspace for SimpleRealizeWorkspace<'_> {
    fn realize<'a>(&'a mut self, _buffer: &'a mut Array2<f64>) -> ArrayView2<'a, f64> {
        // C++: `if constexpr(is_same) { return my_matrix; }`.
        // Here the matrix is always a dense f64 matrix, so it is always "the same" and never copied.
        self.my_matrix
    }
}

// A `Matrix`-compatible wrapper around a "simple" matrix.
// Here, a simple matrix is a dense `f64` matrix, held as an `ArrayView2`.
// This can be a view of an `Array2<f64>` (via `.view()`) or of a numpy array's memory,
pub struct SimpleMatrix<'a> {
    my_matrix: ArrayView2<'a, f64>,
}

impl<'a> SimpleMatrix<'a> {
    // * `matrix` - View of a simple matrix.
    pub fn new(matrix: ArrayView2<'a, f64>) -> Self {
        Self { my_matrix: matrix }
    }
}

impl Matrix for SimpleMatrix<'_> {
    fn rows(&self) -> usize {
        self.my_matrix.nrows()
    }

    fn cols(&self) -> usize {
        self.my_matrix.ncols()
    }

    fn new_workspace(&self) -> Box<dyn Workspace + '_> {
        self.new_known_workspace()
    }

    fn new_adjoint_workspace(&self) -> Box<dyn AdjointWorkspace + '_> {
        self.new_known_adjoint_workspace()
    }

    fn new_realize_workspace(&self) -> Box<dyn RealizeWorkspace + '_> {
        self.new_known_realize_workspace()
    }

    // Overrides `Matrix::new_known_workspace()`.
    fn new_known_workspace(&self) -> Box<dyn Workspace + '_> {
        Box::new(SimpleWorkspace::new(self.my_matrix))
    }

    // Overrides `Matrix::new_known_adjoint_workspace()`.
    fn new_known_adjoint_workspace(&self) -> Box<dyn AdjointWorkspace + '_> {
        Box::new(SimpleAdjointWorkspace::new(self.my_matrix))
    }

    // Overrides `Matrix::new_known_realize_workspace()`.
    fn new_known_realize_workspace(&self) -> Box<dyn RealizeWorkspace + '_> {
        Box::new(SimpleRealizeWorkspace::new(self.my_matrix))
    }
}
