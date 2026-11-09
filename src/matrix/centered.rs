//! Port of `include/irlba/Matrix/centered.hpp` from libscran/irlba.

use ndarray::{Array1, Array2, ArrayView2};

use super::interface::{AdjointWorkspace, Matrix, RealizeWorkspace, Workspace};

struct CenteredWorkspace<'a> {
    my_work: Box<dyn Workspace + 'a>,
    my_center: &'a Array1<f64>,
}

impl<'a> CenteredWorkspace<'a> {
    fn new(matrix: &'a dyn Matrix, center: &'a Array1<f64>) -> Self {
        Self {
            my_work: matrix.new_known_workspace(),
            my_center: center,
        }
    }
}

impl Workspace for CenteredWorkspace<'_> {
    fn multiply(&mut self, right: &Array1<f64>, out: &mut Array1<f64>) {
        self.my_work.multiply(right, out);
        let beta = right.dot(self.my_center);
        for o in out.iter_mut() {
            *o -= beta;
        }
    }
}

struct CenteredAdjointWorkspace<'a> {
    my_work: Box<dyn AdjointWorkspace + 'a>,
    my_center: &'a Array1<f64>,
}

impl<'a> CenteredAdjointWorkspace<'a> {
    fn new(matrix: &'a dyn Matrix, center: &'a Array1<f64>) -> Self {
        Self {
            my_work: matrix.new_known_adjoint_workspace(),
            my_center: center,
        }
    }
}

impl AdjointWorkspace for CenteredAdjointWorkspace<'_> {
    fn multiply(&mut self, right: &Array1<f64>, out: &mut Array1<f64>) {
        self.my_work.multiply(right, out);
        let beta = right.sum();
        out.scaled_add(-beta, self.my_center);
    }
}

struct CenteredRealizeWorkspace<'a> {
    my_work: Box<dyn RealizeWorkspace + 'a>,
    my_center: &'a Array1<f64>,
}

impl<'a> CenteredRealizeWorkspace<'a> {
    fn new(matrix: &'a dyn Matrix, center: &'a Array1<f64>) -> Self {
        Self {
            my_work: matrix.new_known_realize_workspace(),
            my_center: center,
        }
    }
}

impl RealizeWorkspace for CenteredRealizeWorkspace<'_> {
    fn realize<'a>(&'a mut self, buffer: &'a mut Array2<f64>) -> ArrayView2<'a, f64> {
        self.my_work.realize_copy(buffer);
        *buffer -= self.my_center;
        buffer.view()
    }
}

// Deferred centering of a matrix.
// This class computes the matrix-vector product after centering all columns in the matrix,
// i.e., subtracting the mean of each column from the values of that column.
// Naively doing such an operation would involve loss of sparsity, which we
// avoid by deferring the subtraction into the subspace defined by `right`.
pub struct CenteredMatrix<'a> {
    my_matrix: &'a dyn Matrix,
    my_center: &'a Array1<f64>,
}

impl<'a> CenteredMatrix<'a> {
    pub fn new(matrix: &'a dyn Matrix, center: &'a Array1<f64>) -> Self {
        Self {
            my_matrix: matrix,
            my_center: center,
        }
    }
}

impl Matrix for CenteredMatrix<'_> {
    fn rows(&self) -> usize {
        self.my_matrix.cols()
    }

    fn cols(&self) -> usize {
        self.my_matrix.cols()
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

    // Overrides `Matrix::new_workspace()`
    fn new_known_workspace(&self) -> Box<dyn Workspace + '_> {
        Box::new(CenteredWorkspace::new(self.my_matrix, self.my_center))
    }

    // Overrides `Matrix::new_adjoint_workspace()`
    fn new_known_adjoint_workspace(&self) -> Box<dyn AdjointWorkspace + '_> {
        Box::new(CenteredAdjointWorkspace::new(
            self.my_matrix,
            self.my_center,
        ))
    }

    // Overrides `Matrix::new_realize_workspace()`
    fn new_known_realize_workspace(&self) -> Box<dyn RealizeWorkspace + '_> {
        Box::new(CenteredRealizeWorkspace::new(
            self.my_matrix,
            self.my_center,
        ))
    }
}
