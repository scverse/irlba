//! Port of `include/irlba/Matrix/centered.hpp` from libscran/irlba.

use ndarray::{Array1, Array2, ArrayView2};

use super::interface::{Matrix, RealizeWorkspace, Workspace};

pub struct CenteredWorkspace<'a, W: Workspace> {
    my_work: W,
    my_center: &'a Array1<f64>,
}

impl<'a, W: Workspace> CenteredWorkspace<'a, W> {
    fn new(work: W, center: &'a Array1<f64>) -> Self {
        Self {
            my_work: work,
            my_center: center,
        }
    }
}

impl<W: Workspace> Workspace for CenteredWorkspace<'_, W> {
    fn multiply(&mut self, right: &Array1<f64>, out: &mut Array1<f64>) {
        self.my_work.multiply(right, out);
        let beta = right.dot(self.my_center);
        for o in out.iter_mut() {
            *o -= beta;
        }
    }
}

pub struct CenteredAdjointWorkspace<'a, W: Workspace> {
    my_work: W,
    my_center: &'a Array1<f64>,
}

impl<'a, W: Workspace> CenteredAdjointWorkspace<'a, W> {
    fn new(work: W, center: &'a Array1<f64>) -> Self {
        Self {
            my_work: work,
            my_center: center,
        }
    }
}

impl<W: Workspace> Workspace for CenteredAdjointWorkspace<'_, W> {
    fn multiply(&mut self, right: &Array1<f64>, out: &mut Array1<f64>) {
        self.my_work.multiply(right, out);
        let beta = right.sum();
        out.scaled_add(-beta, self.my_center);
    }
}

pub struct CenteredRealizeWorkspace<'a, W: RealizeWorkspace> {
    my_work: W,
    my_center: &'a Array1<f64>,
}

impl<'a, W: RealizeWorkspace> CenteredRealizeWorkspace<'a, W> {
    fn new(work: W, center: &'a Array1<f64>) -> Self {
        Self {
            my_work: work,
            my_center: center,
        }
    }
}

impl<W: RealizeWorkspace> RealizeWorkspace for CenteredRealizeWorkspace<'_, W> {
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
pub struct CenteredMatrix<'a, M> {
    my_matrix: &'a M,
    my_center: &'a Array1<f64>,
}

impl<'a, M: Matrix> CenteredMatrix<'a, M> {
    pub fn new(matrix: &'a M, center: &'a Array1<f64>) -> Self {
        Self {
            my_matrix: matrix,
            my_center: center,
        }
    }
}

impl<M: Matrix> Matrix for CenteredMatrix<'_, M> {
    type Work<'a>
        = CenteredWorkspace<'a, M::Work<'a>>
    where
        Self: 'a;
    type AdjointWork<'a>
        = CenteredAdjointWorkspace<'a, M::AdjointWork<'a>>
    where
        Self: 'a;
    type RealizeWork<'a>
        = CenteredRealizeWorkspace<'a, M::RealizeWork<'a>>
    where
        Self: 'a;

    fn rows(&self) -> usize {
        self.my_matrix.rows()
    }

    fn cols(&self) -> usize {
        self.my_matrix.cols()
    }

    fn new_workspace(&self) -> Self::Work<'_> {
        CenteredWorkspace::new(self.my_matrix.new_workspace(), self.my_center)
    }

    fn new_adjoint_workspace(&self) -> Self::AdjointWork<'_> {
        CenteredAdjointWorkspace::new(self.my_matrix.new_adjoint_workspace(), self.my_center)
    }

    fn new_realize_workspace(&self) -> Self::RealizeWork<'_> {
        CenteredRealizeWorkspace::new(self.my_matrix.new_realize_workspace(), self.my_center)
    }
}
