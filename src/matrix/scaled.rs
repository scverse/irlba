//! Port of `include/irlba/Matrix/scaled.hpp` from libscran/irlba.

use ndarray::{Array1, Array2, ArrayView2, Axis};

use super::interface::{Matrix, RealizeWorkspace, Workspace};

pub struct ScaledWorkspace<'a, W: Workspace> {
    my_work: W,
    my_scale: &'a Array1<f64>,
    my_column: bool,
    my_divide: bool,

    my_buffer: Array1<f64>,
}

impl<'a, W: Workspace> ScaledWorkspace<'a, W> {
    fn new(work: W, scale: &'a Array1<f64>, column: bool, divide: bool) -> Self {
        Self {
            my_work: work,
            my_scale: scale,
            my_column: column,
            my_divide: divide,
            my_buffer: Array1::zeros(0),
        }
    }
}

impl<W: Workspace> Workspace for ScaledWorkspace<'_, W> {
    fn multiply(&mut self, right: &Array1<f64>, out: &mut Array1<f64>) {
        if self.my_column {
            if self.my_divide {
                self.my_buffer = right / self.my_scale;
            } else {
                self.my_buffer = right * self.my_scale;
            }
            self.my_work.multiply(&self.my_buffer, out);
        } else {
            self.my_work.multiply(right, out);
            if self.my_divide {
                *out /= self.my_scale;
            } else {
                *out *= self.my_scale;
            }
        }
    }
}

pub struct ScaledAdjointWorkspace<'a, W: Workspace> {
    my_work: W,
    my_scale: &'a Array1<f64>,
    my_column: bool,
    my_divide: bool,
    my_buffer: Array1<f64>,
}

impl<'a, W: Workspace> ScaledAdjointWorkspace<'a, W> {
    fn new(work: W, scale: &'a Array1<f64>, column: bool, divide: bool) -> Self {
        Self {
            my_work: work,
            my_scale: scale,
            my_column: column,
            my_divide: divide,
            my_buffer: Array1::zeros(0),
        }
    }
}

impl<W: Workspace> Workspace for ScaledAdjointWorkspace<'_, W> {
    fn multiply(&mut self, right: &Array1<f64>, out: &mut Array1<f64>) {
        if self.my_column {
            self.my_work.multiply(right, out);
            if self.my_divide {
                *out /= self.my_scale;
            } else {
                *out *= self.my_scale;
            }
        } else {
            if self.my_divide {
                self.my_buffer = right / self.my_scale;
            } else {
                self.my_buffer = right * self.my_scale;
            }
            self.my_work.multiply(&self.my_buffer, out);
        }
    }
}

pub struct ScaledRealizeWorkspace<'a, W: RealizeWorkspace> {
    my_work: W,
    my_scale: &'a Array1<f64>,
    my_column: bool,
    my_divide: bool,
}

impl<'a, W: RealizeWorkspace> ScaledRealizeWorkspace<'a, W> {
    fn new(work: W, scale: &'a Array1<f64>, column: bool, divide: bool) -> Self {
        Self {
            my_work: work,
            my_scale: scale,
            my_column: column,
            my_divide: divide,
        }
    }
}

impl<W: RealizeWorkspace> RealizeWorkspace for ScaledRealizeWorkspace<'_, W> {
    fn realize<'a>(&'a mut self, buffer: &'a mut Array2<f64>) -> ArrayView2<'a, f64> {
        self.my_work.realize_copy(buffer);

        if self.my_column {
            if self.my_divide {
                *buffer /= self.my_scale;
            } else {
                *buffer *= self.my_scale;
            }
        } else {
            if self.my_divide {
                *buffer /= &self.my_scale.view().insert_axis(Axis(1));
            } else {
                *buffer *= &self.my_scale.view().insert_axis(Axis(1));
            }
        }

        buffer.view()
    }
}

// Deferred scaling of a matrix.
// This class computes the matrix-vector product after scaling all rows or columns in the matrix,
// i.e., multiplying or dividing the values of each row/column by some arbitrary value.
// For example, we can use this to divide each column by the standard deviation to achieve
// unit variance in principal components analyses. Naively doing such an operation would
// involve a copy of the matrix, which we avoid by deferring the scaling into the subspace defined by `rhs`.
pub struct ScaledMatrix<'a, M> {
    my_matrix: &'a M,
    my_scale: &'a Array1<f64>,
    my_column: bool,
    my_divide: bool,
}

impl<'a, M: Matrix> ScaledMatrix<'a, M> {
    // * `matrix` - Reference to a matrix to be column-scaled (if `column = true`) or row-scaled (otherwise).
    //   This can be any type that implements [`Matrix`].
    // * `scale` - Reference to a vector of length equal to the number of columns (if `column = true`) or rows (otherwise) of `matrix`,
    //   containing the scaling factor to divide (if `divide = true`) or multiply (otherwise) to each column/row.
    // * `column` - Whether to multiply/divide each column of `matrix` by the corresponding factor in `scale`.
    //   If `false`, each row of `matrix` is scaled instead.
    // * `divide` - Whether to divide by the supplied scaling factors.
    //   If `false`, multiplication is performed instead.
    pub fn new(matrix: &'a M, scale: &'a Array1<f64>, column: bool, divide: bool) -> Self {
        Self {
            my_matrix: matrix,
            my_scale: scale,
            my_column: column,
            my_divide: divide,
        }
    }
}

impl<M: Matrix> Matrix for ScaledMatrix<'_, M> {
    type Work<'a>
        = ScaledWorkspace<'a, M::Work<'a>>
    where
        Self: 'a;
    type AdjointWork<'a>
        = ScaledAdjointWorkspace<'a, M::AdjointWork<'a>>
    where
        Self: 'a;
    type RealizeWork<'a>
        = ScaledRealizeWorkspace<'a, M::RealizeWork<'a>>
    where
        Self: 'a;

    fn rows(&self) -> usize {
        self.my_matrix.rows()
    }

    fn cols(&self) -> usize {
        self.my_matrix.cols()
    }

    fn new_workspace(&self) -> Self::Work<'_> {
        ScaledWorkspace::new(
            self.my_matrix.new_workspace(),
            self.my_scale,
            self.my_column,
            self.my_divide,
        )
    }

    fn new_adjoint_workspace(&self) -> Self::AdjointWork<'_> {
        ScaledAdjointWorkspace::new(
            self.my_matrix.new_adjoint_workspace(),
            self.my_scale,
            self.my_column,
            self.my_divide,
        )
    }

    fn new_realize_workspace(&self) -> Self::RealizeWork<'_> {
        ScaledRealizeWorkspace::new(
            self.my_matrix.new_realize_workspace(),
            self.my_scale,
            self.my_column,
            self.my_divide,
        )
    }
}
