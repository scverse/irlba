//! Port of `include/irlba/Matrix/scaled.hpp` from libscran/irlba.

use ndarray::{Array1, Array2, ArrayView2, Axis};

use super::interface::{AdjointWorkspace, Matrix, RealizeWorkspace, Workspace};

struct ScaledWorkspace<'a> {
    my_work: Box<dyn Workspace + 'a>,
    my_scale: &'a Array1<f64>,
    my_column: bool,
    my_divide: bool,

    my_buffer: Array1<f64>,
}

impl<'a> ScaledWorkspace<'a> {
    fn new(matrix: &'a dyn Matrix, scale: &'a Array1<f64>, column: bool, divide: bool) -> Self {
        Self {
            my_work: matrix.new_known_workspace(),
            my_scale: scale,
            my_column: column,
            my_divide: divide,
            my_buffer: Array1::zeros(0),
        }
    }
}

impl Workspace for ScaledWorkspace<'_> {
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

struct ScaledAdjointWorkspace<'a> {
    my_work: Box<dyn AdjointWorkspace + 'a>,
    my_scale: &'a Array1<f64>,
    my_column: bool,
    my_divide: bool,
    my_buffer: Array1<f64>,
}

impl<'a> ScaledAdjointWorkspace<'a> {
    fn new(matrix: &'a dyn Matrix, scale: &'a Array1<f64>, column: bool, divide: bool) -> Self {
        Self {
            my_work: matrix.new_known_adjoint_workspace(),
            my_scale: scale,
            my_column: column,
            my_divide: divide,
            my_buffer: Array1::zeros(0),
        }
    }
}

impl AdjointWorkspace for ScaledAdjointWorkspace<'_> {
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

struct ScaledRealizeWorkspace<'a> {
    my_work: Box<dyn RealizeWorkspace + 'a>,
    my_scale: &'a Array1<f64>,
    my_column: bool,
    my_divide: bool,
}

impl<'a> ScaledRealizeWorkspace<'a> {
    fn new(matrix: &'a dyn Matrix, scale: &'a Array1<f64>, column: bool, divide: bool) -> Self {
        Self {
            my_work: matrix.new_known_realize_workspace(),
            my_scale: scale,
            my_column: column,
            my_divide: divide,
        }
    }
}

impl RealizeWorkspace for ScaledRealizeWorkspace<'_> {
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
pub struct ScaledMatrix<'a> {
    my_matrix: &'a dyn Matrix,
    my_scale: &'a Array1<f64>,
    my_column: bool,
    my_divide: bool,
}

impl<'a> ScaledMatrix<'a> {
    // * `matrix` - Reference to a matrix to be column-scaled (if `column = true`) or row-scaled (otherwise).
    //   This can be any type that implements [`Matrix`].
    // * `scale` - Reference to a vector of length equal to the number of columns (if `column = true`) or rows (otherwise) of `matrix`,
    //   containing the scaling factor to divide (if `divide = true`) or multiply (otherwise) to each column/row.
    // * `column` - Whether to multiply/divide each column of `matrix` by the corresponding factor in `scale`.
    //   If `false`, each row of `matrix` is scaled instead.
    // * `divide` - Whether to divide by the supplied scaling factors.
    //   If `false`, multiplication is performed instead.
    pub fn new(matrix: &'a dyn Matrix, scale: &'a Array1<f64>, column: bool, divide: bool) -> Self {
        Self {
            my_matrix: matrix,
            my_scale: scale,
            my_column: column,
            my_divide: divide,
        }
    }
}

impl Matrix for ScaledMatrix<'_> {
    fn rows(&self) -> usize {
        self.my_matrix.rows()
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

    // Overrides `Matrix::new_workspace()`.
    fn new_known_workspace(&self) -> Box<dyn Workspace + '_> {
        Box::new(ScaledWorkspace::new(
            self.my_matrix,
            self.my_scale,
            self.my_column,
            self.my_divide,
        ))
    }

    // Overrides `Matrix::new_adjoint_workspace()`
    fn new_known_adjoint_workspace(&self) -> Box<dyn AdjointWorkspace + '_> {
        Box::new(ScaledAdjointWorkspace::new(
            self.my_matrix,
            self.my_scale,
            self.my_column,
            self.my_divide,
        ))
    }

    // Overrides `Matrix::new_realize_workspace()`
    fn new_known_realize_workspace(&self) -> Box<dyn RealizeWorkspace + '_> {
        Box::new(ScaledRealizeWorkspace::new(
            self.my_matrix,
            self.my_scale,
            self.my_column,
            self.my_divide,
        ))
    }
}
