//! Lanczos bidiagonalization

#![allow(non_snake_case)]

use crate::matrix::interface::{AdjointWorkspace, Workspace};
use crate::utils::fill_with_random_normals;
use ndarray::{Array1, Array2};
use rand_mt::Mt64;

pub fn orthogonalize_vector(mat: &Array2<f64>, vec: &mut Array1<f64>, ncols: usize) {
    // Original package uses classical Gram Schmidt but modified GS is actually faster when we
    // sum the timing across all orthogonalization steps in the Lanczos process.
    // Possibly because it allows us to modify 'vec' for each of mat's progressive column vectors,
    // rather than requiring a temporary space to store the projections from the original 'vec'.

    for c in 0..ncols {
        // All columns of 'mat' are already orthonormal, so no need to divide by the L2 norm of mat.col(c).
        let dot = vec.dot(&mat.column(c));
        vec.scaled_add(-dot, &mat.column(c));
    }
}

// Vectors and workspaces that are reused across calls to `run_lanczos_bidiagonalization()`
pub struct LanczosWorkspace<Work, AdjointWork> {
    pub F: Array1<f64>,
    pub W_next: Array1<f64>,

    pub work: Work,
    pub awork: AdjointWork,
}

impl<Work: Workspace, AdjointWork: AdjointWorkspace> LanczosWorkspace<Work, AdjointWork> {
    pub fn new(rows: usize, cols: usize, work: Work, awork: AdjointWork) -> Self {
        Self {
            F: Array1::zeros(cols),
            W_next: Array1::zeros(rows),
            work,
            awork,
        }
    }
}

// L2 norm of a vector like Eigen's vec.norm()
fn norm(vec: &Array1<f64>) -> f64 {
    vec.dot(vec).sqrt()
}

// W is a matrix with number of rows equal to `mat.rows()`.
// The size of the working subspace is defined as the number of columns.
// The first `start` columns should contain orthonormal column vectors with non-zero L2 norms.
// On output, the rest of `W` is filled with orthonormal vectors.
//
// V is a matrix with number of rows equal to `mat.cols()` and number of columns equal to `W.cols()`.
// The first `start + 1` columns should contain orthonormal column vectors with non-zero L2 norms.
// On output, the rest of `V` is filled with orthonormal vectors.
//
// B is a square matrix with number of rows and columns equal to the size of the working subspace.
// On output, B is filled with upper diagonal entries, starting from the `start`-th row/column.

pub fn run_lanczos_bidiagonalization<Work: Workspace, AdjointWork: AdjointWorkspace>(
    inter: &mut LanczosWorkspace<Work, AdjointWork>,
    W: &mut Array2<f64>,
    V: &mut Array2<f64>,
    B: &mut Array2<f64>,
    eng: &mut Mt64,
    start: usize,
    eps: f64,
) -> Result<i32, String> {
    let work = W.ncols();
    let F = &mut inter.F;
    let W_next = &mut inter.W_next;

    F.assign(&V.column(start));
    inter.work.multiply(F, W_next);
    let mut mult = 1;

    // If start = 0, there's nothing to orthogonalize against.
    if start != 0 {
        orthogonalize_vector(W, W_next, start);
    }

    let mut S = norm(W_next);
    if S < eps {
        return Err("starting vector near the null space of the input matrix".to_string());
    }

    *W_next /= S;
    W.column_mut(start).assign(W_next);
    B[[start, start]] = S;

    // The Lanczos iterations themselves, see algorithm 2.1 of Baglama and Reichel.
    for j in start..work {
        // This step is equivalent to F = mat.adjoint() * W.col(j).
        // Remember that W_next is assigned into W.col(start) at the start, or W.col(j+1) from the previous iteration;
        // so W_next is equal to W.col(j) in the current iteration.
        inter.awork.multiply(W_next, F);
        mult += 1;

        F.scaled_add(-S, &V.column(j)); // equivalent to daxpy.
        orthogonalize_vector(V, F, j + 1);

        if j + 1 == work {
            // No need to do the rest if we're on the last iteration.
            // Indeed, the rest wouldn't be valid anyway because assignments to V and B would be out of bounds.
            // We still need to do the preceding multiplication, though, because 'F' now contains the residuals.
            break;
        }

        let mut R_F = norm(F);
        if R_F < eps {
            fill_with_random_normals(F, eng);
            orthogonalize_vector(V, F, j + 1);
            R_F = norm(F);
            *F /= R_F;
            R_F = 0.0;
        } else {
            *F /= R_F;
        }

        V.column_mut(j + 1).assign(F);
        B[[j, j + 1]] = R_F;

        inter.work.multiply(F, W_next); // i.e., W_next = mat * F;
        mult += 1;
        W_next.scaled_add(-R_F, &W.column(j)); // equivalent to daxpy.

        // Full re-orthogonalization, using the left-most 'j + 1' columns of W.
        // Recall that W_next will be the 'j + 2'-th column, i.e., W.col(j + 1) in
        // 0-indexed terms, so we want to orthogonalize to all previous columns.
        orthogonalize_vector(W, W_next, j + 1);

        S = norm(W_next);
        if S < eps {
            fill_with_random_normals(W_next, eng);
            orthogonalize_vector(W, W_next, j + 1);
            S = norm(W_next);
            *W_next /= S;
            S = 0.0;
        } else {
            *W_next /= S;
        }

        B[[j + 1, j + 1]] = S;
        W.column_mut(j + 1).assign(W_next);
    }

    Ok(mult)
}
