//! Port of `include/irlba/compute.hpp` from libscran/irlba.

#![allow(non_snake_case)]

use faer::Mat;
use ndarray::linalg::general_mat_mul;
use ndarray::{Array1, Array2, ArrayView2, s};
use rand_mt::Mt64;

use crate::lanczos::{LanczosWorkspace, run_lanczos_bidiagonalization};
use crate::matrix::interface::Matrix;
use crate::matrix::simple::SimpleMatrix;
use crate::options::{Options, choose_invariant_tolerance, choose_singular_value_tolerance};
use crate::utils::fill_with_random_normals;

// The SVD of a dense matrix,
// This is a helper function that copies the matrix into faer's Mat
// runs faer's SVD, and copies U, D, V back into ndarray arrays

// type alias: U, D, V
type SVDParts = (Array2<f64>, Array1<f64>, Array2<f64>);

// internal function so no pub
fn compute_svd(a: ArrayView2<f64>) -> Result<SVDParts, String> {
    // getting dimensions
    let (nr, nc) = a.dim();
    // making an nr x nc faer matrix
    // from_fn( rows, cols, fnmut(rows,col))
    let a_faer = Mat::<f64>::from_fn(nr, nc, |i, j| a[[i, j]]);
    // catching possible faer's errors
    let svd = a_faer
        .thin_svd()
        .map_err(|e| format!("SVD failed: {e:?}"))?;

    let u = svd.U();
    let s = svd.S().column_vector();
    let v = svd.V();

    // conversion to ndarray
    let U = Array2::from_shape_fn((u.nrows(), u.ncols()), |(i, j)| u[(i, j)]);
    let D = Array1::from_shape_fn(s.nrows(), |i| s[i]);
    let V = Array2::from_shape_fn((v.nrows(), v.ncols()), |(i, j)| v[(i, j)]);

    Ok((U, D, V))
}

// porting of the compute

pub fn exact(
    matrix: &dyn Matrix,
    requested_number: usize,
    outU: &mut Array2<f64>,
    outV: &mut Array2<f64>,
    outD: &mut Array1<f64>,
) -> Result<(), String> {
    let mut realizer = matrix.new_known_realize_workspace();
    let mut buffer = Array2::<f64>::zeros((0, 0));
    let realized = realizer.realize(&mut buffer);

    let (U, D, V) = compute_svd(realized)?;

    *outD = D.slice(s![..requested_number]).to_owned();
    *outU = U.slice(s![.., ..requested_number]).to_owned();
    *outV = V.slice(s![.., ..requested_number]).to_owned();
    Ok(())
}

// helpers
pub fn choose_extra_work(requested: usize, extra_work: Option<usize>) -> usize {
    if let Some(extra_work) = extra_work {
        extra_work
    } else {
        requested.max(7)
    }
}

pub fn requested_greater_than_or_equal_to_half_smaller(requested: usize, smaller: usize) -> bool {
    let half_smaller = smaller / 2;
    if requested == half_smaller {
        smaller.is_multiple_of(2)
    } else {
        requested > half_smaller
    }
}

pub fn choose_requested_plus_extra_work_or_smaller(
    requested_number: usize,
    extra_work: usize,
    smaller: usize,
) -> usize {
    if requested_number >= smaller {
        smaller
    } else {
        requested_number + (smaller - requested_number).min(extra_work)
    }
}

pub fn update_k(k: usize, requested_number: usize, n_converged: usize, work: usize) -> usize {
    if work <= 3 {
        return 1;
    }
    let limit = work - 3;

    let less_than_requested_plus_converged =
        |val: usize| -> bool { val < requested_number || val - requested_number < n_converged };

    if less_than_requested_plus_converged(k) {
        if less_than_requested_plus_converged(limit) {
            limit
        } else {
            let output = requested_number + n_converged;
            output.max(1)
        }
    } else {
        let output = k.min(limit);
        output.max(1)
    }
}

// Metrics for IRLBA progress from `compute()`.
#[derive(Debug, Clone, Default)]
pub struct Metrics {
    // The number of restart iterations performed.
    pub iterations: usize,

    // The number of matrix multiplications performed.
    pub multiplications: i32,

    // Whether the algorithm converged.
    pub converged: bool,
}

pub fn compute_metrics(
    matrix: &dyn Matrix,
    number: usize,
    outU: &mut Array2<f64>,
    outV: &mut Array2<f64>,
    outD: &mut Array1<f64>,
    options: &Options,
) -> Result<Metrics, String> {
    let smaller = matrix.rows().min(matrix.cols());
    let mut requested_number = number;
    if requested_number > smaller {
        if options.cap_number {
            requested_number = smaller;
        } else {
            return Err("requested number of singular values cannot be greater than the smaller matrix dimension".to_string());
        }
    } else if requested_number == smaller && !options.exact_for_large_number {
        return Err("requested number of singular values must be less than the smaller matrix dimension for IRLBA iterations".to_string());
    }

    // Optimization if no SVs are requested. Also protect the exact SVD code
    // from a zero-extent matrix, as this causes Eigen to shit itself.
    if requested_number == 0 {
        *outD = Array1::zeros(0);
        *outU = Array2::zeros((matrix.rows(), 0));
        *outV = Array2::zeros((matrix.cols(), 0));
        return Ok(Metrics {
            converged: true,
            ..Default::default()
        });
    }

    // Falling back to an exact SVD for small matrices or if the requested number is too large
    // (not enough of a workspace)
    if (options.exact_for_small_matrix && smaller < 6)
        || (options.exact_for_large_number
            && requested_greater_than_or_equal_to_half_smaller(requested_number, smaller))
    {
        exact(matrix, requested_number, outU, outV, outD)?;
        return Ok(Metrics {
            converged: true,
            ..Default::default()
        });
    }

    let extra_work = choose_extra_work(requested_number, options.extra_work);

    // We know work must be positive at this point, as we would have returned early if requested_number = 0.
    // Similar, if smaller = 0, we would have either thrown earlier or set requested_number = 0.
    let work = choose_requested_plus_extra_work_or_smaller(requested_number, extra_work, smaller);
    let mut V = Array2::<f64>::zeros((matrix.cols(), work));
    let mut eng = Mt64::new(options.seed);
    if let Some(init) = &options.initial {
        if init.len() != V.nrows() {
            return Err("initialization vector does not have expected number of rows".to_string());
        }
        V.column_mut(0).assign(init);
    } else {
        // V.col(0) /= V.col(0).norm(): C++ version
        let mut temp_first = Array1::<f64>::zeros(matrix.cols());
        fill_with_random_normals(&mut temp_first, &mut eng);
        V.column_mut(0).assign(&temp_first);
    }
    let norm0 = V.column(0).dot(&V.column(0)).sqrt();
    V.column_mut(0).mapv_inplace(|x| x / norm0);

    let mut converged = false;
    let mut iter: usize = 0;
    let mut mult: i32 = 0;
    let mut k: usize = 0;

    // No need for QR preconditioning when we're dealing with a square matrix.
    let mut lpwork = LanczosWorkspace::new(matrix);

    let mut W = Array2::<f64>::zeros((matrix.rows(), work));
    let mut Wtmp = Array2::<f64>::zeros((matrix.rows(), work));
    let mut Vtmp = Array2::<f64>::zeros((matrix.cols(), work));

    let mut B = Array2::<f64>::zeros((work, work));
    let mut res = Array1::<f64>::zeros(work);

    let mut prevS = Array1::<f64>::zeros(work);
    let tol = options.convergence_tolerance;
    let svtol_actual = choose_singular_value_tolerance(options);
    let inv_eps = choose_invariant_tolerance(options);

    let mut BS = Array1::<f64>::zeros(0);
    let mut BU = Array2::<f64>::zeros((0, 0));
    let mut BV = Array2::<f64>::zeros((0, 0));

    while iter < options.max_iterations {
        // Technically, this is only a 'true' Lanczos bidiagonalization
        // when k = 0. All other times, we're just recycling the machinery,
        // see the text below Equation 3.11 in Baglama and Reichel.
        mult += run_lanczos_bidiagonalization(
            &mut lpwork,
            &mut W,
            &mut V,
            &mut B,
            &mut eng,
            k,
            inv_eps,
        )?;

        (BU, BS, BV) = compute_svd(B.view())?;
        // Checking for convergence.
        if B[[work - 1, work - 1]] == 0.0 {
            // a.k.a. the final value of 'S' from the Lanczos iterations.
            converged = true;
            break;
        }

        let F = &lpwork.F; // i.e., the residuals, see Algorithm 2.1 of Baglama and Reichel.
        let R_F = F.dot(F).sqrt();

        // Computes the convergence criterion defined in on the LHS of
        // Equation 2.13 of Baglama and Riechel. (e_m is literally the unit
        // vector along the m-th dimension, so it ends up just being the
        // m-th row of the U matrix.) We expose it here as we will be
        // re-using the same values to update B, see below.
        res.assign(&BU.row(work - 1));
        res *= R_F;

        let mut n_converged = 0;
        if iter > 0 {
            let Smax = BS.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let threshold = Smax * tol;

            for j in 0..work {
                if res[j].abs() <= threshold {
                    let ratio = (BS[j] - prevS[j]).abs() / BS[j];
                    if ratio <= svtol_actual {
                        n_converged += 1;
                    }
                }
            }

            if n_converged >= requested_number {
                converged = true;
                break;
            }
        }

        prevS.assign(&BS);
        k = update_k(k, requested_number, n_converged, work);

        general_mat_mul(
            1.0,
            &V,
            &BV.slice(s![.., ..k]),
            0.0,
            &mut Vtmp.slice_mut(s![.., ..k]),
        );
        // V.swap(Vtmp): exchange the two matrices (only their insides move, no copying).
        std::mem::swap(&mut V, &mut Vtmp);

        V.column_mut(k).assign(&(F / R_F));

        // Don't write directly into W, to avoid aliasing problems.
        general_mat_mul(
            1.0,
            &W,
            &BU.slice(s![.., ..k]),
            0.0,
            &mut Wtmp.slice_mut(s![.., ..k]),
        );
        std::mem::swap(&mut W, &mut Wtmp);

        B.fill(0.0);
        for l in 0..k {
            B[[l, l]] = BS[l];
            // This assignment looks weird but is deliberate, see Equation
            // 3.6 of Baglama and Reichel. Happily, this is the same value
            // used to determine convergence in 2.13, so we just re-use it.
            // (See the equation just above Equation 3.5; I think they
            // misplaced a tilde on the final 'u', given no other 'u' has
            // a B_m superscript as well as a tilde.)
            B[[l, k]] = res[l];
        }

        iter += 1;
    }

    // See Equation 2.11 of Baglama and Reichel for how to get from B's
    // singular triplets to mat's singular triplets.
    *outD = BS.slice(s![..requested_number]).to_owned();
    *outU = W.dot(&BU.slice(s![.., ..requested_number]));
    *outV = V.dot(&BV.slice(s![.., ..requested_number]));

    Ok(Metrics {
        converged,
        multiplications: mult,
        iterations: if converged { iter + 1 } else { iter },
    })
}

// Version of `compute()` that accepts an dense matrix directly.
pub fn compute_metrics_dense(
    matrix: ArrayView2<f64>,
    number: usize,
    outU: &mut Array2<f64>,
    outV: &mut Array2<f64>,
    outD: &mut Array1<f64>,
    options: &Options,
) -> Result<Metrics, String> {
    let wrapped = SimpleMatrix::new(matrix);
    compute_metrics(&wrapped, number, outU, outV, outD, options)
}

#[derive(Debug, Clone, Default)]
pub struct Results {
    // Matrix of left singular vectors corresponding to the largest singular values.
    // Each column corresponds to a left singular vector, the number of which is no greater than `number`.
    // The number of rows is equal to the number of rows in the input matrix.
    pub U: Array2<f64>,

    // Matrix of right singular vectors corresponding to the largest singular values.
    // Each column corresponds to a right singular vector, the number of which is no greater than `number`.
    // The number of rows is equal to the number of columns in the input matrix.
    pub V: Array2<f64>,

    // Vector of the largest singular values, ordered by decreasing value.
    // The number of values is no greater than `number`.
    pub D: Array1<f64>,

    // Metrics for the progress of the algorithm.
    pub metrics: Metrics,
}

// Version of `compute_metrics()` that creates the output matrices itself.
pub fn compute(matrix: &dyn Matrix, number: usize, options: &Options) -> Result<Results, String> {
    let mut output = Results::default();
    output.metrics = compute_metrics(
        matrix,
        number,
        &mut output.U,
        &mut output.V,
        &mut output.D,
        options,
    )?;
    Ok(output)
}

// Version of `compute()` that accepts a dense ndarray matrix directly.
pub fn compute_dense(
    matrix: ArrayView2<f64>,
    number: usize,
    options: &Options,
) -> Result<Results, String> {
    let mut output = Results::default();
    output.metrics = compute_metrics_dense(
        matrix,
        number,
        &mut output.U,
        &mut output.V,
        &mut output.D,
        options,
    )?;
    Ok(output)
}
