//! Port of `include/irlba/pca.hpp` from libscran/irlba.

use crate::compute::{Metrics, compute_metrics};
use crate::matrix::centered::CenteredMatrix;
use crate::matrix::scaled::ScaledMatrix;
use crate::options::Options;

use ndarray::{Array1, Array2, ArrayView2};

// Perform a principal components analysis (PCA) using IRLBA for the underlying SVD.
// This applies deferred centering and scaling via the `CenteredMatrix` and `ScaledMatrix` classes, respectively.
//
// matrix: Input matrix where rows are observations and columns are features.
// center: Should the matrix be centered by column? This should be set to `true` if the matrix is not already centered.
// scale: Should the matrix be scaled to unit variance for each column?
// number: Number of principal components to obtain.
// scores: Output matrix for the principal component scores. Each row corresponds
// to an observation while each column corresponds to a principal component. On output, the number
// of rows is equal to the number of columns in `matrix`, while the number of columns is equal to `number`
// (or less, if `Options::cap_number` is applied).
// rotation: Output matrix in which to store the rotation matrix.
// Each row corresponds to an feature while each column corresponds to a principal component.
// On output, the number of rows is equal to the number of rows in `matrix`,
// while the number of columns is equal to `number` (or less, if `Options::cap_number` is applied).
// variances: Vector to store the variance explained by each principal component.
// On output, the length of this vector is equal to `number` (or less, if `Options::cap_number` is applied).
// options: Further options.
//
// Returns Metrics for the progress of the algorithm.
// This includes whether the convergence status, the number of restart iterations and number of matrix multiplications.
//
// Centering is performed by subtracting each element of `center` from the corresponding column of `mat`.
// Scaling is performed by dividing each column of `mat` by the corresponding element of `scale` (after any centering has been applied).
// Note that `scale=true` requires `center=true` to guarantee unit variance along each column.
// No scaling is performed when the variance of a column is zero, so as to avoid divide-by-zero errors.
#[allow(clippy::too_many_arguments)]
pub fn metrics_pca(
    matrix: ArrayView2<f64>,
    center: bool,
    scale: bool,
    number: usize,
    scores: &mut Array2<f64>,
    rotation: &mut Array2<f64>,
    variances: &mut Array1<f64>,
    options: &Options,
) -> Result<Metrics, String> {
    let nr = matrix.nrows();
    let nc = matrix.ncols();

    let mut center0 = Array1::<f64>::zeros(0);
    if center {
        if nr < 1 {
            return Err("cannot center with no observations".to_string());
        }
        center0 = Array1::zeros(nc)
    }

    let mut scale0 = Array1::<f64>::zeros(0);
    if scale {
        if nr < 2 {
            return Err("cannot scale with fewer than two observations".to_string());
        }
        scale0 = Array1::zeros(nc);
    }

    if center || scale {
        let mut buffer = Array1::<f64>::zeros(nr);
        for i in 0..nc {
            buffer.assign(&matrix.column(i));

            let mut mean = 0.0;
            if center {
                mean = buffer.sum() / nr as f64;
                center0[i] = mean;
            }

            if scale {
                let mut var = 0.0;
                for &x in buffer.iter() {
                    var += (x - mean) * (x - mean);
                }

                if var != 0.0 {
                    scale0[i] = (var / (nr - 1) as f64).sqrt();
                } else {
                    scale0[i] = 1.0;
                }
            }
        }
    }

    // Reduce the size of the binary by forcing all compute() calls to use virtual dispatch,
    // rather than realizing four new instances of the same function with different Matrix subclasses.
    // similar to python's match case structure
    let stats = match (center, scale) {
        (false, false) => compute_metrics(&matrix, number, scores, rotation, variances, options)?,
        (true, false) => {
            let centered = CenteredMatrix::new(&matrix, &center0);
            compute_metrics(&centered, number, scores, rotation, variances, options)?
        }
        (false, true) => {
            let scaled = ScaledMatrix::new(&matrix, &scale0, true, true);
            compute_metrics(&scaled, number, scores, rotation, variances, options)?
        }
        (true, true) => {
            let centered = CenteredMatrix::new(&matrix, &center0);
            let scaled = ScaledMatrix::new(&centered, &scale0, true, true);
            compute_metrics(&scaled, number, scores, rotation, variances, options)?
        }
    };

    for mut row in scores.rows_mut() {
        row *= &*variances;
    }

    if nc > 1 {
        let denom = nr as f64 - 1.0;
        for v in variances.iter_mut() {
            *v = *v * *v / denom;
        }
    }

    Ok(stats)
}

#[derive(Debug, Clone, Default)]

pub struct PcaResults {
    // Matrix of principal component scores.
    // Each row corresponds to an observation while each column corresponds to a principal component.
    // The number of rows is equal to the number of columns in `matrix`,
    // while the number of columns is equal to `number` (or less, if `Options::cap_number` is applied).
    pub scores: Array2<f64>,

    // Rotation matrix.
    // Each row corresponds to an feature while each column corresponds to a principal component.
    // The number of rows is equal to the number of rows in `matrix`,
    // while the number of columns is equal to `number` (or less, if `Options::cap_number` is applied).
    pub rotation: Array2<f64>,

    // Variance explained by each principal component.
    // The length of this vector is equal to `number` (or less, if `Options::cap_number` is applied).
    pub variances: Array1<f64>,

    // Metrics for the progress of the algorithm.
    pub metrics: Metrics,
}

pub fn pca(
    matrix: ArrayView2<f64>,
    center: bool,
    scale: bool,
    number: usize,
    options: &Options,
) -> Result<PcaResults, String> {
    let mut output = PcaResults::default();
    output.metrics = metrics_pca(
        matrix,
        center,
        scale,
        number,
        &mut output.scores,
        &mut output.rotation,
        &mut output.variances,
        options,
    )?;
    Ok(output)
}
