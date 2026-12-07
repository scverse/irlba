//! Port of `tests/src/Matrix/sparse.cpp` from libscran/irlba.

#![allow(non_snake_case)]

mod compare;
mod normal_sampler;
mod sparse_helper;

use compare::{DEFAULT_TOTAL, expect_equal_matrix, expect_equal_vectors};
use irlba::matrix::interface::{AdjointWorkspace, Matrix, RealizeWorkspace, Workspace};
use irlba::matrix::sparse::ParallelSparseMatrix;
use irlba::parallel::EigenThreadScope;
use ndarray::{Array1, Array2};
use normal_sampler::create_random_vector;
use sparse_helper::{create_dense_matrix, simulate_compressed_sparse};

struct ParallelSparseMatrixTest {
    nr: usize,
    nc: usize,
    nt: i32,
    control: Array2<f64>,

    values: Vec<f64>,
    indices: Vec<i32>,
    nzeros: Vec<usize>,
}

impl ParallelSparseMatrixTest {
    fn set_up((nr, nc, nt): (usize, usize, i32)) -> Self {
        let data = simulate_compressed_sparse(nr, nc);
        let control = create_dense_matrix(&data);

        Self {
            nr,
            nc,
            nt,
            control,
            values: data.values,
            indices: data.indices,
            nzeros: data.nzeros,
        }
    }
}

#[test]
fn test_basic() {
    for param in sparse_params() {
        let t = ParallelSparseMatrixTest::set_up(param);
        let _tscope = EigenThreadScope::new(t.nt);

        let A = ParallelSparseMatrix::new(t.nr, t.nc, &t.values, &t.indices, &t.nzeros, true, t.nt);
        assert_eq!(A.rows(), t.nr);
        assert_eq!(A.cols(), t.nc);

        // Testing all getters.
        assert_eq!(A.get_indices().len(), t.indices.len());
        assert_eq!(A.get_values().len(), t.values.len());
        assert_eq!(A.get_pointers().len(), t.nc + 1);

        if t.nt > 1 {
            let pbounds = A.get_primary_boundaries();
            assert_eq!(pbounds.len(), t.nt as usize + 1);

            assert_eq!(pbounds[0], 0);
            assert_eq!(pbounds[pbounds.len() - 1], t.nc);
            for thread in 0..t.nt as usize {
                assert!(pbounds[thread] <= pbounds[thread + 1]);
            }
        }

        let A2 =
            ParallelSparseMatrix::new(t.nc, t.nr, &t.values, &t.indices, &t.nzeros, false, t.nt);
        assert_eq!(A2.rows(), t.nc);
        assert_eq!(A2.cols(), t.nr);

        // Realizes correctly.
        let mut realized = Array2::<f64>::zeros((0, 0));
        let mut realized2 = Array2::<f64>::zeros((0, 0));
        let mut realizer = A.new_realize_workspace();
        realizer.realize_copy(&mut realized);
        expect_equal_matrix(&t.control, &realized, DEFAULT_TOTAL);

        let mut realizer2 = A2.new_realize_workspace();
        realizer2.realize_copy(&mut realized2);
        realized2.swap_axes(0, 1);
        expect_equal_matrix(&t.control, &realized2, DEFAULT_TOTAL);

        // Vector multiplies correctly.
        {
            let vec = create_random_vector(t.nc, (t.nr * t.nc * t.nt as usize / 10) as u64);
            let reference = t.control.dot(&vec);

            let mut obs = Array1::<f64>::zeros(t.nr);
            let mut work = A.new_workspace();
            work.multiply(&vec, &mut obs);
            expect_equal_vectors(&reference, &obs, DEFAULT_TOTAL);

            let mut obs2 = Array1::<f64>::zeros(t.nr);
            let mut awork2 = A2.new_adjoint_workspace();
            awork2.multiply(&vec, &mut obs2);
            expect_equal_vectors(&reference, &obs2, DEFAULT_TOTAL);

            // Check for correct re-zeroing of the provided buffers.
            work.multiply(&vec, &mut obs);
            expect_equal_vectors(&reference, &obs, DEFAULT_TOTAL);
            awork2.multiply(&vec, &mut obs2);
            expect_equal_vectors(&reference, &obs2, DEFAULT_TOTAL);
        }

        // Adjoint multiplies correctly.
        {
            let vec = create_random_vector(t.nr, (t.nr * t.nc * t.nt as usize / 20) as u64);
            let reference = t.control.t().dot(&vec);

            let mut obs = Array1::<f64>::zeros(t.nc);
            let mut awork = A.new_adjoint_workspace();
            awork.multiply(&vec, &mut obs);
            expect_equal_vectors(&reference, &obs, DEFAULT_TOTAL);

            let mut obs2 = Array1::<f64>::zeros(t.nc);
            let mut work2 = A2.new_workspace();
            work2.multiply(&vec, &mut obs2);
            expect_equal_vectors(&reference, &obs2, DEFAULT_TOTAL);

            // Check for correct re-zeroing of the provided buffers.
            awork.multiply(&vec, &mut obs);
            expect_equal_vectors(&reference, &obs, DEFAULT_TOTAL);
            work2.multiply(&vec, &mut obs2);
            expect_equal_vectors(&reference, &obs2, DEFAULT_TOTAL);
        }
    }
}

fn sparse_params() -> Vec<(usize, usize, i32)> {
    let mut params = Vec::new();
    for nr in [10, 49, 97] {
        // number of rows
        for nc in [10, 51, 88] {
            // number of columns
            for nt in [1, 3] {
                // number of threads
                params.push((nr, nc, nt));
            }
        }
    }
    params
}
