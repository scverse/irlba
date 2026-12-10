//! Port of `tests/src/compute.cpp` from libscran/irlba.

#![allow(non_snake_case)]

mod compare;
mod normal_sampler;
mod sparse_helper;

use compare::{
    DEFAULT_TOTAL, expect_equal_column_vectors, expect_equal_matrix, expect_equal_vectors,
};
use faer::Mat;
use irlba::Options;
use irlba::compute::{
    choose_extra_work, choose_requested_plus_extra_work_or_smaller, compute,
    requested_greater_than_or_equal_to_half_smaller, update_k,
};
use irlba::matrix::sparse::ParallelSparseMatrix;
use ndarray::{Array1, Array2, ShapeBuilder};
use normal_sampler::{create_random_matrix, create_random_vector};
use sparse_helper::{create_dense_matrix, simulate_compressed_sparse};

// creating a struct with three name fields, so the tests can wrtie svd.U, svd.D, svd.V
struct ReferenceSVD {
    U: Array2<f64>,
    D: Array1<f64>,
    V: Array2<f64>,
}
