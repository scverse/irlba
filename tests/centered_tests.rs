//! Port of `tests/src/Matrix/centered.cpp` from libscran/irlba.

#![allow(non_snake_case)]

mod compare;
mod normal_sampler;

use compare::{DEFAULT_TOTAL, expect_equal_matrix, expect_equal_vectors};
use irlba::matrix::centered::CenteredMatrix;
use irlba::matrix::interface::Matrix;
use irlba::matrix::simple::SimpleMatrix;
use ndarray::{Array1, Array2};
use normal_sampler::{create_random_matrix, create_random_vector};

struct CenteredTest {
    A: Array2<f64>,
    B: Array1<f64>,
}

impl CenteredTest {
    fn set_up() -> Self {
        Self {
            // Default seed of create_random_matrix in the C++ NormalSampler.h.
            A: create_random_matrix(20, 10, 42),
            // Default seed of create_random_vector in the C++ NormalSampler.h.
            B: create_random_vector(10, 50),
        }
    }
}

#[test]
fn test_basic() {
    let t = CenteredTest::set_up();
    let wrapped = SimpleMatrix::new(t.A.view());
    let centered = CenteredMatrix::new(&wrapped, &t.B);
    assert_eq!(centered.rows(), t.A.nrows());
    assert_eq!(centered.cols(), t.A.ncols());

    let mut expected = t.A.clone();
    for c in 0..t.A.ncols() {
        for r in 0..t.A.nrows() {
            expected[[r, c]] -= t.B[c];
        }
    }

    let mut realizer = centered.new_realize_workspace();
    let mut realized = Array2::<f64>::zeros((0, 0));
    realizer.realize_copy(&mut realized);
    expect_equal_matrix(&expected, &realized, DEFAULT_TOTAL)
}

#[test]
fn test_multiply() {
    let t = CenteredTest::set_up();
    let wrapped = SimpleMatrix::new(t.A.view());
    let centered = CenteredMatrix::new(&wrapped, &t.B);
    let mut realizer = centered.new_realize_workspace();
    let mut realized = Array2::<f64>::zeros((0, 0));
    realizer.realize_copy(&mut realized);

    let C = create_random_vector(10, 1234);
    let expected = realized.dot(&C);

    let mut wrk = centered.new_workspace();
    let mut output = Array1::<f64>::zeros(20);
    wrk.multiply(&C, &mut output);
    expect_equal_vectors(&expected, &output, DEFAULT_TOTAL);

    // Check that non-zeroes outputs have no effect
    wrk.multiply(&C, &mut output);
    expect_equal_vectors(&expected, &output, DEFAULT_TOTAL);
}

#[test]
fn test_adjoint_multiply() {
    let t = CenteredTest::set_up();
    let wrapped = SimpleMatrix::new(t.A.view());
    let centered = CenteredMatrix::new(&wrapped, &t.B);
    let mut realizer = centered.new_realize_workspace();
    let mut realized = Array2::<f64>::zeros((0, 0));
    realizer.realize_copy(&mut realized);

    let C = create_random_vector(20, 1234);
    let expected = realized.t().dot(&C);

    let mut wrk = centered.new_adjoint_workspace();
    let mut output = Array1::<f64>::zeros(10);
    wrk.multiply(&C, &mut output);
    expect_equal_vectors(&expected, &output, DEFAULT_TOTAL);

    // Check that non-zeroes outputs have no effect
    wrk.multiply(&C, &mut output);
    expect_equal_vectors(&expected, &output, DEFAULT_TOTAL);
}
