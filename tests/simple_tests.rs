//! Port of `tests/src/Matrix/simple.cpp` from libscran/irlba.

#![allow(non_snake_case)]

mod compare;
mod normal_sampler;

use compare::{DEFAULT_TOTAL, expect_equal_matrix, expect_equal_vectors};
use irlba::matrix::interface::Matrix;
use irlba::matrix::simple::SimpleMatrix;
use ndarray::{Array1, Array2};
use normal_sampler::{create_random_matrix, create_random_vector};

struct SimpleTest {
    A: Array2<f64>,
}

impl SimpleTest {
    fn set_up() -> Self {
        Self {
            // Default seed of create_random_matrix in the C++ NormalSampler.h.
            A: create_random_matrix(30, 19, 42),
        }
    }
}

#[test]
fn test_basic() {
    let t = SimpleTest::set_up();
    let wrapped = SimpleMatrix::new(t.A.view());
    assert_eq!(wrapped.rows(), t.A.nrows());
    assert_eq!(wrapped.cols(), t.A.ncols());

    let mut realizer = wrapped.new_realize_workspace();
    let mut realized_buffer = Array2::<f64>::zeros((0, 0));
    let realized = realizer.realize(&mut realized_buffer);
    assert_eq!(t.A.as_ptr(), realized.as_ptr());

    realizer.realize_copy(&mut realized_buffer);
    expect_equal_matrix(&t.A, &realized_buffer, DEFAULT_TOTAL);
}

#[test]
fn test_multiply() {
    let t = SimpleTest::set_up();
    let wrapped = SimpleMatrix::new(t.A.view());

    let C = create_random_vector(19, 5555);
    let expected = t.A.dot(&C);

    let mut wrk = wrapped.new_workspace();
    let mut output = Array1::<f64>::zeros(30);
    wrk.multiply(&C, &mut output);
    expect_equal_vectors(&expected, &output, DEFAULT_TOTAL)
}

#[test]
fn test_adjoint_multiply() {
    let t = SimpleTest::set_up();
    let wrapped = SimpleMatrix::new(t.A.view());

    let C = create_random_vector(30, 6666);
    let expected = t.A.t().dot(&C);

    let mut wrk = wrapped.new_adjoint_workspace();
    let mut output = Array1::<f64>::zeros(19);
    wrk.multiply(&C, &mut output);
    expect_equal_vectors(&expected, &output, DEFAULT_TOTAL)
}

// TEST(Simple, Sparse) from the C++ is not ported. In C++, SimpleMatrix can also wrap an
// Eigen sparse matrix; the Rust SimpleMatrix only wraps a dense ndarray view, so there is
// no sparse SimpleMatrix to test.
