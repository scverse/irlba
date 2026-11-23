//! Port of `tests/src/Matrix/scaled.cpp` from libscran/irlba.

#![allow(non_snake_case)]

mod compare;
mod normal_sampler;

use compare::{DEFAULT_TOTAL, DIVIDE_VALUES, expect_equal_matrix, expect_equal_vectors};
use irlba::matrix::interface::Matrix;
use irlba::matrix::scaled::ScaledMatrix;
use irlba::matrix::simple::SimpleMatrix;
use ndarray::{Array1, Array2};
use normal_sampler::{create_random_matrix, create_random_vector};

struct ScaledTest {
    A: Array2<f64>,
    B1: Array1<f64>,
    B2: Array1<f64>,
}

impl ScaledTest {
    fn set_up() -> Self {
        Self {
            // Default seed of create_random_matrix in the C++ NormalSampler.h.
            A: create_random_matrix(20, 10, 42),
            // Default seed of create_random_vector in the C++ NormalSampler.h.
            B1: create_random_vector(10, 50),
            B2: create_random_vector(20, 50),
        }
    }
}

#[test]
fn test_basic() {
    let t = ScaledTest::set_up();
    for divide in DIVIDE_VALUES {
        let wrapped = SimpleMatrix::new(t.A.view());
        {
            let scaled = ScaledMatrix::new(&wrapped, &t.B1, true, divide);
            assert_eq!(scaled.rows(), t.A.nrows());
            assert_eq!(scaled.cols(), t.A.ncols());
            let mut realizer = scaled.new_realize_workspace();
            let mut realized = Array2::<f64>::zeros((0, 0));
            realizer.realize_copy(&mut realized);

            let mut expected = t.A.clone();
            for c in 0..t.A.ncols() {
                for r in 0..t.A.nrows() {
                    if divide {
                        expected[[r, c]] /= t.B1[c];
                    } else {
                        expected[[r, c]] *= t.B1[c];
                    }
                }
            }
            expect_equal_matrix(&expected, &realized, DEFAULT_TOTAL);
        }

        {
            let scaled = ScaledMatrix::new(&wrapped, &t.B2, false, divide);
            assert_eq!(scaled.rows(), t.A.nrows());
            assert_eq!(scaled.cols(), t.A.ncols());
            let mut realizer = scaled.new_realize_workspace();
            let mut realized = Array2::<f64>::zeros((0, 0));
            realizer.realize_copy(&mut realized);

            let mut expected = t.A.clone();
            for c in 0..t.A.ncols() {
                for r in 0..t.A.nrows() {
                    if divide {
                        expected[[r, c]] /= t.B2[r];
                    } else {
                        expected[[r, c]] *= t.B2[r];
                    }
                }
            }
            expect_equal_matrix(&expected, &realized, DEFAULT_TOTAL);
        }
    }
}

#[test]
fn test_multiply() {
    let t = ScaledTest::set_up();
    for divide in DIVIDE_VALUES {
        let wrapped = SimpleMatrix::new(t.A.view());
        {
            let scaled = ScaledMatrix::new(&wrapped, &t.B1, true, divide);
            let mut realizer = scaled.new_realize_workspace();
            let mut realized = Array2::<f64>::zeros((0, 0));
            realizer.realize_copy(&mut realized);

            let C = create_random_vector(10, 5678);
            let expected = realized.dot(&C);

            let mut wrk = scaled.new_workspace();
            let mut output = Array1::<f64>::zeros(20);
            wrk.multiply(&C, &mut output);
            expect_equal_vectors(&expected, &output, DEFAULT_TOTAL);
        }

        {
            let scaled = ScaledMatrix::new(&wrapped, &t.B2, false, divide);
            let mut realizer = scaled.new_realize_workspace();
            let mut realized = Array2::<f64>::zeros((0, 0));
            realizer.realize_copy(&mut realized);

            let C = create_random_vector(10, 4567);
            let expected = realized.dot(&C);

            let mut wrk = scaled.new_workspace();
            let mut output = Array1::<f64>::zeros(20);
            wrk.multiply(&C, &mut output);
            expect_equal_vectors(&expected, &output, DEFAULT_TOTAL);
        }
    }
}

#[test]
fn test_adjoint_multiply() {
    let t = ScaledTest::set_up();
    for divide in DIVIDE_VALUES {
        let wrapped = SimpleMatrix::new(t.A.view());
        {
            let scaled = ScaledMatrix::new(&wrapped, &t.B1, true, divide);
            let mut realizer = scaled.new_realize_workspace();
            let mut realized = Array2::<f64>::zeros((0, 0));
            realizer.realize_copy(&mut realized);

            let C = create_random_vector(20, 5678);
            let expected = realized.t().dot(&C);

            let mut wrk = scaled.new_adjoint_workspace();
            let mut output = Array1::<f64>::zeros(10);
            wrk.multiply(&C, &mut output);
            expect_equal_vectors(&expected, &output, DEFAULT_TOTAL);
        }

        {
            let scaled = ScaledMatrix::new(&wrapped, &t.B2, false, divide);
            let mut realizer = scaled.new_realize_workspace();
            let mut realized = Array2::<f64>::zeros((0, 0));
            realizer.realize_copy(&mut realized);

            let C = create_random_vector(20, 1357);
            let expected = realized.t().dot(&C);

            let mut wrk = scaled.new_adjoint_workspace();
            let mut output = Array1::<f64>::zeros(10);
            wrk.multiply(&C, &mut output);
            expect_equal_vectors(&expected, &output, DEFAULT_TOTAL);
        }
    }
}
