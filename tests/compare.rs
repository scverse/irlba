//! Port of `tests/src/compare.h` from libscran/irlba.
// Helper file that is shared by several test files.

// Each test file only uses some of the helpers
#![allow(dead_code)]

use ndarray::{Array1, Array2};
pub const DEFAULT_TOTAL: f64 = 1e-8;
pub const DIVIDE_VALUES: [bool; 2] = [true, false];

#[must_use]
pub fn same_same(left: f64, right: f64, tol: f64) -> bool {
    (left - right).abs() <= (left.abs() + right.abs()) * tol
}

#[track_caller]
pub fn expect_equal_column_vectors(
    left: &Array2<f64>,
    right: &Array2<f64>,
    tol: f64,
    centered: bool,
) {
    assert_eq!(left.ncols(), right.ncols());
    assert_eq!(left.nrows(), right.nrows());

    for i in 0..left.ncols() {
        for k in 0..left.nrows() {
            assert!(
                same_same(left[[k, i]].abs(), right[[k, i]].abs(), tol),
                "({} vs {})",
                left[[k, i]],
                right[[k, i]]
            );
        }

        let left_sum = left.column(i).sum().abs();
        let right_sum = right.column(i).sum().abs();

        if centered {
            assert!(left_sum < tol);
            assert!(right_sum < tol);
        } else {
            assert!(
                same_same(left_sum, right_sum, tol),
                "({left_sum} vs {right_sum})"
            );
        }
    }
}

#[track_caller]
pub fn expect_equal_matrix(left: &Array2<f64>, right: &Array2<f64>, tol: f64) {
    assert_eq!(left.ncols(), right.ncols());
    assert_eq!(left.nrows(), right.nrows());
    for i in 0..left.ncols() {
        for k in 0..left.nrows() {
            assert!(
                same_same(left[[k, i]], right[[k, i]], tol),
                "({} vs {})",
                left[[k, i]],
                right[[k, i]]
            );
        }
    }
}

#[track_caller]
pub fn expect_equal_vectors(left: &Array1<f64>, right: &Array1<f64>, tol: f64) {
    assert_eq!(left.len(), right.len());
    for i in 0..left.len() {
        assert!(
            same_same(left[i], right[i], tol),
            "({} vs {})",
            left[i],
            right[i]
        );
    }
}
