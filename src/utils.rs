//! Helpers for random numbers
use std::ops::{Index, IndexMut};

use ndarray::{Array1, Array2, ArrayViewMut1};
use rand_mt::Mt64;

use crate::aarand;

// Recreating template-like structure
pub trait VectorLike: IndexMut<usize, Output = f64> {
    /// Number of elements being used.
    fn size(&self) -> usize;
}

impl VectorLike for Array1<f64> {
    fn size(&self) -> usize {
        self.len()
    }
}

impl VectorLike for ArrayViewMut1<'_, f64> {
    fn size(&self) -> usize {
        self.len()
    }
}

pub fn fill_with_random_normals<V: VectorLike>(vec: &mut V, eng: &mut Mt64) {
    let mut num_total = vec.size();
    let odd = num_total % 2 == 1;
    if odd {
        num_total -= 1;
    }

    // Box-Muller gives us two random values at a time.
    for i in (0..num_total).step_by(2) {
        let paired = aarand::standard_normal(eng);
        vec[i] = paired.0;
        vec[i + 1] = paired.1;
    }

    if odd {
        // Adding the poor extra for odd total lengths.
        let paired = aarand::standard_normal(eng);
        vec[num_total] = paired.0;
    }
}

/// Making one column of matrix behave similar to a vector.
pub struct ColumnVectorProxy<'a> {
    mat: &'a mut Array2<f64>,
    col: usize,
}

impl<'a> ColumnVectorProxy<'a> {
    pub fn new(m: &'a mut Array2<f64>, c: usize) -> Self {
        Self { mat: m, col: c }
    }
}

impl VectorLike for ColumnVectorProxy<'_> {
    fn size(&self) -> usize {
        self.mat.nrows()
    }
}

impl Index<usize> for ColumnVectorProxy<'_> {
    type Output = f64;

    fn index(&self, r: usize) -> &f64 {
        &self.mat[[r, self.col]]
    }
}

impl IndexMut<usize> for ColumnVectorProxy<'_> {
    fn index_mut(&mut self, r: usize) -> &mut f64 {
        &mut self.mat[[r, self.col]]
    }
}

pub fn fill_column_with_random_normals(mat: &mut Array2<f64>, column: usize, eng: &mut Mt64) {
    let mut proxy = ColumnVectorProxy::new(mat, column);
    fill_with_random_normals(&mut proxy, eng);
}
