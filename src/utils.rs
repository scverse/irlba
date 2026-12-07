//! Helpers for random numbers
use ndarray::{Array2, ArrayRef1};
use rand_distr::{Distribution, StandardNormal};
use rand_mt::Mt64;

pub fn fill_with_random_normals(vec: &mut ArrayRef1<f64>, eng: &mut Mt64) {
    for x in vec.iter_mut() {
        *x = StandardNormal.sample(eng);
    }
}

pub fn fill_column_with_random_normals(mat: &mut Array2<f64>, column: usize, eng: &mut Mt64) {
    fill_with_random_normals(&mut mat.column_mut(column), eng);
}
