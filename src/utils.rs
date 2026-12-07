//! Helpers for random numbers
use ndarray::ArrayRef1;
use rand_core::RngCore;
use rand_distr::{Distribution, StandardNormal};

pub fn fill_with_random_normals<R: RngCore + ?Sized>(vec: &mut ArrayRef1<f64>, rng: &mut R) {
    for x in vec.iter_mut() {
        *x = StandardNormal.sample(rng);
    }
}
