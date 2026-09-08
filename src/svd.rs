use ndarray::prelude::*;

#[derive(Debug)]
pub struct Metrics {
    pub converged: bool,
    pub multiplications: usize,
    pub iterations: usize,
}

pub fn svd(
    mat: ArrayView2<f64>,
    n: usize,
    out_u: ArrayViewMut2<f64>,
    out_d: ArrayViewMut1<f64>,
    out_v: ArrayViewMut2<f64>,
) -> Metrics {
    Metrics {
        converged: false,
        multiplications: 0,
        iterations: 0,
    }
}
