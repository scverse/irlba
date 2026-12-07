//! Hepers shared by the test files
//! Does the same thing as NormalSampler.h

// silencing never used warnings to avoid warnings
#![allow(dead_code)]

use ndarray::{Array1, Array2};
use rand_distr::{Distribution, StandardNormal};
use rand_mt::Mt64;

/// C++: `struct NormalSampler { std::mt19937_64 engine; std::normal_distribution<> dist; };`
pub struct NormalSampler {
    pub engine: Mt64,
    pub dist: StandardNormal,
}

impl NormalSampler {
    /// C++: struct's file line NormalSampler(int seed) : engine(seed) {}
    pub fn new(seed: u64) -> Self {
        Self {
            engine: Mt64::new(seed),
            dist: StandardNormal,
        }
    }

    /// C++: same structure, line of `double operator()() { return dist(engine); }`
    pub fn draw(&mut self) -> f64 {
        self.dist.sample(&mut self.engine)
    }
}

/// C++: copy of the create_random_matrix
pub fn create_random_matrix(nr: usize, nc: usize, seed: u64) -> Array2<f64> {
    let mut a = Array2::<f64>::zeros((nr, nc));
    let mut norm = NormalSampler::new(seed);
    for i in 0..nc {
        for j in 0..nr {
            a[[j, i]] = norm.draw();
        }
    }
    a
}

/// C++: copy of the create_random_vector
pub fn create_random_vector(n: usize, seed: u64) -> Array1<f64> {
    let mut norm = NormalSampler::new(seed);
    let mut output = Array1::<f64>::zeros(n);
    for o in output.iter_mut() {
        *o = norm.draw();
    }
    output
}
