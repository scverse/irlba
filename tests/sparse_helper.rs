#![allow(dead_code)]

use irlba::matrix::sparse::ParallelSparseMatrix;
use ndarray::Array2;
use rand_distr::{Distribution, StandardNormal, Uniform};
use rand_mt::Mt64;

pub struct CompressedSparseData {
    pub rows: usize,
    pub cols: usize,
    pub values: Vec<f64>,
    pub indices: Vec<i32>,
    pub nzeros: Vec<usize>,
}

pub fn simulate_compressed_sparse(nr: usize, nc: usize) -> CompressedSparseData {
    let mut rng = Mt64::new((nr * nc) as u64);
    let udist = Uniform::new(0.0, 1.0).unwrap();
    let ndist = StandardNormal;

    let mut output = CompressedSparseData {
        rows: nr,
        cols: nc,
        values: Vec::new(),
        indices: Vec::new(),
        nzeros: vec![0; nc + 1],
    };

    for c in 0..nc {
        let count = &mut output.nzeros[c + 1];
        for r in 0..nr {
            if udist.sample(&mut rng) < 0.2 {
                output.values.push(ndist.sample(&mut rng));
                output.indices.push(r as i32);
                *count += 1;
            }
        }
    }

    for c in 0..nc {
        output.nzeros[c + 1] += output.nzeros[c];
    }

    output
}

pub fn create_sparse_matrix(
    data: &CompressedSparseData,
    num_threads: i32,
) -> ParallelSparseMatrix<'_> {
    ParallelSparseMatrix::new(
        data.rows,
        data.cols,
        &data.values,
        &data.indices,
        &data.nzeros,
        true,
        num_threads,
    )
}

pub fn create_dense_matrix(data: &CompressedSparseData) -> Array2<f64> {
    let mut output = Array2::<f64>::zeros((data.rows, data.cols));

    for c in 0..data.cols {
        let start = data.nzeros[c];
        let end = data.nzeros[c + 1];
        for i in start..end {
            output[[data.indices[i] as usize, c]] = data.values[i];
        }
    }

    output
}
