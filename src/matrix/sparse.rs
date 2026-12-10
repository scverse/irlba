//! Port of `include/irlba/Matrix/sparse.hpp` from libscran/irlba.

//! Sparse matrix with parallelized multiplication.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use super::interface::{Matrix, RealizeWorkspace, Workspace};
use crate::pca::ColumnStats;
use rayon::prelude::*;

struct ParallelSparseMatrixCore<'a> {
    my_primary_dim: usize,
    my_secondary_dim: usize,
    my_num_threads: i32,
    my_values: &'a [f64],
    my_indices: &'a [i32],
    my_ptrs: &'a [usize],
    my_column_major: bool,
    my_primary_boundaries: Vec<usize>,
}

impl<'a> ParallelSparseMatrixCore<'a> {
    fn new(
        nrow: usize,
        ncol: usize,
        x: &'a [f64],
        i: &'a [i32],
        p: &'a [usize],
        column_major: bool,
        num_threads: i32,
    ) -> Self {
        assert!(num_threads > 0);
        let my_primary_dim = if column_major { ncol } else { nrow };
        let my_secondary_dim = if column_major { nrow } else { ncol };

        let mut my_primary_boundaries = Vec::new();
        if num_threads > 1 {
            let nthreads = num_threads as usize;

            let total_nzeros = p[my_primary_dim];
            let per_thread_floor = total_nzeros / nthreads;
            let per_thread_extra = total_nzeros % nthreads;

            // Splitting primary dimension elements across threads so each thread processes
            // the same number of nonzero elements.
            my_primary_boundaries = vec![0; nthreads + 1];

            let mut primary_counter = 0;
            let mut sofar = 0;
            for t in 0..nthreads {
                sofar += per_thread_floor + usize::from(t < per_thread_extra);

                while primary_counter < my_primary_dim && p[primary_counter + 1] <= sofar {
                    primary_counter += 1;
                }
                my_primary_boundaries[t + 1] = primary_counter;
            }
        }
        // private in C++
        Self {
            my_primary_dim,
            my_secondary_dim,
            my_num_threads: num_threads,
            my_values: x,
            my_indices: i,
            my_ptrs: p,
            my_column_major: column_major,
            my_primary_boundaries,
        }
    }

    // public in C++
    fn rows(&self) -> usize {
        if self.my_column_major {
            self.my_secondary_dim
        } else {
            self.my_primary_dim
        }
    }

    fn cols(&self) -> usize {
        if self.my_column_major {
            self.my_primary_dim
        } else {
            self.my_secondary_dim
        }
    }

    fn get_values(&self) -> &'a [f64] {
        self.my_values
    }

    fn get_indices(&self) -> &'a [i32] {
        self.my_indices
    }

    fn get_pointers(&self) -> &'a [usize] {
        self.my_ptrs
    }

    fn get_num_threads(&self) -> i32 {
        self.my_num_threads
    }

    fn get_column_major(&self) -> bool {
        self.my_column_major
    }

    fn get_primary_boundaries(&self) -> &[usize] {
        &self.my_primary_boundaries
    }

    fn indirect_multiply(
        &self,
        rhs: &Array1<f64>,
        thread_buffers: &mut [Vec<f64>],
        output: &mut Array1<f64>,
    ) {
        if self.my_num_threads == 1 {
            output.fill(0.0);
            for c in 0..self.my_primary_dim {
                let start = self.my_ptrs[c];
                let end = self.my_ptrs[c + 1];
                let val = rhs[c];
                for s in start..end {
                    output[self.my_indices[s] as usize] += self.my_values[s] * val;
                }
            }
            return;
        }

        debug_assert_eq!(thread_buffers.len(), self.my_num_threads as usize - 1);
        // Task 0 writes into `output`, the others into their own buffer to avoid false sharing.
        // shortcut: buffers are allocated on the calling thread, not per worker as in C++
        // (malloc arenas); revisit if profiling shows allocator contention.
        for buffer in thread_buffers.iter_mut() {
            buffer.resize(self.my_secondary_dim, 0.0);
        }
        let output_slice = output.as_slice_mut().expect("output is contiguous");
        std::iter::once(output_slice)
            .chain(thread_buffers.iter_mut().map(Vec::as_mut_slice))
            .collect::<Vec<_>>()
            .into_par_iter()
            .enumerate()
            .for_each(|(t, optr)| self.indirect_multiply_thread(t, rhs, optr));

        for buffer in thread_buffers.iter() {
            *output += &ArrayView1::from(buffer.as_slice());
        }
    }

    // this is the rest of C++ lambda, once optr has been chosen
    fn indirect_multiply_thread(&self, t: usize, rhs: &Array1<f64>, optr: &mut [f64]) {
        // setting to zero every single call
        optr.fill(0.0);

        // using a thread-dependent reduction strategy
        let curstart = self.my_primary_boundaries[t];
        let curend = self.my_primary_boundaries[t + 1];
        for p in curstart..curend {
            let start = self.my_ptrs[p];
            let end = self.my_ptrs[p + 1];
            let val = rhs[p];
            for s in start..end {
                optr[self.my_indices[s] as usize] += self.my_values[s] * val;
            }
        }
    }

    // direct output is the dot product of primary element p with rhs
    fn direct_multiply(&self, rhs: &Array1<f64>, output: &mut Array1<f64>) {
        if self.my_num_threads == 1 {
            for c in 0..self.my_primary_dim {
                output[c] = self.column_dot_product(c, rhs);
            }
            return;
        }

        // cutting output into one piece per thread
        let output_slice = output.as_slice_mut().expect("output is contiguous");
        let pieces = split_at_boundaries(output_slice, &self.my_primary_boundaries);

        pieces.into_par_iter().enumerate().for_each(|(t, piece)| {
            let curstart = self.my_primary_boundaries[t];
            for (offset, out) in piece.iter_mut().enumerate() {
                *out = self.column_dot_product(curstart + offset, rhs);
            }
        });
    }

    fn column_dot_product(&self, p: usize, rhs: &Array1<f64>) -> f64 {
        let primary_start = self.my_ptrs[p];
        let primary_end = self.my_ptrs[p + 1];
        if primary_start == primary_end {
            return 0.0;
        }

        // Copying Eigen's use of two accumulators; effectively unrolls the loop a little for speed.
        let mut dot1 = 0.0;
        let mut dot2 = 0.0;

        let primary_end_m1 = primary_end - 1;
        let mut s = primary_start;
        while s < primary_end_m1 {
            dot1 += self.my_values[s] * rhs[self.my_indices[s] as usize];
            dot2 += self.my_values[s + 1] * rhs[self.my_indices[s + 1] as usize];
            s += 2;
        }

        // odd number of values
        if s < primary_end {
            dot1 += self.my_values[s] * rhs[self.my_indices[s] as usize];
        }
        dot1 + dot2
    }
}

// helper to split output into consecutive pieces
fn split_at_boundaries<'b>(output: &'b mut [f64], bounds: &[usize]) -> Vec<&'b mut [f64]> {
    let mut pieces = Vec::with_capacity(bounds.len() - 1);
    let mut rest = output;
    for t in 0..bounds.len() - 1 {
        let (piece, tail) = rest.split_at_mut(bounds[t + 1] - bounds[t]);
        pieces.push(piece);
        rest = tail;
    }
    pieces
}

pub struct ParallelSparseWorkspace<'a> {
    my_core: &'a ParallelSparseMatrixCore<'a>,
    my_thread_buffers: Vec<Vec<f64>>,
}

impl<'a> ParallelSparseWorkspace<'a> {
    fn new(core: &'a ParallelSparseMatrixCore<'a>) -> Self {
        let mut my_thread_buffers = Vec::new();
        if core.get_num_threads() > 1 && core.get_column_major() {
            for _ in 0..core.get_num_threads() - 1 {
                my_thread_buffers.push(Vec::new());
            }
        }

        Self {
            my_core: core,
            my_thread_buffers,
        }
    }
}

impl Workspace for ParallelSparseWorkspace<'_> {
    fn multiply(&mut self, right: &Array1<f64>, output: &mut Array1<f64>) {
        if self.my_core.get_column_major() {
            self.my_core
                .indirect_multiply(right, &mut self.my_thread_buffers, output);
        } else {
            self.my_core.direct_multiply(right, output);
        }
    }
}

pub struct ParallelSparseAdjointWorkspace<'a> {
    my_core: &'a ParallelSparseMatrixCore<'a>,
    my_thread_buffers: Vec<Vec<f64>>,
}

impl<'a> ParallelSparseAdjointWorkspace<'a> {
    fn new(core: &'a ParallelSparseMatrixCore<'a>) -> Self {
        let mut my_thread_buffers = Vec::new();
        if core.get_num_threads() > 1 && !core.get_column_major() {
            for _ in 0..core.get_num_threads() - 1 {
                my_thread_buffers.push(Vec::new());
            }
        }
        Self {
            my_core: core,
            my_thread_buffers,
        }
    }
}

impl Workspace for ParallelSparseAdjointWorkspace<'_> {
    fn multiply(&mut self, right: &Array1<f64>, output: &mut Array1<f64>) {
        if self.my_core.get_column_major() {
            self.my_core.direct_multiply(right, output);
        } else {
            self.my_core
                .indirect_multiply(right, &mut self.my_thread_buffers, output);
        }
    }
}

pub struct ParallelSparseRealizeWorkspace<'a> {
    my_core: &'a ParallelSparseMatrixCore<'a>,
}

impl<'a> ParallelSparseRealizeWorkspace<'a> {
    fn new(core: &'a ParallelSparseMatrixCore<'a>) -> Self {
        Self { my_core: core }
    }
}

impl RealizeWorkspace for ParallelSparseRealizeWorkspace<'_> {
    fn realize<'a>(&'a mut self, buffer: &'a mut Array2<f64>) -> ArrayView2<'a, f64> {
        let nr = self.my_core.rows();
        let nc = self.my_core.cols();

        // similar to buffer.resize(nr, nc), buffer.setZero()
        if buffer.dim() == (nr, nc) {
            buffer.fill(0.0);
        } else {
            *buffer = Array2::zeros((nr, nc));
        }

        let ptrs = self.my_core.get_pointers();
        let indices = self.my_core.get_indices();
        let values = self.my_core.get_values();

        if self.my_core.get_column_major() {
            for c in 0..nc {
                let col_start = ptrs[c];
                let col_end = ptrs[c + 1];
                for s in col_start..col_end {
                    buffer[[indices[s] as usize, c]] = values[s];
                }
            }
        } else {
            for r in 0..nr {
                let row_start = ptrs[r];
                let row_end = ptrs[r + 1];
                for s in row_start..row_end {
                    buffer[[r, indices[s] as usize]] = values[s];
                }
            }
        }

        buffer.view()
    }
}

// Sparse matrix with parallelized multiplication.
pub struct ParallelSparseMatrix<'a> {
    my_core: ParallelSparseMatrixCore<'a>,
}

impl<'a> ParallelSparseMatrix<'a> {
    // - `nrow`, `ncol`: number of rows and columns.
    // - `x`: values of the non-zero elements.
    // - `i`: indices of the non-zero elements, one per value in `x`. Row indices if
    //   `column_major = true`, otherwise column indices. Sorted within each column/row.
    // - `p`: pointers to the start of each column (if `column_major = true`) or row
    //   (otherwise). Length is the number of columns/rows plus 1.
    // - `column_major`: whether the matrix is in compressed sparse column format.
    //   If `false`, it is in compressed sparse row format.
    // - `num_threads`: number of threads to use for multiplication. Must be positive.

    pub fn new(
        nrow: usize,
        ncol: usize,
        x: &'a [f64],
        i: &'a [i32],
        p: &'a [usize],
        column_major: bool,
        num_threads: i32,
    ) -> Self {
        Self {
            my_core: ParallelSparseMatrixCore::new(nrow, ncol, x, i, p, column_major, num_threads),
        }
    }

    pub fn get_values(&self) -> &[f64] {
        self.my_core.get_values()
    }

    pub fn get_indices(&self) -> &[i32] {
        self.my_core.get_indices()
    }

    pub fn get_pointers(&self) -> &[usize] {
        self.my_core.get_pointers()
    }

    pub fn get_primary_boundaries(&self) -> &[usize] {
        self.my_core.get_primary_boundaries()
    }
}

impl ColumnStats for ParallelSparseMatrix<'_> {
    fn column_stats(&self, center: bool) -> (Array1<f64>, Array1<f64>) {
        let core = &self.my_core;
        let entries = || {
            (0..core.my_primary_dim).flat_map(move |p| {
                (core.my_ptrs[p]..core.my_ptrs[p + 1]).map(move |s| {
                    let col = if core.my_column_major {
                        p
                    } else {
                        core.my_indices[s] as usize
                    };
                    (col, core.my_values[s])
                })
            })
        };
        let nr = core.rows() as f64;
        let mut means = Array1::zeros(core.cols());
        if center {
            for (c, x) in entries() {
                means[c] += x;
            }
            means /= nr;
        }
        // Start as if all entries were zero, then swap in each stored value's deviation.
        let mut sum_sq = means.mapv(|m| nr * m * m);
        for (c, x) in entries() {
            let m = means[c];
            sum_sq[c] += (x - m) * (x - m) - m * m;
        }
        (means, sum_sq)
    }
}

impl Matrix for ParallelSparseMatrix<'_> {
    type Work<'a>
        = ParallelSparseWorkspace<'a>
    where
        Self: 'a;
    type AdjointWork<'a>
        = ParallelSparseAdjointWorkspace<'a>
    where
        Self: 'a;
    type RealizeWork<'a>
        = ParallelSparseRealizeWorkspace<'a>
    where
        Self: 'a;

    fn rows(&self) -> usize {
        self.my_core.rows()
    }

    fn cols(&self) -> usize {
        self.my_core.cols()
    }

    fn new_workspace(&self) -> Self::Work<'_> {
        ParallelSparseWorkspace::new(&self.my_core)
    }

    fn new_adjoint_workspace(&self) -> Self::AdjointWork<'_> {
        ParallelSparseAdjointWorkspace::new(&self.my_core)
    }

    fn new_realize_workspace(&self) -> Self::RealizeWork<'_> {
        ParallelSparseRealizeWorkspace::new(&self.my_core)
    }
}
