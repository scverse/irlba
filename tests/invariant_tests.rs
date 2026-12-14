//! Port of `tests/invariant.cpp` from libscran/irlba.

#![allow(non_snake_case)]

mod compare;
mod normal_sampler;

use compare::same_same;
use irlba::Options;
use irlba::compute::compute;
use ndarray::Array2;
use normal_sampler::NormalSampler;
use rand_mt::Mt64;

struct InvariantTester {
    A: Array2<f64>,
}

impl InvariantTester {
    fn assemble(rank: usize) -> Self {
        let nr = 100;
        let nc = 50;

        let mut A = Array2::<f64>::zeros((nr, nc));
        let mut norm = NormalSampler::new(42);

        for i in 0..rank {
            for j in 0..nr {
                A[[j, i]] = norm.draw();
            }
        }

        for i in rank..nc {
            for j in 0..nr {
                A[[j, i]] = A[[j, i % rank]];
            }
        }

        Self { A }
    }
}

#[test]
fn SingularCheck() {
    // parameters become a loop in rust
    for rank in RANK_VALUES {
        let t = InvariantTester::assemble(rank);
        let wrapped = t.A.view();
        let res = compute(
            &wrapped,
            rank + 3,
            &Options::default(),
            &mut Mt64::new(5489),
        )
        .unwrap();

        // Checking that the first 'rank' columns have non-zero singular values,
        // while the remainders are on zero.
        for r in 0..rank {
            assert!(res.D[r] > 0.01);
        }

        for r in rank..rank + 3 {
            assert!(res.D[r] < 1e-8);
        }

        // Comparing the sum of squared singular values to the Frobenius norm;
        // they should be the same.
        let mut total_var = 0.0;
        for r in 0..res.D.len() {
            total_var += res.D[r] * res.D[r];
        }

        let mut reference = 0.0;
        for i in 0..t.A.ncols() {
            let current = t.A.column(i);
            for x in current {
                reference += x * x;
            }
        }

        assert!(same_same(total_var, reference, 1e-8))
    }
}

#[test]
fn InvariantTester() {
    for rank in RANK_VALUES {
        let t = InvariantTester::assemble(rank);
        let wrapped = t.A.view();
        let res = compute(
            &wrapped,
            rank + 2,
            &Options::default(),
            &mut Mt64::new(5489),
        )
        .unwrap();

        // Check that recovered low-rank matrix is identical to the input.
        let recovered = res.U.dot(&Array2::from_diag(&res.D)).dot(&res.V.t());

        assert_eq!(recovered.nrows(), t.A.nrows());
        assert_eq!(recovered.ncols(), t.A.ncols());

        for c in 0..t.A.ncols() {
            for r in 0..t.A.nrows() {
                assert!(same_same(recovered[[r, c]], t.A[[r, c]], 1e-8))
            }
        }
    }
}

// similar to C++ variantTester, ``::testing::Values(2, 5, 10)``
const RANK_VALUES: [usize; 3] = [2, 5, 10];
