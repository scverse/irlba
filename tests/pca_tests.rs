//! Port of `tests/pca.cpp` from libscran/irlba.

#![allow(non_snake_case)]

mod compare;
mod normal_sampler;

use compare::{DEFAULT_TOTAL, expect_equal_column_vectors, expect_equal_vectors, same_same};
use irlba::Options;
use irlba::compute::compute;
use irlba::pca::pca;
use ndarray::{Array1, Array2};
use normal_sampler::create_random_matrix;
use rand_mt::Mt64;

/// Fresh RNG per call, like the C++ tests, so every run starts from the same seed.
fn rng() -> Mt64 {
    Mt64::new(5489)
}

struct PcaTest {
    nr: usize,
    rank: usize,
    A: Array2<f64>,
}
impl PcaTest {
    fn assemble((nr, nc, rank): (usize, usize, usize)) -> Self {
        Self {
            nr,
            rank,
            // Default seed is coming from NormalSampler.H
            A: create_random_matrix(nr, nc, 42),
        }
    }
}

fn spawn_center_scale(A: &Array2<f64>) -> Vec<Array2<f64>> {
    let mut centered = A.clone();
    let mut scaled = A.clone();
    let mut both = A.clone();
    let nrow = A.nrows();
    let ncol = A.ncols();

    for i in 0..ncol {
        let mean = A.column(i).sum() / nrow as f64;
        let mut var1 = 0.0;
        let mut var2 = 0.0;
        for j in 0..nrow {
            let x = A[[j, i]];
            centered[[j, i]] -= mean;
            both[[j, i]] -= mean;
            var1 += (x - mean) * (x - mean);
            var2 += x * x;
        }

        let mut both_col = both.column_mut(i);
        both_col /= (var1 / (nrow - 1) as f64).sqrt();
        let mut scaled_col = scaled.column_mut(i);
        scaled_col /= (var2 / (nrow - 1) as f64).sqrt();
    }
    vec![centered, scaled, both]
}

fn u2pcs(U: &Array2<f64>, D: &Array1<f64>) -> Array2<f64> {
    let mut output = U.clone();
    let rank = output.ncols();
    for r in 0..rank {
        let mut col = output.column_mut(r);
        col *= D[r];
    }
    output
}

fn d2var(D: &Array1<f64>, nr: usize) -> Array1<f64> {
    let mut output = D.clone();
    for out in output.iter_mut() {
        *out = *out * *out / (nr - 1) as f64;
    }
    output
}

#[test]
fn basic() {
    for param in pca_params() {
        let t = PcaTest::assemble(param);
        let nr = t.nr;
        let rank = t.rank;

        // Computing references
        let spawned = spawn_center_scale(&t.A);
        let centered = &spawned[0];
        let scaled = &spawned[1];
        let both = &spawned[2];

        // Comparing to the observed calculation.
        let reference = pca(
            &t.A.view(),
            true,
            true,
            rank,
            &Options::default(),
            &mut rng(),
        )
        .unwrap();

        assert_eq!(reference.scores.nrows(), t.A.nrows());
        assert_eq!(reference.scores.ncols(), rank);
        assert_eq!(reference.rotation.nrows(), t.A.ncols());
        assert_eq!(reference.rotation.ncols(), rank);
        assert_eq!(reference.variances.len(), rank);

        {
            let res = &reference;
            let wrapper = both.view();
            let res2 = compute(&wrapper, rank, &Options::default(), &mut rng()).unwrap();

            expect_equal_vectors(&res.variances, &d2var(&res2.D, nr), DEFAULT_TOTAL);
            expect_equal_column_vectors(&res.scores, &u2pcs(&res2.U, &res2.D), DEFAULT_TOTAL, true);
            expect_equal_column_vectors(&res.rotation, &res2.V, DEFAULT_TOTAL, false);

            for i in 0..rank {
                let col = res.scores.column(i);
                assert!(col.sum().abs() < DEFAULT_TOTAL);
                assert!(same_same(
                    col.dot(&col) / (nr - 1) as f64,
                    res.variances[i],
                    DEFAULT_TOTAL
                ));
            }
        }

        {
            let res = pca(
                &t.A.view(),
                true,
                false,
                rank,
                &Options::default(),
                &mut rng(),
            )
            .unwrap();
            assert_ne!(reference.variances, res.variances);

            let wrapper = centered.view();
            let res2 = compute(&wrapper, rank, &Options::default(), &mut rng()).unwrap();

            expect_equal_vectors(&res.variances, &d2var(&res2.D, nr), DEFAULT_TOTAL);
            expect_equal_column_vectors(&res.scores, &u2pcs(&res2.U, &res2.D), DEFAULT_TOTAL, true);
            expect_equal_column_vectors(&res.rotation, &res2.V, DEFAULT_TOTAL, false);

            for i in 0..rank {
                let col = res.scores.column(i);
                assert!(col.sum().abs() < DEFAULT_TOTAL);
                assert!(same_same(
                    col.dot(&col) / (nr - 1) as f64,
                    res.variances[i],
                    DEFAULT_TOTAL
                ));
            }
        }

        {
            let res = pca(
                &t.A.view(),
                false,
                true,
                rank,
                &Options::default(),
                &mut rng(),
            )
            .unwrap();
            assert_ne!(reference.variances, res.variances);

            let wrapper = scaled.view();
            let res2 = compute(&wrapper, rank, &Options::default(), &mut rng()).unwrap();

            expect_equal_vectors(&res.variances, &d2var(&res2.D, nr), DEFAULT_TOTAL);
            expect_equal_column_vectors(
                &res.scores,
                &u2pcs(&res2.U, &res2.D),
                DEFAULT_TOTAL,
                false,
            );
            expect_equal_column_vectors(&res.rotation, &res2.V, DEFAULT_TOTAL, false);
        }

        {
            let res = pca(
                &t.A.view(),
                false,
                false,
                rank,
                &Options::default(),
                &mut rng(),
            )
            .unwrap();
            assert_ne!(reference.variances, res.variances);

            let wrapper = t.A.view();
            let res2 = compute(&wrapper, rank, &Options::default(), &mut rng()).unwrap();

            expect_equal_vectors(&res.variances, &d2var(&res2.D, nr), DEFAULT_TOTAL);
            expect_equal_column_vectors(
                &res.scores,
                &u2pcs(&res2.U, &res2.D),
                DEFAULT_TOTAL,
                false,
            );
            expect_equal_column_vectors(&res.rotation, &res2.V, DEFAULT_TOTAL, false);
        }
    }
}

fn pca_params() -> Vec<(usize, usize, usize)> {
    let mut params = Vec::new();
    // number of rows
    for nr in [20, 50, 100] {
        // number of columns
        for nc in [20, 50, 100] {
            // rank of interest
            for rank in [2, 5, 10] {
                params.push((nr, nc, rank));
            }
        }
    }
    params
}

#[test]
fn SmallExactCenterScale() {
    let nr = 10;
    let small = create_random_matrix(nr, 3, 42);

    let spawned = spawn_center_scale(&small);
    let centered = &spawned[0];
    let scaled = &spawned[1];
    let both = &spawned[2];

    // Comparing to the observed calculation.

    let rank = 2;
    let reference = pca(
        &small.view(),
        true,
        true,
        rank,
        &Options::default(),
        &mut rng(),
    )
    .unwrap();

    assert_eq!(reference.scores.nrows(), small.nrows());
    assert_eq!(reference.scores.ncols(), rank);
    assert_eq!(reference.rotation.nrows(), small.ncols());
    assert_eq!(reference.rotation.ncols(), rank);
    assert_eq!(reference.variances.len(), rank);

    {
        let res = &reference;
        let wrapper = both.view();
        let res2 = compute(&wrapper, rank, &Options::default(), &mut rng()).unwrap();

        expect_equal_vectors(&res.variances, &d2var(&res2.D, nr), DEFAULT_TOTAL);
        expect_equal_column_vectors(&res.scores, &u2pcs(&res2.U, &res2.D), DEFAULT_TOTAL, true);
        expect_equal_column_vectors(&res.rotation, &res2.V, DEFAULT_TOTAL, false);

        for i in 0..rank {
            let col = res.scores.column(i);
            assert!(col.sum().abs() < DEFAULT_TOTAL);
            assert!(same_same(
                col.dot(&col) / (nr - 1) as f64,
                res.variances[i],
                DEFAULT_TOTAL
            ));
        }
    }

    {
        let res = pca(
            &small.view(),
            true,
            false,
            rank,
            &Options::default(),
            &mut rng(),
        )
        .unwrap();
        assert_ne!(reference.variances, res.variances);

        let wrapper = centered.view();
        let res2 = compute(&wrapper, rank, &Options::default(), &mut rng()).unwrap();

        expect_equal_vectors(&res.variances, &d2var(&res2.D, nr), DEFAULT_TOTAL);
        expect_equal_column_vectors(&res.scores, &u2pcs(&res2.U, &res2.D), DEFAULT_TOTAL, true);
        expect_equal_column_vectors(&res.rotation, &res2.V, DEFAULT_TOTAL, false);

        for i in 0..rank {
            let col = res.scores.column(i);
            assert!(col.sum().abs() < DEFAULT_TOTAL);
            assert!(same_same(
                col.dot(&col) / (nr - 1) as f64,
                res.variances[i],
                DEFAULT_TOTAL
            ));
        }
    }

    {
        let res = pca(
            &small.view(),
            false,
            true,
            rank,
            &Options::default(),
            &mut rng(),
        )
        .unwrap();
        assert_ne!(reference.variances, res.variances);

        let wrapper = scaled.view();
        let res2 = compute(&wrapper, rank, &Options::default(), &mut rng()).unwrap();

        expect_equal_vectors(&res.variances, &d2var(&res2.D, nr), DEFAULT_TOTAL);
        expect_equal_column_vectors(&res.scores, &u2pcs(&res2.U, &res2.D), DEFAULT_TOTAL, false);
        expect_equal_column_vectors(&res.rotation, &res2.V, DEFAULT_TOTAL, false);
    }
}

#[test]
fn fails() {
    {
        let small = create_random_matrix(0, 10, 42);
        let message = pca(
            &small.view(),
            true,
            true,
            1,
            &Options::default(),
            &mut rng(),
        )
        .unwrap_err();
        assert!(message.contains("cannot center"));
    }
    {
        let small = create_random_matrix(1, 10, 42);
        let message = pca(
            &small.view(),
            true,
            true,
            1,
            &Options::default(),
            &mut rng(),
        )
        .unwrap_err();
        assert!(message.contains("cannot scale"));
    }
    // Getting some coverage when scaling is enabled but the variance is zero.
    {
        let small = Array2::<f64>::zeros((10, 2));
        let out = pca(
            &small.view(),
            true,
            true,
            1,
            &Options::default(),
            &mut rng(),
        )
        .unwrap();
        assert!(out.metrics.converged);
        assert!(out.scores[[0, 0]].is_finite());
        assert!(out.rotation[[0, 0]].is_finite());
    }
}
