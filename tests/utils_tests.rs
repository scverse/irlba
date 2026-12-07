//! Port of `tests/src/utils.cpp` from libscran/irlba.

mod normal_sampler;

use irlba::utils::{fill_column_with_random_normals, fill_with_random_normals};
use ndarray::{Array1, Array2};
use normal_sampler::NormalSampler;
use rand_mt::Mt64;

#[test]
fn test_normal_sampler() {
    let mut norm = NormalSampler::new(10);

    // Different results.
    let first = norm.draw();
    let second = norm.draw();
    assert_ne!(first, second);

    // Same results.
    let mut norm2 = NormalSampler::new(10);
    let first2 = norm2.draw();
    assert_eq!(first, first2);
}

#[test]
fn test_fill_normals() {
    let mut test = Array1::<f64>::zeros(10);
    let mut eng = Mt64::new(1000);

    // Filled with non-zeros.
    fill_with_random_normals(&mut test, &mut eng);
    for &v in test.iter() {
        assert_ne!(v, 0.0);
    }

    test.as_slice_mut().unwrap().sort_by(f64::total_cmp);
    for v in 1..test.len() {
        assert_ne!(test[v], test[v - 1]);
    }

    // Works for odd sizes.
    let mut test2 = Array1::<f64>::zeros(11);

    fill_with_random_normals(&mut test2, &mut eng);
    for &v in test2.iter() {
        assert_ne!(v, 0.0);
    }

    test2.as_slice_mut().unwrap().sort_by(f64::total_cmp);
    for v in 1..test2.len() {
        assert_ne!(test2[v], test2[v - 1]);
    }

    // Works for matrices.
    let mut test3 = Array2::<f64>::zeros((13, 2));

    fill_column_with_random_normals(&mut test3, 0, &mut eng);
    let first = test3.column(0);
    for &v in first.iter() {
        assert_ne!(v, 0.0);
    }

    let second = test3.column(1);
    for &v in second.iter() {
        assert_eq!(v, 0.0);
    }
}
