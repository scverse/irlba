//! Port of `tests/Options.cpp` from libscran/irlba.

use irlba::Options;
use irlba::options::{choose_invariant_tolerance, choose_singular_value_tolerance};
use rand_mt::Mt64;

#[test]
fn test_invariant_tolerance() {
    let mut opt = Options::with_rng(Mt64::new(5489));
    let def = choose_invariant_tolerance(&opt);
    assert!(def > 0.0);

    opt.invariant_subspace_tolerance = Some(-1.0);
    assert_eq!(choose_invariant_tolerance(&opt), def);

    opt.invariant_subspace_tolerance = Some(0.5);
    assert_eq!(choose_invariant_tolerance(&opt), 0.5);
}

#[test]
fn test_singular_value_tolerance() {
    let mut opt = Options::with_rng(Mt64::new(5489));
    let def = choose_singular_value_tolerance(&opt);
    assert_eq!(def, opt.convergence_tolerance);

    opt.singular_value_ratio_tolerance = Some(-1.0);
    assert_eq!(choose_singular_value_tolerance(&opt), def);

    opt.singular_value_ratio_tolerance = Some(0.5);
    assert_eq!(choose_singular_value_tolerance(&opt), 0.5);
}
