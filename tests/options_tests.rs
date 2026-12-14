//! Port of `tests/Options.cpp` from libscran/irlba.

use irlba::Options;

#[test]
fn test_invariant_tolerance() {
    let mut opt = Options::default();
    let def = opt.invariant_tolerance();
    assert!(def > 0.0);

    opt.invariant_subspace_tolerance = Some(-1.0);
    assert_eq!(opt.invariant_tolerance(), def);

    opt.invariant_subspace_tolerance = Some(0.5);
    assert_eq!(opt.invariant_tolerance(), 0.5);
}

#[test]
fn test_singular_value_tolerance() {
    let mut opt = Options::default();
    let def = opt.singular_value_tolerance();
    assert_eq!(def, opt.convergence_tolerance);

    opt.singular_value_ratio_tolerance = Some(-1.0);
    assert_eq!(opt.singular_value_tolerance(), def);

    opt.singular_value_ratio_tolerance = Some(0.5);
    assert_eq!(opt.singular_value_tolerance(), 0.5);
}
