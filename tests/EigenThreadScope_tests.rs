//! Port of `tests/src/EigenThreadScope.cpp` from libscran/irlba.

// The rust port doesn't use OpenMP or Eigen, so there is no thread count to check.
// Only checking that a scope could be dropped and/or created

use irlba::parallel::EigenThreadScope;

#[test]
fn basic_test() {
    {
        let _scope = EigenThreadScope::new(10);
    }
}
