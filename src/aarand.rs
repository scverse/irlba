//! Ported from arrand (https://github.com/LTLA/aarand)

use rand_mt::Mt64;

/// @return Draw from a standard uniform distribution.
///  All values are guaranteed to lie in `[0, 1)`.
fn standard_uniform(eng: &mut Mt64) -> f64 {
    const MIN: u64 = 0;
    const MAX: u64 = u64::MAX;

    // Stolen from Boost, see https://www.boost.org/doc/libs/1_67_0/boost/random/uniform_01.hpp
    // The +1 probably doesn't matter for 64-bit generators, but is helpful for engines with
    // fewer output bits, to reduce the (small) probability of sampling 1's.
    const ONE: f64 = 1.0;
    const FACTOR: f64 = ONE / ((MAX - MIN) as f64 + ONE);

    // Note that it still might be possible to get a result = 1, depending on
    // the numerical precision used to compute the product; hence the loop.
    loop {
        let result = (eng.next_u64() - MIN) as f64 * FACTOR;
        if result != ONE {
            return result;
        }
    }
}

/// Some of the functions below log-transform a uniform random variable.
/// However, standard_uniform() has a small chance of returning zero, resulting in an undesirable -Inf after log.
/// To avoid this, any time we sample zero, we roll again.
/// Note to self: don't try to do something like replacing zeros with 1 to get the log-transform to work,
/// as this introduces inflated occurrences of log(1); better to just reroll to get a true sampling from (0, 1).
fn non_zero_uniform(eng: &mut Mt64) -> f64 {
    loop {
        let val = standard_uniform(eng);
        if val != 0.0 {
            return val;
        }
    }
}

/// A pair of independent draws from a standard normal distribution with mean 0 and variance 1.
pub fn standard_normal(eng: &mut Mt64) -> (f64, f64) {
    const PI: f64 = std::f64::consts::PI;
    const TWO: f64 = 2.0;

    // Box-Muller gives us two random values at a time.
    let constant = (-TWO * non_zero_uniform(eng).ln()).sqrt();
    let angle = TWO * PI * standard_uniform(eng);
    (constant * angle.sin(), constant * angle.cos())
}
