//! Classes for parallelized execution
//! Port of `include/irlba/parallel.hpp` from libscran/irlba

use crate::subpar;

// * `num_tasks` = number of tasks
// * `run_task` = function to execute each task.
//
// This is an alias to `subpar::parallelize_simple()`
// Its purpose is to enable **irlba**-specific customization 
// to the parallelization scheme without affecting other libraries that use **subpar**.

pub fn parallelize<F>(num_tasks: usize, run_task: F)
where 
    F: Fn(usize) + Sync,
    {
        // Rust has no exceptions, so there is nothing to pass.
        subpar::parallelize_simple(num_tasks, run_task);
    }


// Restrict the number of available threads for Eigen
//
// Rust port doesn't use ither Eigen or OpenMP

pub struct EigenThreadScope{}
impl EigenThreadScope {
    pub fn new(_num_threads: i32) -> Self {
        Self {}
    }
}
// equivalent of destructor in C++
impl Drop for EigenThreadScope {
    fn drop(&mut self) {
        // nothing to restore: the port uses neither Eigen nor OpenMP
    }
}
