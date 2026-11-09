//! Porting part of the parallelize_simple function for the parallel.rs
//! Parallelize individual tasks across workers.

pub fn parallelize_simple<F>(num_tasks: usize, run_task: F)
where
    F: Fn(usize) + Sync,
    {
        if num_tasks == 0 {
            return;
        } else if num_tasks == 1 {
            run_task(0);
            return;
        }
    

    std::thread::scope(|scope| {

        let mut workers = Vec::with_capacity(num_tasks - 1);
        for w in 1..num_tasks {
            let run_task = &run_task;
            workers.push(scope.spawn (move || run_task(w)));
        }

        run_task(0);
        
        for wrk in workers {
            wrk.join().unwrap();
        }
    });
}