use rayon::prelude::*;

/// The results are in the order of the jobs, whichever ends first, so that they do not depend on the number of threads.
pub(crate) fn in_order<T: Send, R: Send>(threads: usize, jobs: Vec<T>, work: impl Fn(T) -> R + Sync) -> Vec<R> {
    if threads > 1 && jobs.len() > 1 {
        // if no threads can be started, this one does the work
        if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
            return pool.install(|| jobs.into_par_iter().map(&work).collect());
        }
    }
    jobs.into_iter().map(work).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn order() {
        let slow_first = |n: u64| {
            std::thread::sleep(std::time::Duration::from_millis(8 - n));
            n * n
        };
        for threads in [0, 1, 4] {
            assert_eq!(super::in_order(threads, (0..8).collect(), slow_first), (0..8).map(|n| n * n).collect::<Vec<_>>());
        }
    }
}
