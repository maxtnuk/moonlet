//! The bars of a run that was measured.
//!
//! ```text
//! on the CPU   mm       from its call to its return
//! on a GPU     mm       from the begin of its first kernel to the end of its last one: the call returns before
//!              view     no kernel, so no bar. It is where the last value that it reads is made
//! ```

use super::run::{At, Span};
use moonlet_follow::seen::Step;
use moonlet_follow::trace::{Ran, Times};

const SECOND: f64 = 1e9;

pub(super) struct Drawn {
    /// Begin and end of every step, in seconds.
    steps: Vec<Vec<(f64, f64)>>,
    /// How it was measured.
    pub(super) said: String,
}

impl Drawn {
    pub(super) fn of(times: &Times, steps: &[Vec<Step>]) -> Drawn {
        let on_gpu = times.steps.iter().flatten().flatten().any(|r| r.kernels.is_some());
        let of_rank = |(ran, own): (&Vec<Option<Ran>>, &Vec<Step>)| {
            let mut out: Vec<(f64, f64)> = vec![];
            for (r, step) in ran.iter().zip(own) {
                let span = r.and_then(|r| r.work.or(if on_gpu { r.kernels } else { Some(r.called) }));
                // a step reads only what came before it, or itself
                let made = step.reads.iter().filter_map(|(k, _)| out.get(*k)).map(|s| s.1).fold(0.0, f64::max);
                out.push(span.map_or((made, made), |s| (s.begin as f64 / SECOND, s.end as f64 / SECOND)));
            }
            out
        };
        let what = if on_gpu { "A bar is as long as the kernels of the operation ran, and an operation without a kernel has none." } else { "A bar goes from the call of an operation to its return." };
        let clocks = match times.apart {
            _ if steps.len() < 2 => String::new(),
            None => " The clocks of the ranks are taken for the same, and nothing speaks against it.".into(),
            Some(why) => format!(" Each rank begins at 0 with its own first operation, and times of two ranks cannot be compared: {why}."),
        };
        Drawn { steps: times.steps.iter().zip(steps).map(of_rank).collect(), said: format!("Measured by torch.profiler in another run of the program, without the recording. {what}{clocks}") }
    }

    /// Of one line, for each of its ranks.
    pub(super) fn line(&self, steps: &[At]) -> Vec<Span> {
        steps.iter().map(|(r, k)| self.steps[*r][*k]).zip(steps).map(|((a, b), (r, _))| (a, b, vec![*r])).collect()
    }
}
