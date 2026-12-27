//! When the operations of a log ran, from `torch.profiler` in another run of the same program, without the log: writing it takes time.
//!
//! ```text
//! rank0.rec:         aten::mm(self=%0, mat2=%1) -> …    aten::silu(self=%2) -> …
//! rank0.trace.json:  aten::matmul 0 … 9 µs, which calls aten::mm 1 … 8 µs    aten::silu 12 … 13 µs
//! ```
//!
//! Either every operation of the log is found in the trace, with the same arguments and in the same order, or there is an error. Two runs that
//! differ only in the numbers inside of the tensors look the same here.

mod pair;
mod read;
mod work;

use std::collections::{HashMap, HashSet};
use std::fmt;
use moonlet::counted;
use crate::log::{Event, Log};
use crate::seen::{Seen, Step};
use read::Trace;
use thiserror::Error;

/// In nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub begin: i64,
    pub end: i64,
}

/// When an operation ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ran {
    /// When the program called it.
    pub called: Span,
    /// From the begin of its first kernel to the end of its last one. `None` if it did nothing on a GPU, and for communication.
    pub kernels: Option<Span>,
    /// Of communication: from the call, or from the first copy if a GPU has the tensor, to the end of the work.
    pub work: Option<Span>,
}

/// When a run did what its log says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Times {
    /// For every step of [`Seen::steps`]. `None` for what is no operation, such as an input.
    pub steps: Vec<Vec<Option<Ran>>>,
    /// `None`: the times of all ranks count from the first operation of any of them, if the clocks of the ranks are the same. Nothing speaks
    /// against it, which is no proof. Otherwise each rank counts from its own first operation.
    pub apart: Option<Apart>,
}

/// Why the times of two ranks cannot be compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Apart {
    Hosts,
    /// A rank was done with something that needs all ranks before the last one began.
    Meeting,
}

impl fmt::Display for Apart {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Apart::Hosts => "the ranks ran on several computers",
            Apart::Meeting => "a rank is done with a collective before another one begins it, so their clocks differ",
        })
    }
}

/// A trace that is not of the run that the log is of.
#[derive(Debug, Error)]
#[error("{file} does not have the times of rank {rank}: {reason}")]
pub struct Error {
    pub file: String,
    pub rank: usize,
    pub reason: Box<Reason>,
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Reason {
    #[error("it is not what `export_chrome_trace` of `torch.profiler` writes: {why}")]
    NoTrace { why: String },
    #[error("it has no shapes\n  help: make it with `torch.profiler.profile(record_shapes=True)`")]
    NoShapes,
    #[error("it does not say which rank it is from\n  help: make it after `init_process_group`")]
    NoRank,
    #[error("it is from rank {rank} of {ranks}")]
    OtherRank { rank: usize, ranks: usize },
    #[error("line {line} of the recording is {op}, and there the trace has {trace}")]
    Other { line: usize, op: String, trace: String },
    #[error("line {line} of the recording is {op} with `{name} = {log}`, and in the trace it is `{trace}`")]
    Argument { line: usize, op: String, name: String, log: String, trace: String },
    #[error("line {line} of the recording is {op}, and the trace has nothing more")]
    Less { line: usize, op: String },
    #[error("the recording ends, and the trace goes on with {trace}")]
    More { trace: String },
    /// Of a call that communicates.
    #[error("when the communication of `{op}` ran cannot be told: the trace has {} of work between this call and the next one, and it has to be one", counted(*.found, "piece"))]
    Work { op: String, found: usize },
    #[error("the communication of `{op}` was not done when the trace ended\n  help: wait for it before the profiler ends")]
    Open { op: String },
    #[error("the communication ran on NCCL, which cannot be read here yet, only gloo")]
    Nccl,
}

/// For the logs that `seen` is from, the times in the traces. Both are a name for errors and a text for each rank, in the order of the ranks.
pub fn times(logs: &[(String, String)], seen: &Seen, traces: &[(String, String)]) -> Result<Times, crate::Error> {
    // pairs of real numbers in the place of complex ones are not what PyTorch did
    let mut own = logs.iter().map(|(file, text)| Log::parse(file, text)).collect::<Result<Vec<_>, _>>()?;
    own.sort_by_key(|l| l.rank);
    let logs = Log::all(logs, Some(traces.len()))?;
    let traces = traces.iter().enumerate().map(|(r, (file, text))| Trace::parse(file, text, r, logs.len())).collect::<Result<Vec<_>, _>>()?;
    let mut steps = own.iter().zip(&traces).zip(logs.iter().zip(&seen.steps)).map(|((own, t), (l, s))| Ok::<_, Error>(of_steps(l, s, &of_rank(own, t)?))).collect::<Result<Vec<_>, _>>()?;
    let hosts: HashSet<_> = traces.iter().filter_map(|t| t.host.as_deref()).collect();
    let apart = if hosts.len() > 1 { Some(Apart::Hosts) } else { ends_early(seen, &steps).then_some(Apart::Meeting) };
    let first = |steps: &[Option<Ran>]| steps.iter().flatten().map(Ran::first).min();
    let firsts: Vec<Option<i64>> = steps.iter().map(|s| first(s)).collect();
    let earliest = firsts.iter().flatten().min().copied();
    for (own, steps) in firsts.iter().zip(&mut steps) {
        let zero = if apart.is_some() { *own } else { earliest }.unwrap_or(0);
        steps.iter_mut().flatten().for_each(|r| r.earlier(zero));
    }
    Ok(Times { steps, apart })
}

/// The operations become steps in their order. Between them there can be others, for tensors that the log does not explain.
fn of_steps(log: &Log, steps: &[Step], ran: &HashMap<usize, Ran>) -> Vec<Option<Ran>> {
    let is_call = |e: &Event| matches!(e, Event::Op { .. } | Event::Begin { .. });
    let mut lines = log.events.iter().zip(&log.lines).filter(|(e, _)| is_call(e)).map(|(_, line)| line);
    steps.iter().map(|s| if s.what.contains("::") { ran.get(lines.next()?).copied() } else { None }).collect()
}

/// By the line of the log.
fn of_rank(log: &Log, trace: &Trace) -> Result<HashMap<usize, Ran>, Error> {
    let error = |reason: Reason| Error { file: trace.file.clone(), rank: log.rank, reason: reason.into() };
    let pairs = pair::pair(log, trace)?;
    // a functional collective, `_c10d_functional::all_reduce`, calls the one that has the work
    let talk = |k: usize| (k..trace.calls[k].end).find(|k| trace.calls[*k].name.starts_with("c10d::")).unwrap_or(k);
    let is_talk = |event: usize| matches!(log.events[event], Event::Begin { .. });
    let talks: Vec<usize> = pairs.iter().filter(|((event, ..), _)| is_talk(*event)).filter_map(|p| p.1).map(talk).collect();
    if !talks.is_empty() && trace.uses_nccl {
        return Err(error(Reason::Nccl));
    }
    let mut ran = HashMap::new();
    for ((event, line, _), k) in &pairs {
        let Some(k) = *k else { continue };
        let (call, is_talk) = (&trace.calls[k], is_talk(*event));
        let kernels = trace.calls[k..call.end].iter().flat_map(|c| &c.kernels);
        let kernels = kernels.copied().reduce(|a, b| Span { begin: a.begin.min(b.begin), end: a.end.max(b.end) }).filter(|_| !is_talk);
        let work = is_talk.then(|| work::span(trace, &talks, talk(k))).transpose().map_err(error)?;
        ran.insert(*line, Ran { called: call.span, kernels, work });
    }
    Ok(ran)
}

impl Ran {
    fn first(&self) -> i64 {
        [Some(self.called), self.kernels, self.work].iter().flatten().map(|s| s.begin).min().unwrap_or(0)
    }

    fn earlier(&mut self, by: i64) {
        for s in [Some(&mut self.called), self.kernels.as_mut(), self.work.as_mut()].into_iter().flatten() {
            (s.begin, s.end) = (s.begin - by, s.end - by);
        }
    }
}

/// Of these, nobody has the result before all have come. The one who sends in a broadcast can go on alone.
const NEEDS_ALL: [&str; 4] = ["all_reduce", "all_gather", "all_to_all", "reduce_scatter"];

/// Whether a rank was done with a collective before another one began it.
fn ends_early(seen: &Seen, steps: &[Vec<Option<Ran>>]) -> bool {
    let mut met: HashMap<usize, (i64, i64)> = HashMap::new();
    for (step, ran) in seen.steps.iter().flatten().zip(steps.iter().flatten()) {
        if let Some(s) = &step.shared
            && let (Some(n), Some(work)) = (s.meeting, ran.and_then(|r| r.work))
            && NEEDS_ALL.iter().any(|name| s.name.starts_with(name))
        {
            let (last, done) = met.entry(n).or_insert((i64::MIN, i64::MAX));
            (*last, *done) = ((*last).max(work.begin), (*done).min(work.end));
        }
    }
    met.values().any(|(last, done)| done < last)
}
