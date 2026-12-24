//! Reads the file that `export_chrome_trace` of `torch.profiler` writes.

use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;
use super::{Error, Reason, Span};

/// What one rank did, by the clock of its computer.
#[derive(Debug, Clone)]
pub(super) struct Trace {
    pub(super) file: String,
    pub(super) host: Option<String>,
    /// Of the thread that runs the program, each before those that it calls.
    pub(super) calls: Vec<Called>,
    pub(super) works: Vec<Work>,
    pub(super) uses_nccl: bool,
    /// When the profiler was told to stop. What is still going on then is cut off a little later.
    pub(super) end: i64,
}

/// An operation, which can call others.
#[derive(Debug, Clone)]
pub(super) struct Called {
    pub(super) name: String,
    pub(super) args: Vec<Given>,
    pub(super) span: Span,
    /// The number of the first one after it that it does not call.
    pub(super) end: usize,
    /// Those that it started itself, and not in an operation that it calls.
    pub(super) kernels: Vec<Span>,
}

/// An argument.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Given {
    /// `float` for a tensor. Empty for `None`, and for what is not written down.
    pub(super) kind: String,
    /// `[2, 3]`, or `[[2, 3], [4]]` for a list of tensors.
    pub(super) dims: Value,
    /// `[2, -1]` or `True`. Empty for a tensor.
    pub(super) text: String,
}

/// What another thread did for a collective.
#[derive(Debug, Clone)]
pub(super) struct Work {
    /// `all_reduce`
    pub(super) name: String,
    pub(super) span: Span,
    /// Between the GPU and the memory of the computer.
    pub(super) copies: Vec<Span>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct File {
    trace_events: Vec<Event>,
    #[serde(default)]
    base_time_nanoseconds: i64,
    #[serde(default, rename = "record_shapes")]
    shapes: Value,
    #[serde(rename = "distributedInfo")]
    group: Option<Group>,
    #[serde(rename = "host_name")]
    host: Option<String>,
}

#[derive(Deserialize)]
struct Group {
    rank: usize,
    world_size: usize,
}

#[derive(Deserialize)]
struct Event {
    ph: String,
    #[serde(default)]
    cat: String,
    #[serde(default)]
    name: String,
    /// A number, or a word for some lines that are not of the program.
    #[serde(default)]
    tid: Value,
    /// In microseconds.
    #[serde(default)]
    ts: f64,
    #[serde(default)]
    dur: f64,
    #[serde(default)]
    args: Args,
}

#[derive(Default, Deserialize)]
struct Args {
    #[serde(rename = "External id")]
    id: Option<u64>,
    #[serde(default, rename = "Input Dims")]
    dims: Vec<Value>,
    #[serde(default, rename = "Input type")]
    kinds: Vec<String>,
    #[serde(default, rename = "Concrete Inputs")]
    texts: Vec<String>,
}

impl Event {
    fn span(&self, base: i64) -> Span {
        let at = |us: f64| base + (us * 1000.0).round() as i64;
        Span { begin: at(self.ts), end: at(self.ts + self.dur) }
    }

    fn holds(&self, other: &Event) -> bool {
        self.tid == other.tid && self.ts <= other.ts && other.ts + other.dur <= self.ts + self.dur
    }
}

const GPU: [&str; 3] = ["kernel", "gpu_memcpy", "gpu_memset"];
const GLOO: &str = "gloo:";

impl Trace {
    /// `rank` of `ranks` is the one whose trace this should be.
    pub(super) fn parse(file: &str, text: &str, rank: usize, ranks: usize) -> Result<Trace, Error> {
        let error = |reason: Reason| Error { file: file.into(), rank, reason: reason.into() };
        let read: File = serde_json::from_str(text).map_err(|e| error(Reason::NoTrace { why: e.to_string() }))?;
        match read.group {
            Some(g) if (g.rank, g.world_size) != (rank, ranks) => return Err(error(Reason::OtherRank { rank: g.rank, ranks: g.world_size })),
            None if ranks > 1 => return Err(error(Reason::NoRank)),
            _ => {}
        }
        if !matches!(&read.shapes, Value::Number(n) if n.as_i64() != Some(0)) && read.shapes != Value::Bool(true) {
            return Err(error(Reason::NoShapes));
        }
        let base = read.base_time_nanoseconds;
        let mut events: Vec<Event> = read.trace_events.into_iter().filter(|e| e.ph == "X").collect();
        // of two that begin together, the longer one calls the other
        events.sort_by(|a, b| a.ts.total_cmp(&b.ts).then(b.dur.total_cmp(&a.dur)));
        let mut kernels: HashMap<u64, Vec<Span>> = HashMap::new();
        for e in events.iter().filter(|e| GPU.contains(&e.cat.as_str())) {
            if let Some(id) = e.args.id {
                kernels.entry(id).or_default().push(e.span(base));
            }
        }
        let mut of = |e: &Event| e.args.id.and_then(|id| kernels.remove(&id)).unwrap_or_default();
        let (ops, others): (Vec<Event>, Vec<Event>) = events.into_iter().partition(|e| e.cat == "cpu_op");
        let works = others.iter().filter(|e| e.cat == "user_annotation");
        let works = works.filter_map(|w| {
            let copies = ops.iter().filter(|o| w.holds(o)).flat_map(&mut of).collect();
            Some(Work { name: w.name.strip_prefix(GLOO)?.into(), span: w.span(base), copies })
        });
        let works = works.collect();
        let main = ops.first().map(|e| e.tid.clone());
        let mut calls: Vec<Called> = vec![];
        let mut open: Vec<(usize, f64)> = vec![];
        for e in ops.into_iter().filter(|e| Some(&e.tid) == main.as_ref()) {
            while let Some((k, _)) = open.pop_if(|(_, end)| *end <= e.ts) {
                calls[k].end = calls.len();
            }
            open.push((calls.len(), e.ts + e.dur));
            let (span, kernels) = (e.span(base), of(&e));
            let mut texts = e.args.texts.into_iter();
            let args = e.args.kinds.into_iter().zip(e.args.dims).map(|(kind, dims)| Given { kind, dims, text: texts.next().unwrap_or_default() });
            calls.push(Called { args: args.collect(), name: e.name, span, end: 0, kernels });
        }
        for (k, _) in open {
            calls[k].end = calls.len();
        }
        let uses_nccl = others.iter().any(|e| e.name.starts_with("nccl:"));
        let end = others.iter().filter(|e| e.cat == "Trace").map(|e| e.span(base).end).max().unwrap_or(i64::MAX);
        Ok(Trace { file: file.into(), host: read.host, calls, works, uses_nccl, end })
    }
}
