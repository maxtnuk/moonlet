//! When the communication of a call ran. Another thread does it, and the trace does not say for which call.

use super::read::{Trace, Work};
use super::{Reason, Span};

/// The name that gloo gives to the work of a call.
const NAMES: [(&str, &str); 13] = [
    ("allreduce_", "all_reduce"),
    ("allgather_", "all_gather"),
    ("_allgather_base_", "all_gather"),
    ("allgather_into_tensor_coalesced_", "all_gather"),
    // gloo adds up everything, and takes the piece
    ("_reduce_scatter_base_", "all_reduce"),
    ("reduce_scatter_tensor_coalesced_", "all_reduce"),
    ("reduce_scatter_", "all_reduce"),
    ("alltoall_", "all_to_all"),
    ("alltoall_base_", "all_to_all"),
    ("broadcast_", "broadcast"),
    ("barrier", "barrier"),
    ("send", "send"),
    ("recv_", "recv"),
];

/// The work of the call `calls[k]`, which began after the call and before the next one of `all`. Two calls whose work could be exchanged are not told
/// apart by their order: with several threads, the later one can begin first.
pub(super) fn span(trace: &Trace, all: &[usize], k: usize) -> Result<Span, Reason> {
    let call = &trace.calls[k];
    let from = call.span.begin;
    let next = all.iter().filter(|n| **n > k).map(|n| trace.calls[*n].span.begin).min().unwrap_or(i64::MAX);
    let mut works = trace.works.iter().filter(|w| (from..next).contains(&w.span.begin));
    let (work, more) = (works.next(), works.count());
    let name = NAMES.iter().find(|n| call.name.strip_prefix("c10d::") == Some(n.0)).map(|n| n.1);
    let is_last = next == i64::MAX;
    match work {
        Some(w) if more == 0 && w.span.end > trace.end => Err(Reason::Open { op: call.name.clone() }),
        None if is_last => Err(Reason::Open { op: call.name.clone() }),
        Some(w) if more == 0 && name == Some(w.name.as_str()) => Ok(took(trace, k, w)),
        _ => Err(Reason::Work { op: call.name.clone(), found: more + usize::from(work.is_some()) }),
    }
}

/// On a GPU, the work begins before the GPU has computed what is to be sent, and ends before the last copy. The call itself starts the copy from
/// the GPU, and the work the one back.
fn took(trace: &Trace, k: usize, work: &Work) -> Span {
    let call = &trace.calls[k];
    let copies = trace.calls[k..call.end].iter().flat_map(|c| &c.kernels).chain(&work.copies);
    let begin = copies.clone().map(|c| c.begin).min().unwrap_or(call.span.begin);
    Span { begin, end: copies.map(|c| c.end).chain([work.span.end]).max().unwrap_or(work.span.end) }
}
