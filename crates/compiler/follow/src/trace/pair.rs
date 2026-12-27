//! Which operation of a trace is which one of a log.
//!
//! ```text
//! the log              the trace
//! aten::t              aten::linear
//! aten::mm               aten::t            the first one
//! aten::silu             aten::matmul
//!                          aten::mm         the second one. What it calls is not looked at
//!                      aten::silu           the third one
//! ```
//!
//! The order alone decides which two are compared, so each has to have a partner: one operation more or less, and nothing after it is known.

use moonlet::code;
use serde_json::Value;
use crate::log::{Arg, Call, Event, Log};
use super::read::{Called, Given, Trace};
use super::{Error, Reason};

/// An operation of a log: the event, the line of the file, and the call.
pub(super) type Line<'a> = (usize, usize, &'a Call);

/// What a log has under another name than a trace, and how many arguments the two have in common.
const SAME: [(&str, &str, usize); 3] = [
    // a `reshape` takes this short way, but not if something watches the operations, as a log does
    ("aten::_reshape_alias", "aten::view", 2),
    // the log is read with one name for `a | b` and `a.__or__(b)`
    ("aten::__or__", "aten::bitwise_or", 2),
    ("aten::__and__", "aten::bitwise_and", 2),
];

/// These give back the tensor that they got if nothing is to be done. Then a log has no line for them.
const NOTHING: [&str; 7] = ["aten::to", "aten::type_as", "aten::resolve_conj", "aten::resolve_neg", "aten::contiguous", "aten::detach_", "detach_"];

/// A log has this one after a functional collective. It computes nothing, and PyTorch does not call it if nothing watches.
const WRAP: &str = "_c10d_functional::_wrap_tensor_autograd";

/// `torch.tensor([1, 2])` ends with this. A log does not have the tensor that is made for it before.
const FRESH: &str = "aten::lift_fresh";

const BARRIER: &str = "c10d::barrier";

/// For each operation of the log, the number of the one in the trace. `None` for one that a trace never has.
pub(super) fn pair<'a>(log: &'a Log, trace: &Trace) -> Result<Vec<(Line<'a>, Option<usize>)>, Error> {
    let line = |(k, e): (usize, &'a Event)| match e {
        Event::Op { call, .. } | Event::Begin { call, .. } => Some((k, log.lines[k], call)),
        _ => None,
    };
    let lines: Vec<Line> = log.events.iter().enumerate().filter_map(line).collect();
    // the program can have some of its own, and those are in both
    let more = trace.calls.iter().filter(|c| c.name == BARRIER).count() > lines.iter().filter(|l| l.2.op == BARRIER).count();
    let mut pairs = Pairs { calls: &trace.calls, lines: &lines, found: vec![] };
    let first = if more { after_barrier(&trace.calls) } else { 0 };
    let done = pairs.all(first, trace.calls.len());
    pairs.unwatched();
    let done = done.and_then(|()| match lines.get(pairs.found.len()) {
        Some(l) => Err(Reason::Less { line: l.1, op: shown(l.2) }),
        None => Ok(()),
    });
    let found = pairs.found;
    done.map_err(|reason| Error { file: trace.file.clone(), rank: log.rank, reason: reason.into() })?;
    Ok(lines.iter().copied().zip(found).collect())
}

/// A barrier at the beginning lets the ranks begin together. It is where the trace is made and not in the program, so the log does not have it.
fn after_barrier(calls: &[Called]) -> usize {
    match calls {
        // the tensor that the barrier is called with
        [empty, barrier, ..] if empty.name == "aten::empty" && barrier.name == BARRIER => barrier.end,
        [barrier, ..] if barrier.name == BARRIER => barrier.end,
        _ => 0,
    }
}

struct Pairs<'a> {
    calls: &'a [Called],
    lines: &'a [Line<'a>],
    found: Vec<Option<usize>>,
}

impl Pairs<'_> {
    /// Those from `k` to `end`, without what they call.
    fn all(&mut self, mut k: usize, end: usize) -> Result<(), Reason> {
        while k < end {
            self.one(k)?;
            k = self.calls[k].end;
        }
        Ok(())
    }

    /// Skips the lines that a trace does not have.
    fn unwatched(&mut self) {
        while self.lines.get(self.found.len()).is_some_and(|l| l.2.op == WRAP) {
            self.found.push(None);
        }
    }

    /// `aten::empty`, perhaps `aten::to`, and then `aten::lift_fresh`
    fn is_for_fresh(&self, k: usize) -> bool {
        let next = |k: usize| self.calls.get(self.calls[k].end).map(|c| (self.calls[k].end, c.name.as_str()));
        let made = if let Some((to, "aten::to")) = next(k) { next(to) } else { next(k) };
        self.calls[k].name == "aten::empty" && made.is_some_and(|m| m.1 == FRESH)
    }

    fn one(&mut self, k: usize) -> Result<(), Reason> {
        let call = &self.calls[k];
        if call.name != WRAP {
            self.unwatched();
        }
        let line = self.lines.get(self.found.len());
        if line.is_some_and(|l| l.2.op == FRESH) && self.is_for_fresh(k) {
            return Ok(());
        }
        if let Some((_, at, l)) = line
            && let Some(common) = common(&call.name, &l.op)
        {
            if let Some((name, log, trace)) = differs(l, call, common) {
                return Err(Reason::Argument { line: *at, op: shown(l), name, log, trace });
            }
            self.found.push(Some(k));
            return Ok(());
        }
        let before = self.found.len();
        let inside = self.all(k + 1, call.end);
        if self.found.len() > before {
            return inside;
        }
        // the log has no lines for what this calls either, so the error names this one
        if inside.is_ok() && NOTHING.contains(&call.name.as_str()) {
            return Ok(());
        }
        let trace = call.to_string();
        Err(match line {
            Some((_, line, l)) => Reason::Other { line: *line, op: shown(l), trace },
            None => Reason::More { trace },
        })
    }
}

/// How many arguments to compare, or `None` for another operation.
fn common(trace: &str, log: &str) -> Option<usize> {
    if trace == log {
        return Some(usize::MAX);
    }
    SAME.iter().find(|s| (s.0, s.1) == (trace, log)).map(|s| s.2)
}

/// `` `aten::mm` at model.py:12 ``
fn shown(call: &Call) -> String {
    if call.place.is_empty() { code(&call.op) } else { format!("`{}` at {}", call.op, call.place) }
}

impl std::fmt::Display for Called {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let dims: Vec<String> = self.args.iter().filter(|a| a.is_tensor()).map(|a| a.dims.to_string()).collect();
        write!(f, "`{}`", self.name)?;
        if dims.is_empty() { Ok(()) } else { write!(f, " of {}", dims.join(" and ")) }
    }
}

impl Given {
    fn is_tensor(&self) -> bool {
        !matches!(self.kind.as_str(), "" | "Scalar" | "ScalarList")
    }
}

/// The first argument that is not the same: its name, and what it is in the log and in the trace.
fn differs(line: &Call, call: &Called, common: usize) -> Option<(String, String, String)> {
    let (own, given) = (&line.args, &call.args);
    // a log leaves out three that stand next to each other: `layout`, `device` and `pin_memory`
    let left_out = given.len().saturating_sub(own.len());
    let first = if common == usize::MAX && left_out > 0 { own.iter().position(|(n, _)| n == "dtype").map_or(0, |k| k + 1) } else { own.len() };
    let at = |k: usize| if k < first { k } else { k + left_out };
    own.iter().enumerate().take(common).find_map(|(k, (name, arg))| {
        let (log, trace) = unlike(arg, given.get(at(k))?)?;
        Some((name.clone(), log, trace))
    })
}

/// Both as text, if they are surely not the same. A trace does not have everything: of `other=0.5` it can have only that there is a number.
fn unlike(arg: &Arg, given: &Given) -> Option<(String, String)> {
    let dims = |shape: &[usize]| Value::from(shape.to_vec());
    match arg {
        Arg::Tensor { tensor, .. } => {
            let other = |kind: &&str| *kind != tensor.dtype;
            if given.dims != dims(&tensor.shape) || dtype(&given.kind).as_ref().is_some_and(other) {
                return Some((format!("{} {:?}", tensor.dtype, tensor.shape), format!("{} {}", dtype(&given.kind).unwrap_or(&given.kind), given.dims)));
            }
            None
        }
        Arg::List(all) if all.iter().any(|a| a.tensor().is_some()) => {
            // a list with a `None` in it has no shapes in a trace
            let shapes: Option<Vec<Value>> = all.iter().map(|a| a.tensor().map(|t| dims(&t.shape))).collect();
            let shapes = shapes.map(Value::from).filter(|s| given.dims.as_array().is_some_and(|d| !d.is_empty()) && *s != given.dims)?;
            Some((shapes.to_string(), given.dims.to_string()))
        }
        Arg::Number(n) => {
            let text = given.text.parse::<f64>().ok()?;
            (text != *n && !(text.is_nan() && n.is_nan())).then(|| (n.to_string(), given.text.clone()))
        }
        Arg::Bool(b) => {
            let text = match given.text.as_str() { "True" => true, "False" => false, _ => return None };
            (text != *b).then(|| (b.to_string(), text.to_string()))
        }
        Arg::List(all) => {
            let numbers: Vec<f64> = all.iter().map(|a| a.number()).collect::<Option<_>>()?;
            let text = given.text.strip_prefix('[')?.strip_suffix(']')?;
            let texts: Vec<f64> = text.split(',').map(str::trim).filter(|t| !t.is_empty()).map(|t| t.parse().ok()).collect::<Option<_>>()?;
            (texts != numbers).then(|| (format!("{numbers:?}"), given.text.clone()))
        }
        Arg::None => given.is_tensor().then(|| ("none".into(), format!("{} {}", given.kind, given.dims))),
        Arg::Text(_) | Arg::Other(_) => None,
    }
}

/// `None` for one that is not known here.
fn dtype(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "float" => "float32",
        "double" => "float64",
        "c10::Half" => "float16",
        "c10::BFloat16" => "bfloat16",
        "long int" => "int64",
        "int" => "int32",
        "c10::complex<float>" => "complex64",
        "c10::complex<double>" => "complex128",
        "bool" => "bool",
        "unsigned char" => "uint8",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use test_case::test_case;

    fn given(kind: &str, dims: Value, text: &str) -> Given {
        Given { kind: kind.into(), dims, text: text.into() }
    }

    /// The arguments of `f(…)` in a log against one of a trace.
    #[test_case("%0:float32[2]&0", given("double", json!([2]), "") => true; "another type")]
    #[test_case("%0:float8_e4m3fn[2]&0", given("c10::Float8", json!([2]), "") => false; "a type that is not known here")]
    #[test_case("[%0:float32[2]&0, none]", given("", json!([]), "") => false; "a list without shapes")]
    #[test_case("[%0:float32[2]&0]", given("TensorList", json!([[3]]), "") => true; "another shape in a list")]
    #[test_case("0", given("Scalar", json!([]), "1") => true; "another number")]
    #[test_case("0.5", given("Scalar", json!([]), "0.5") => false; "the same number")]
    #[test_case("0.5", given("double", json!([]), "") => false; "a number that is not said")]
    #[test_case("true", given("Scalar", json!([]), "False") => true; "another truth")]
    #[test_case("[2, -1]", given("ScalarList", json!([]), "[2, -1]") => false; "the same numbers")]
    #[test_case("[2]", given("ScalarList", json!([]), "[2, 1]") => true; "more numbers")]
    #[test_case("none", given("float", json!([2]), "") => true; "a tensor for nothing")]
    #[test_case("none", given("", json!([]), "") => false; "nothing for nothing")]
    fn unlikes(arg: &str, given: Given) -> bool {
        let log = Log::parse("", &format!("moonlet recording 1\nrank 0 of 1\naten::f(a={arg}) -> none @ f.py:1\n")).unwrap();
        let Event::Op { call, .. } = &log.events[0] else { panic!("{:?}", log.events) };
        unlike(&call.args[0].1, &given).is_some()
    }

    #[test_case("aten::mm", "aten::mm" => Some(usize::MAX); "the same")]
    #[test_case("aten::_reshape_alias", "aten::view" => Some(2); "the short way")]
    #[test_case("aten::view", "aten::_reshape_alias" => None; "not the other way round")]
    fn commons(trace: &str, log: &str) -> Option<usize> {
        common(trace, log)
    }
}
