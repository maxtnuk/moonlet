//! The calls of functions that stand for one instruction of the system. What happens between the beginning and the end of a call is its inside. It is
//! not compared, but it has to be one: it reads only the arguments, and writes and sends nothing.
//!
//! ```text
//! call 0 op::rule(q=%1, g=%2)          here %1 and %2 must be what a line of the system reads
//! aten::mul(self=%1, other=%2) -> %3   the inside
//! called 0 -> [%3]                     from here on %3 is the result of the line, if nothing was wrong inside
//! ```
//!
//! If the system does not have the instruction, the inside is compared like everything else. So one log can also be compared with a model that writes
//! the function out.

use moonlet::{code, codes};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::rc::Rc;
use moonlet::ops::AxisRule;
use crate::compute::{Lost, Proof};
use crate::compute::Step;
use crate::compute::stands::{Given, Stood, unsaid};
use crate::compute::uneven::{Span, Uneven};
use crate::log::{Arg, Call, Event, Tensor};
use crate::log::ops::Stand;
use crate::replay::Node;
use crate::run::{Finding, Run, State};
use crate::run::found::{Found, Kind};
use crate::system::chains::Reader;

pub(super) struct Inside {
    given: Given,
    /// What its only tensor is, if that is a piece of another size than those of the other ranks.
    rows: Option<Uneven>,
    /// The tensors that it may read: its arguments, and what it made.
    own: HashSet<usize>,
    /// The memory that was there before. A write to any other can be seen by nobody else.
    before: HashSet<usize>,
    /// The first thing that no instruction does.
    trouble: Option<Lost>,
}

/// What is said of the calls that matched, for each function.
#[derive(Default)]
pub(super) struct Calls {
    /// By the instruction and the function.
    pub(super) said: BTreeMap<(String, String), Vec<Way>>,
    /// For each instruction the order of the axes in each operand and result.
    order: BTreeMap<String, Vec<Vec<&'static str>>>,
    /// How often each rank did each line.
    lines: BTreeMap<(usize, usize), usize>,
}

/// The axes and settings with which ranks called a function, and these ranks.
type Way = (String, BTreeSet<usize>);

/// So many ways to call a function are in the notes.
const SHOWN: usize = 4;

impl Calls {
    /// Whether the axes that the instruction names come in the same order as in the calls before.
    fn fits(&mut self, op: &str, order: Vec<Vec<&'static str>>) -> bool {
        let before = self.order.entry(op.into()).or_insert_with(|| order.clone());
        before.iter().zip(&order).all(|(a, b)| {
            let common = |x: &[&'static str], y: &[&'static str]| {
                let mut all: Vec<&'static str> = x.iter().copied().filter(|k| y.contains(k)).collect();
                all.dedup();
                all
            };
            common(a, b) == common(b, a)
        })
    }
}

impl<'a> Run<'a> {
    pub(super) fn call(&mut self, r: usize, call: &Call) {
        if !self.program.has(call.stands_for()) {
            return;
        }
        let rank = &self.ranks[r];
        let tensors: Vec<&Rc<Tensor>> = call.args.iter().flat_map(|(_, a)| a.tensors()).map(|t| t.0).collect();
        let known = call.args.iter().filter_map(|(n, a)| Some((n.clone(), rank.read(a.tensor()?, &call.place, self.program, Reader::Other))));
        let rows = match (&tensors[..], tensors.first().and_then(|t| rank.step(t))) {
            ([_], Some(Step::Uneven(u))) => Some(*u),
            _ => None,
        };
        let inside = Inside {
            rows,
            given: Given { call: call.clone(), tensors: known.collect() },
            own: tensors.iter().map(|t| t.id).collect(),
            before: rank.memory.keys().copied().chain(tensors.iter().map(|t| t.memory)).collect(),
            trouble: None,
        };
        self.ranks[r].inside = Some(inside);
    }

    /// Looks at an event before it is followed, whether an instruction can have it inside.
    pub(super) fn look_inside(&mut self, r: usize, event: &Event) {
        let rank = &mut self.ranks[r];
        let Some(inside) = &mut rank.inside else { return };
        let call = &inside.given.call;
        let f = rank.log.stands.iter().find(|s| s.op == call.stands_for()).map_or("a function".to_string(), |s| code(&s.function));
        let trouble = match event {
            Event::Begin { call, .. } => Some((format!("{f}, which communicates"), &call.place)),
            Event::Waited { .. } | Event::Asked { .. } => Some((format!("{f}, which waits for communication"), &call.place)),
            Event::Op { call, out } => {
                let shares = call.op.starts_with("torch::");
                // the numbers of the text are a tensor that nothing else has
                let made = call.op == "aten::lift_fresh";
                let read = call.args.iter().flat_map(|(_, a)| a.tensors()).any(|(t, _)| !made && !inside.own.contains(&t.id));
                let written = call.written().iter().any(|t| inside.before.contains(&t.memory));
                inside.own.extend(out.tensors().into_iter().map(|t| t.0.id));
                let what = if shares {
                    Some("which gives cells to another library")
                } else if read {
                    Some("which reads a tensor that is none of its arguments")
                } else if written {
                    Some("which writes to a tensor that was there before")
                } else {
                    None
                };
                what.map(|what| (format!("{f}, {what}"), &call.place))
            }
            _ => None,
        };
        if let (Some((why, place)), None) = (trouble, &inside.trouble) {
            inside.trouble = Some(Lost::new(false, why, place));
        }
    }

    /// What a collective inside of a function gives, which no line of the system is known to be.
    pub(super) fn inside_of(&self, r: usize) -> Option<Lost> {
        self.ranks[r].inside.as_ref()?.trouble.clone()
    }

    pub(super) fn called(&mut self, r: usize, out: Option<&Arg>) {
        let rank = &mut self.ranks[r];
        let (Some(inside), Some(out)) = (rank.inside.take(), out) else { return };
        let call = &inside.given.call;
        let Some(stand) = rank.log.stands.iter().find(|s| s.op == call.stands_for()).cloned() else { return };
        let outs: Vec<Rc<Tensor>> = out.tensors().into_iter().map(|t| t.0.clone()).collect();
        let args: Vec<usize> = call.args.iter().flat_map(|(_, a)| a.tensors()).map(|t| t.0.id).collect();
        let old = outs.iter().any(|t| args.contains(&t.id) || !inside.own.contains(&t.id));
        let twice = outs.iter().enumerate().any(|(k, t)| outs[..k].iter().any(|u| u.id == t.id));
        let lost = |why: &str| Lost::new(false, format!("`{}`, which {why}", stand.function), &call.place);
        let mut rows = None;
        let stood = match &inside.trouble {
            Some(e) => Err(e.clone()),
            None if old => Err(lost("gives a tensor that was there before")),
            None if twice => Err(lost("gives one tensor twice")),
            None => match (&inside.rows, &outs[..]) {
                (Some(u), [out]) if let Some(s) = self.stood_for_rows(&stand, &inside.given, u, out) => s.map(|(s, u)| {
                    rows = Some(u);
                    s
                }),
                _ => self.program.stood(&stand, &inside.given, &outs.iter().map(|t| &**t).collect::<Vec<_>>()),
            },
        };
        let stood = stood.and_then(|s| {
            if self.calls.fits(&stand.op, s.order.clone()) { Ok(s) } else { Err(lost("was called before with its axes in another order")) }
        });
        match stood {
            Ok(s) => {
                let (given, gave) = s.said.split_at(s.said.len() - s.results.len());
                let with: Vec<String> = given.iter().cloned().chain(call.settings()).collect();
                let way = format!("{}, and gave {}", codes(with), gave.iter().map(code).collect::<Vec<_>>().join(" and "));
                let more = outs.len() - s.results.len();
                let way = if more > 0 { format!("{way}, and {more} more that the plan does not have") } else { way };
                let ways = self.calls.said.entry((stand.op.clone(), format!("{} ({})", stand.function, stand.place))).or_default();
                match ways.iter_mut().find(|w| w.0 == way) {
                    Some(w) => _ = w.1.insert(r),
                    None => ways.push((way, [r].into())),
                }
                *self.calls.lines.entry((r, s.line)).or_default() += 1;
                outs.iter().skip(s.results.len()).for_each(|t| self.ranks[r].put(t, State::Lost(lost(&format!("gives this besides what `{}` gives", stand.op)))));
                if let Some(u) = rows {
                    // what the function gives for the zeros after the end is not known
                    let node = if u.span.zero { self.rows_known(&u) } else { None };
                    let rank = &mut self.ranks[r];
                    rank.put(&outs[0], State::from(u.plain()));
                    node.and_then(|n| rank.nodes.insert(outs[0].id, n));
                    return;
                }
                for (t, p) in outs.iter().zip(s.results) {
                    let node = p.sums.is_empty().then(|| self.node(Node::Known(p.clone())));
                    let rank = &mut self.ranks[r];
                    rank.put(t, State::Is(self.program.alike(vec![p])));
                    node.and_then(|n| rank.nodes.insert(t.id, n));
                }
            }
            // what the operations inside of the function gave says no more than this
            Err(e) => outs.iter().for_each(|t| self.ranks[r].put(t, State::Lost(e.clone()))),
        }
    }

    /// What a function gives that gets 25 of 49 rows, if the instruction can have the rows on several devices: then it computes each row for itself,
    /// and gives these rows of its result.
    fn stood_for_rows(&self, stand: &Stand, given: &Given, u: &Uneven, out: &Tensor) -> Option<Result<(Stood, Uneven), Lost>> {
        let whole = u.whole.as_ref().ok()?;
        let given = Given { call: given.call.clone(), tensors: given.tensors.iter().map(|(n, _)| (n.clone(), Ok(whole.clone()))).collect() };
        // where the operand has them, if the result can have them in several dimensions
        let dims = std::iter::once(u.dim).chain((0..out.shape.len()).filter(|d| *d != u.dim));
        let mut why = None;
        let mut ways = dims.filter(|d| out.shape.get(*d) == Some(&u.span.len)).filter_map(|dim| {
            let mut all = out.clone();
            all.shape[dim] = u.span.size;
            let s = match self.program.stood(stand, &given, &[&all]) {
                Ok(s) => s,
                Err(e) => {
                    why.get_or_insert(e);
                    return None;
                }
            };
            let line = &self.program.lines[s.line];
            let [p] = &s.results[..] else { return None };
            let span = Span::new(u.span.start, u.span.len, u.span.size, false);
            let own = Uneven { whole: Ok(self.program.alike(vec![p.clone()])), dim, span, why: u.why.clone() };
            let axis = own.axis(p)?;
            let same = line.axis(axis)?.rule == AxisRule::Keep && whole.iter().any(|x| line.reads.contains(&x.of) && u.axis(x) == Some(axis));
            same.then_some((s, own))
        });
        let first = ways.next();
        // 3 of 5 rows with 3 columns: the function could have turned them
        let several = first.is_some() && ways.next().is_some();
        drop(ways);
        let Some(first) = first else { return why.map(|e| Err(u.why.because_of(e))) };
        Some(if several { Err(unsaid(stand, 0, 1, out, &first.0.results[0].dims, &given.call.place)) } else { Ok(first) })
    }

    /// Whether a rank did a line more often than the system. Then its calls are not one for each line, and it could have written out another line.
    pub(super) fn called_again(&self) -> bool {
        self.calls.lines.iter().any(|((r, line), n)| *n > self.program.lines[*line].on[*r])
    }

    /// Functions that were to stand for an instruction, and did not.
    pub(super) fn never_called(&mut self, r: usize) {
        let log = &self.ranks[r].log;
        let calls = |op: &str| log.calls_of(op);
        let never = log.stands.iter().filter(|s| calls(&s.op) == 0 && self.program.lines_of(&s.op, r) > 0);
        let all: Vec<String> = never.map(|s| format!("`{}` was never called: `ops=` has `{}` ({}) for it", s.op, s.function, s.place)).collect();
        all.into_iter().for_each(|text| self.say(false, r, "", text));
    }

    /// Functions for instructions that the system does not have, so that their inside was compared. It can be another name.
    pub(super) fn compared_too(&mut self) {
        let all: BTreeSet<String> = self.ranks.iter().flat_map(|r| &r.log.stands).filter(|s| !self.program.has(&s.op)).map(|s| {
            format!("the plan does not have `{}`, for which `ops=` has `{}`, so the inside of `{}` was compared too", s.op, s.function, s.function)
        }).collect();
        for text in all {
            if self.found.is_empty() {
                self.notes.insert(text);
            } else {
                self.found.push(Found { proof: Proof::Open, kind: Kind::Other, finding: Finding { sure: false, ranks: (0..self.ranks.len()).collect(), place: String::new(), text, shapes: vec![], notes: vec![], help: None } });
            }
        }
    }

    /// What the answer rests on, and what is good to know of it.
    pub(super) fn conditions(&self) -> (Vec<String>, Vec<String>) {
        let name = |function: &str| function.split(" (").next().unwrap_or(function).to_string();
        let said = &self.calls.said;
        let conditions = said.keys().map(|(op, f)| format!("`{op}` is what `{}` computes", name(f))).collect();
        let notes = said.iter().map(|((_, f), ways)| {
            let one = |(way, ranks): &Way| {
                let of = if ranks.len() == self.ranks.len() { String::new() } else { format!("on rank {} ", ranks.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(" ")) };
                format!("{of}with {way}")
            };
            let more = if ways.len() > SHOWN { format!("; and in {} other ways", ways.len() - SHOWN) } else { String::new() };
            let place = &f[name(f).len()..];
            format!("the inside of `{}`{place} was not compared. It was called {}{more}", name(f), ways.iter().take(SHOWN).map(one).collect::<Vec<_>>().join("; and "))
        });
        (conditions, notes.collect())
    }
}

#[cfg(test)]
mod tests {
    use crate::run::tests::told;
    use test_case::test_case;

    /// `s` is a sum over both chips, and `q` is divided along `head`, which the function does not need whole.
    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

op rule q{*, tok, kd}, g{*, tok} → {*, tok, kd}

program
  chip:ld1: load q ← ext → q : {head:4/chip, tok:6, kd:5} f32
  chip:ld2: load a ← ext → a : {tok:6, k:8/chip} f32
  chip:ld3: load k ← ext → k : {head:4/chip, tok:6, kd:5} f32
  chip:sum1: sum a[tok, k/chip] over=k → s.p : {tok:6} f32 +chip  after(chip:ld2)
  nvswitch:ar1: all_reduce s.p group=chip op=sum order=[0 1] → s : {tok:6} f32 ^  after(chip:sum1)
  chip:e1: rule q[head/chip, tok, kd], s[tok] tok=tok kd=kd → y : {head:4/chip, tok:6, kd:5} f32  after(chip:ld1, nvswitch:ar1)
  chip:e2: rule k[head/chip, tok, kd], s[tok] tok=tok kd=kd → z : {head:4/chip, tok:6, kd:5} f32  after(chip:ld3, nvswitch:ar1)
  chip:e3: add y[head/chip, tok, kd], z[head/chip, tok, kd] → r : {head:4/chip, tok:6, kd:5} f32  after(chip:e1, chip:e2)
  return r
";

    /// Up to the calls: %1 and %2 are `q` and `k`, and %5 is `s`.
    const HEAD: &str = "\
input q %1:float32[2,6,5]&1 at [{h},0,0]
input a %0:float32[6,4]&0 at [0,{a}]
input k %2:float32[2,6,5]&2 at [{h},0,0]
aten::sum(self=%0, dim=[1], keepdim=false, dtype=none) -> %3:float32[6]&3 @ f.py:1
";
    const REDUCE: &str = "begin 0 c10d::allreduce_(tensors=[%3]) group 0 [0,1] reduce sum @ f.py:2\nwaited 0\n";
    const FIRST: &str = "call 0 op::rule(q=%1, g=%3, n=64) @ f.py:3\naten::mul(self=%1, other=%1) -> %6:float32[2,6,5]&6 @ g.py:1\ncalled 0 -> [%6, none]\n";
    const SECOND: &str = "call 1 op::rule(q=%2, g=%3, n=64) @ f.py:4\naten::sin(self=%2) -> %7:float32[2,6,5]&7 @ g.py:1\ncalled 1 -> %7\n";
    const TAIL: &str = "aten::add(self=%6, other=%7, alpha=1) -> %8:float32[2,6,5]&8 @ f.py:5\nresult %8\nfinished\n";

    fn said_of(system: &str, axes: &str, change: &dyn Fn(usize, String) -> String) -> String {
        let log = |r: usize| {
            let head = HEAD.replace("{h}", &(2 * r).to_string()).replace("{a}", &(4 * r).to_string());
            let text = change(r, [&head, REDUCE, FIRST, SECOND, TAIL].concat());
            (format!("{r}"), format!(r#"moonlet recording 1
rank {r} of 2
op rule f g.py:1{axes}
{text}"#))
        };
        told(system, &[log(0), log(1)])
    }

    const MATCHES: &str = "matches, if `rule` is what `f` computes; the inside of `f` (g.py:1) was not compared. It was called with `q[head, tok, kd]`, `g[tok]`, `n=64`, and gave `[head, tok, kd]`";

    #[test]
    fn two_calls() {
        assert_eq!(said_of(SYSTEM, "", &|_, t| t), MATCHES);
        // in the other order
        assert_eq!(said_of(SYSTEM, "", &|_, t| t.replace(&[FIRST, SECOND].concat(), &[SECOND, FIRST].concat())), MATCHES);
        let one = said_of(SYSTEM, "", &|r, t| if r == 1 { t.replacen("n=64", "n=32", 1) } else { t });
        assert!(one.starts_with("matches, if `rule` is what `f` computes; ") && one.contains("on rank 1 with `q[head, tok, kd]`, `g[tok]`, `n=32`, and gave"), "{one}");
    }

    #[test_case("[head, tok, kd]" => MATCHES; "the names of the system")]
    #[test_case("[head, kd, tok]" => "unclear: rank 0 1, f.py:3: the result of `rule` has another shape than `ops=` says\n  result   [2, 6, 5]\n               ^  ^\n  ops=     [head:2, kd:5, tok:6]\n                    ^^^^  ^^^^^\n  note: the result `r` at f.py:5 comes from this"; "another order")]
    #[test_case("[tok, kd]" => "unclear: rank 0 1, f.py:3: `ops=` leaves out the axis `head` of the result of `rule`\n  ops=   [tok, kd]\n  plan   {head, tok, kd}\n          ^^^^\n  note: the result `r` at f.py:5 comes from this"; "one is left out")]
    #[test_case("[heads, tok, kd]" => "unclear: rank 0 1, f.py:3: the result of `rule` has no axis `heads`, which `ops=` gives it\n  ops=   [heads, tok, kd]\n          ^^^^^\n  plan   {head, tok, kd}\n  note: the result `r` at f.py:5 comes from this"; "a name that is not there")]
    #[test_case("[head, tok, kd] [tok]" => "unclear: rank 0 1, f.py:3: `ops=` has the axes of 2 results of `f`, which gives 1\n  note: the result `r` at f.py:5 comes from this"; "two results")]
    fn said_axes(axes: &str) -> String {
        said_of(SYSTEM, &format!(" {axes}"), &|_, t| t.replace("result %8", "result %8 @ f.py:5"))
    }

    // what goes in is wrong
    #[test_case(REDUCE, "" => "different: rank 0 1, f.py:3: `rule` of `s.p`, before the ranks added up their parts\n  note: the result `r` comes from this; rank 0 1: never does `nvswitch:ar1`: `all_reduce` of `s.p`"; "a sum that is not added up")]
    #[test_case(SECOND, "call 1 op::rule(q=%6, g=%3, n=64) @ f.py:4\naten::sin(self=%6) -> %7:float32[2,6,5]&7 @ g.py:1\ncalled 1 -> %7\n" => "different: rank 0 1, f.py:4: `rule` of `y` for `q`, and `q` or `k` in the plan\n  note: the result `r` comes from this"; "another value")]
    #[test_case("q=%1, g=%3", "q=%3, g=%1" => "unclear: rank 0 1, f.py:3: `rule` of `s` for `q`, and `q` or `k` in the plan, which are the values of the plan in another order\n  note: the result `r` comes from this"; "in another order")]
    #[test_case(FIRST, "aten::mul(self=%1, other=0.5) -> %9:float32[2,6,5]&9 @ f.py:3\ncall 0 op::rule(q=%9, g=%3) @ f.py:3\naten::mul(self=%9, other=%9) -> %6:float32[2,6,5]&6 @ g.py:1\ncalled 0 -> %6\n" => "unclear: rank 0 1, f.py:3: `scale by=0.5` of `q`, which the plan does not compute\n  note: the result `r` comes from this"; "half of it, which the function could undo")]
    // what no instruction does
    #[test_case("aten::mul(self=%1, other=%1)", "aten::mul(self=%1, other=%2)" => "unclear: rank 0 1, g.py:1: `f`, which reads a tensor that is none of its arguments\n  note: the result `r` comes from this"; "it reads something else")]
    #[test_case("aten::mul(self=%1, other=%1)", "aten::mul_(self=!%1, other=2) -> %1 @ g.py:2\naten::mul(self=%1, other=%1)" => "unclear: rank 0 1, g.py:2: `f`, which writes to a tensor that was there before\n  note: the result `r` comes from this"; "it writes to an argument")]
    #[test_case("aten::mul(self=%1, other=%1)", "begin 1 c10d::allreduce_(tensors=[%1]) group 0 [0,1] reduce sum @ g.py:3\nwaited 1\naten::mul(self=%1, other=%1)" => "unclear: rank 0 1, g.py:3: `all_reduce` of something else than the plan has: `f`, which communicates; rank 0 1, g.py:3: `f`, which communicates\n  note: the result `r` comes from this"; "it communicates")]
    #[test_case("aten::mul(self=%1, other=%1)", "begin 1 c10d::_reduce_scatter_base_(output_tensor=%9:float32[1,6,5]&9, input_tensor=%1) group 0 [0,1] reduce sum @ g.py:3\nwaited 1\naten::mul(self=%1, other=%1)" => "unclear: rank 0 1, g.py:3: `reduce_scatter` of something else than the plan has: `f`, which communicates; rank 0 1, g.py:3: `f`, which communicates\n  note: the result `r` comes from this"; "it communicates in another way")]
    #[test_case("aten::mul(self=%1, other=%1)", "begin 1 c10d::broadcast_(tensors=[%1], root_rank=0, root_tensor=0) group 0 [0,1] @ g.py:3\nwaited 1\naten::mul(self=%1, other=%1)" => "unclear: rank 0, g.py:3: `broadcast` of something else than the plan has: `f`, which communicates; rank 0 1, g.py:3: `f`, which communicates\n  note: the result `r` comes from this"; "it hands something out")]
    #[test_case("called 0 -> [%6, none]", "called 0 -> [%1, none]\naten::mul(self=%1, other=%1) -> %6 @ f.py:3" => "unclear: rank 0 1, f.py:3: `f`, which gives a tensor that was there before\n  note: the result `r` comes from this"; "it gives an argument")]
    #[test_case("called 0 -> [%6, none]", "aten::exp(self=%1) -> %9:float32[2,6,5]&9 @ g.py:1\ncalled 0 -> [%9, %6]" => "unclear: rank 0 1, f.py:3: `f`, which gives this besides what `rule` gives\n  note: the result `r` comes from this"; "a result that the system does not have")]
    #[test_case("called 0 -> [%6, none]", "called 0 -> [%6, %6]" => "unclear: rank 0 1, f.py:3: `f`, which gives one tensor twice\n  note: the result `r` comes from this"; "one twice")]
    #[test_case("q=%1, g=%3", "q=%1, g=%3, more=[%2]" => "unclear: rank 0 1, f.py:3: `f` also got tensors for `more`, which `rule` does not have\n  note: the result `r` comes from this"; "one argument more")]
    #[test_case("q=%1, g=%3", "q=%1" => "unclear: rank 0 1, f.py:3: `f` got no tensor for `g` of `rule`. The operands need the names of its arguments\n  note: the result `r` comes from this"; "one argument less")]
    fn wrong(from: &str, to: &str) -> String {
        let said = said_of(SYSTEM, "", &|_, t| {
            assert!(t.contains(from), "{t}");
            t.replacen(from, to, 1)
        });
        // not where the result is, which is the same for all
        said.replace("rank 0 1: the result is not r: ", "")
    }

    #[test]
    fn what_is_not_sure() {
        // it could be right to add up the results
        let linear = SYSTEM.replace("→ {*, tok, kd}\n", "→ {*, tok, kd} linear g\n");
        let said = said_of(&linear, "", &|_, t| t.replace(REDUCE, ""));
        assert!(!said.contains("different: rank 0 1: the result") && said.contains("before the ranks added up their parts"), "{said}");
        // a value that is this one but for a number, which the function could undo
        let twice = SYSTEM.replace("  return r\n", "  chip:e4: scale q[head/chip, tok, kd] by=2 → d : {head:4/chip, tok:6, kd:5} f32  after(chip:ld1)\n  return r, d\n");
        let make = "aten::mul(self=%1, other=2) -> %9:float32[2,6,5]&9 @ f.py:3\n";
        let ends = |t: String| t.replace("result %8\n", "result %8\nresult %9\n");
        assert!(said_of(&twice, "", &|_, t| ends(t.replace(FIRST, &(make.to_owned() + FIRST)))).starts_with("matches, if "));
        let said = said_of(&twice, "", &|_, t| ends(t.replace(FIRST, &(make.to_owned() + &FIRST.replace("%1", "%9")))));
        assert_eq!(said, "unclear: rank 0 1, f.py:3: `rule` of `d` for `q`, and `q` or `k` in the plan\n  note: the result `r` comes from this");
    }

    #[test]
    fn the_same_axes_in_every_call() {
        let turned = r#"aten::transpose(self=%2, dim0=1, dim1=2) -> %9:float32[2,5,6]&2 @ f.py:4
call 1 op::rule(q=%9, g=%3, n=64) @ f.py:4
aten::sin(self=%9) -> %10:float32[2,5,6]&7 @ g.py:1
aten::transpose(self=%10, dim0=1, dim1=2) -> %7:float32[2,6,5]&7 @ g.py:1
called 1 -> %7
"#;
        let said = said_of(SYSTEM, "", &|_, t| t.replace(SECOND, turned));
        assert_eq!(said, "unclear: rank 0 1, f.py:4: `f`, which was called before with its axes in another order\n  note: the result `r` comes from this");
    }

    /// `rule(q, s)` as a program could write it. Nothing says that it is another formula.
    const WRITTEN: &str = "aten::mul(self=%1, other=%1) -> %6:float32[2,6,5]&6 @ f.py:3\n";

    #[test_case("called 0 raised\n", &[FIRST] => "matches"; "tried again")]
    #[test_case("called 0 raised\n", &[WRITTEN] => "unclear"; "written out after an error")]
    #[test_case("", &[WRITTEN] => "unclear"; "one is written out")]
    #[test_case("", &[WRITTEN, SECOND] => "unclear"; "one twice and the other written out")]
    fn other_ways(raised: &str, instead: &[&str]) -> String {
        let begun = if raised.is_empty() { String::new() } else { ["call 0 op::rule(q=%1, g=%3, n=64) @ f.py:3\n", raised].concat() };
        said_of(SYSTEM, "", &|_, t| t.replace(FIRST, &(begun.clone() + &instead.concat()))).split([',', ':']).next().unwrap().into()
    }

    #[test]
    fn never_called() {
        let said = said_of(SYSTEM, "", &|_, t| t.replace(FIRST, WRITTEN).replace(SECOND, "aten::sin(self=%2) -> %7:float32[2,6,5]&7 @ f.py:4\n"));
        assert!(said.starts_with("unclear: ") && said.contains("`rule` was never called: `ops=` has `f` (g.py:1) for it"), "{said}");
    }

    /// The function is written out in the system, and the log says that it stands for an instruction.
    #[test_case("silu", "silu" => "matchesthe plan does not have `rule`, for which `ops=` has `f`, so the inside of `f` was compared too"; "the same")]
    #[test_case("silu", "exp" => "different"; "another one")]
    fn written_out_in_the_system(system: &str, run: &str) -> String {
        let system = format!(r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{t:4}} f32 ^
  chip:e1: {system} x[t] → y : {{t:4}} f32 ^  after(chip:ld1)
  return y
"#);
        let log = format!(r#"moonlet recording 1
rank 0 of 1
op rule f g.py:1
input x %0:float32[4]&0 at [0]
call 0 op::rule(x=%0) @ f.py:1
aten::{run}(self=%0) -> %1:float32[4]&1 @ g.py:1
called 0 -> %1
result %1
finished
"#);
        told(&system, &[("0".into(), log)]).split(':').next().unwrap().into()
    }

    #[test]
    fn a_part_of_an_axis_that_it_needs_whole() {
        // `q` and `k` are divided along `tok` in the run, as the system loads them, and it gathers them first
        let system = SYSTEM.replace("{head:4/chip, tok:6, kd:5}", "{tok:6/chip, kd:5}").replace("[head/chip, tok, kd]", "[tok, kd]");
        let system = ["q", "k"].iter().enumerate().fold(system, |s, (n, x)| {
            let ag = format!("  nvswitch:ag{n}: all_gather {x} group=chip axis=tok order=[0 1] → {x}.all : {{tok:6, kd:5}} f32 ^  after(chip:ld{})\n", 2 * n + 1);
            s.replace("  chip:e1:", &(ag + "  chip:e1:")).replace(&format!("rule {x}["), &format!("rule {x}.all["))
        });
        let system = system.replacen("after(chip:ld1, nv", "after(nvswitch:ag0, nv", 1).replacen("after(chip:ld3, nv", "after(nvswitch:ag1, nv", 1);
        let system = ["y", "z", "r"].iter().fold(system, |s, x| s.replace(&format!("→ {x} : {{tok:6/chip, kd:5}} f32"), &format!("→ {x} : {{tok:6, kd:5}} f32 ^")));
        let gather = "begin 1 c10d::_allgather_base_(output_tensor=%9:float32[6,5]&9, input_tensor=%8) group 0 [0,1] @ f.py:6\nwaited 1\nresult %9";
        let run = |r: usize, t: String| t.replace("[2,6,5]", "[3,5]").replace(&format!("at [{},0,0]", 2 * r), &format!("at [{},0]", 3 * r)).replace("result %8", gather);
        let said = said_of(&system, "", &run);
        assert!(said.starts_with("different: ") && said.contains("`rule` of a piece of `q` along `tok`, which it needs whole\n  note: the "), "{said}");
    }

    /// One chip has `r = mix(a, b)` with an operand of each kind of mistake that the system above has no place for.
    fn mixed(dtype: &str, text: &str) -> String {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

op mix a{*, tok, c}, b{*, tok, c} n=number → {*, tok, c}

program
  chip:ld1: load a ← ext → a : {h:4/chip, tok:3, c:3} f32
  chip:ld2: load b ← ext → b : {h:4/chip, tok:3, c:3} f32
  chip:ld3: load w ← ext → w : {h:4/chip, tok:3, c:3} f32
  nvswitch:ag1: all_gather w group=chip axis=h order=[0 1] → all : {h:4, tok:3, c:3} f32 ^  after(chip:ld3)
  chip:e1: mix a[h/chip, tok, c], b[h/chip, tok, c] tok=tok c=c n=7 → r : {h:4/chip, tok:3, c:3} f32  after(chip:ld1, chip:ld2)
  chip:e2: mix a[h/chip, tok, c], w[h/chip, tok, c] tok=tok c=c n=7 → u : {h:4/chip, tok:3, c:3} f32  after(chip:ld1, chip:ld3)
  return r, u, all
"#;
        let log = |r: usize| {
            let at = 2 * r;
            let head = format!(r#"input a %0:float32[2,3,3]&0 at [{at},0,0]
input b %1:float32[2,3,3]&1 at [{at},0,0]
input w %9:float32[2,3,3]&9 at [{at},0,0]
begin 0 c10d::_allgather_base_(output_tensor=%2:float32[4,3,3]&2, input_tensor=%9) group 0 [0,1] @ f.py:1
waited 0
aten::narrow(self=%2, dim=0, start={at}, length=2) -> %3:float32[2,3,3]&2 @ f.py:1
aten::narrow(self=%2, dim=0, start={}, length=2) -> %4:float32[2,3,3]&2 @ f.py:1
"#, 2 - at);
            let (axes, text) = text.split_once('|').unwrap();
            let inside = |k: usize| format!("aten::sin(self=%1) -> %{k}:{dtype}[2,3,3]&{k} @ g.py:1");
            (format!("{r}"), format!(r#"moonlet recording 1
rank {r} of 2
op mix f g.py:1{axes}
{head}call 0 op::mix(a=%0, b=%1, n=7) @ f.py:2
{}
called 0 -> %5
call 1 op::{text} @ f.py:3
aten::sin(self=%0) -> %6:{dtype}[2,3,3]&6 @ g.py:1
called 1 -> %6
result %5
result %6
result %2
finished
"#, inside(5)))
        };
        let said = told(system, &[log(0), log(1)]);
        said.split("; ").next().unwrap().split(". It was").next().unwrap().replace("rank 0 1: the result is not `u`: ", "")
    }

    #[test_case(" [h, tok, c]|mix(a=%0, b=%3, n=7)" => "matches, if `mix` is what `f` computes"; "right")]
    #[test_case(" [h, tok, c]|mix(a=%3, b=%0, n=7)" => "unclear: rank 0 1, f.py:3: `mix` of `w` for `a`, and `a` in the plan, which are the values of the plan in another order\n  note: the result `u` comes from this"; "another order")]
    #[test_case(" [h, tok, c]|mix(a=%0, b=%4, n=7)" => "different: rank 0 1, f.py:3: `mix` of different pieces of `h` in `a` and `b`\n  note: the result `u` comes from this"; "another piece")]
    #[test_case(" [h, tok, c]|mix(a=%0, b=%3, n=8)" => "different: rank 0 1, f.py:3: `mix` with `n=8`, and `n=7` in the plan\n  note: the result `u` comes from this"; "another number")]
    #[test_case(" [h, tok, c]|mix(a=%0, b=%3)" => "unclear: rank 0 1, f.py:3: `mix`, which does not say its `n`: `f` has no argument with this name\n  note: the result `u` comes from this"; "a number that is not said")]
    fn two_operands(text: &str) -> String {
        mixed("float32", text)
    }

    #[test]
    fn what_comes_out() {
        let said = mixed("float64", " [h, tok, c]|mix(a=%0, b=%3, n=7)");
        assert!(said.contains("`f` gives `f64`, and `mix` has `f32` in the plan"), "{said}");
        let said = mixed("float32", "|mix(a=%0, b=%3, n=7)");
        assert!(said.contains("the sizes do not say which axes the result of `f` has\n  result   [2, 3, 3]\n  note: the result `r` comes from this"), "{said}");
    }

    /// Two chips that do other lines: only one has the function.
    #[test]
    fn on_one_rank() {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

op rule q{*, tok} → {*, tok}

program
  chip:ld1: load x ← ext → x : {t:4} f32 @chip:0
  chip:e1: rule x[t] tok=t → y : {t:4} f32 @chip:0  after(chip:ld1)
  chip:ld2: load w ← ext → w : {t:4} f32 @chip:1
  chip:e2: silu w[t] → z : {t:4} f32 @chip:1  after(chip:ld2)
  return y, z
"#;
        let log = |r: usize, text: &str| (format!("{r}"), format!(r#"moonlet recording 1
rank {r} of 2
op rule f g.py:1
{text}finished
"#));
        let first = r#"input x %0:float32[4]&0 at [0]
call 0 op::rule(x=%0) @ f.py:1
aten::exp(self=%0) -> %1:float32[4]&1 @ g.py:1
called 0 -> %1
result %1
"#;
        let second = |op: &str| log(1, &format!("input w %0:float32[4]&0 at [0]\naten::{op}(self=%0) -> %1:float32[4]&1 @ f.py:2\nresult %1\n"));
        assert_eq!(told(system, &[log(0, first), second("silu")]), "matches, if `rule` is what `f` computes; the inside of `f` (g.py:1) was not compared. It was called on rank 0 with `q[t]`, and gave `[t]`");
        assert!(told(system, &[log(0, first), second("exp")]).starts_with("different: "));
    }

    /// Two ranks have 3 and 2 of the 5 rows of `x`, and call the function with them. `A` to `B` are the rows of a rank, `N` how many, and `M` how many
    /// are missing to 3.
    const OWN: &str = "aten::slice(self=%0, dim=0, start=A, end=B, step=1) -> %1:float32[N,4]&0 @ f.py:1; ";
    const CALL: &str = "call 0 op::rule(x=%1) @ f.py:2; aten::sin(self=%1) -> %2:float32[N,4]&2 @ g.py:1; called 0 -> %2; ";
    const PADDED: &str = "aten::constant_pad_nd(self=%1, pad=[0, 0, 0, M], value=0.0) -> %3:float32[3,4]&3 @ f.py:1; call 0 op::rule(x=%3) @ f.py:2; aten::sin(self=%3) -> %2:float32[3,4]&2 @ g.py:1; called 0 -> %2; ";
    const TURNED: &str = "aten::t(self=%1) -> %3:float32[4,N]&0 @ f.py:1; call 0 op::rule(x=%3) @ f.py:2; aten::sin(self=%3) -> %4:float32[4,N]&4 @ g.py:1; called 0 -> %4; aten::t(self=%4) -> %2:float32[N,4]&4 @ f.py:3; ";
    const SUM: &str = "aten::sum(self=%2, dim=[0], keepdim=false, dtype=none) -> %9:float32[4]&9 @ f.py:4; begin 0 c10d::allreduce_(tensors=[%9]) group 0 [0,1] reduce sum @ f.py:5; waited 0; ";
    const ALL: &str = "begin 0 c10d::allgather_(output_tensors=[[%6:float32[3,4]&6, %7:float32[3,4]&7]], input_tensors=[%2]) group 0 [0,1] @ f.py:5; waited 0; aten::cat(tensors=[%6, %7], dim=0) -> %8:float32[6,4]&8 @ f.py:6; aten::slice(self=%8, dim=0, start=0, end=5, step=1) -> %9:float32[5,4]&8 @ f.py:6; ";

    #[test_case("x{*} → {*}", &[OWN, CALL, SUM], "", "" => "matches"; "each cell for itself")]
    #[test_case("x{*, k} → {*, k}", &[OWN, CALL, SUM], "", "" => "matches"; "each row for itself")]
    #[test_case("x{*} → {*}", &[OWN, TURNED, SUM], "", "" => "matches"; "the rows as columns")]
    #[test_case("x{*} → {*}", &[OWN, CALL, "aten::t(self=%3) -> %2:float32[N,4]&5 @ f.py:3; ", SUM], "aten::sin(self=%1) -> %2:float32[N,4]&2 @ g.py:1; called 0 -> %2", "aten::sin(self=%1) -> %5:float32[N,4]&5 @ g.py:1; aten::t(self=%5) -> %3:float32[4,N]&5 @ g.py:1; called 0 -> %3" => "matches"; "a function that turns them")]
    #[test_case("x{*} → {*}", &[OWN, PADDED, ALL], "", "" => "matches"; "zeros after the end, which are cut off after a gather")]
    #[test_case("x{*} → {*}", &[OWN, PADDED, SUM], "", "" => "unclear"; "a sum over what the function gives for zeros")]
    #[test_case("x{*} → {*}", &[OWN, CALL, SUM], "start=A, end=B", "start=0, end=N" => "unclear"; "the first rows on both ranks")]
    #[test_case("x{*} → {*}", &[OWN, CALL, SUM], "sum(self=%2", "sum(self=%1" => "unclear"; "the sum of what went in")]
    #[test_case("x{*} → {*}", &[OWN, CALL, SUM], "call 0", "aten::mul(self=%1, other=2) -> %5:float32[N,4]&5 @ f.py:1; call 0" => "matches"; "something that nothing reads")]
    #[test_case("x{*} → {*}", &[OWN, "aten::mul(self=%1, other=2) -> %5:float32[N,4]&5 @ f.py:1; ", CALL, SUM], "op::rule(x=%1) @ f.py:2; aten::sin(self=%1)", "op::rule(x=%5) @ f.py:2; aten::sin(self=%5)" => "unclear"; "twice the rows, which the function could undo")]
    #[test_case("x{*} → {*}", &[OWN, CALL, SUM], "called 0 -> %2; ", "called 0 -> %2; aten::mul_(self=!%2, other=2) -> %2 @ f.py:3; " => "unclear"; "twice what the function gives")]
    #[test_case("x{*} → {*}", &[OWN, "aten::exp(self=%1) -> %5:float32[N,4]&5 @ f.py:1; ", CALL, SUM], "aten::sin(self=%1)", "aten::add(self=%1, other=%5, alpha=1)" => "unclear"; "the function reads something else")]
    // the numbers of an instruction that is known can be computed
    #[test_case("exp", &[OWN, CALL, SUM], "", "" => "matches"; "a known instruction")]
    #[test_case("exp", &[OWN, CALL, SUM], "called 0 -> %2; ", "called 0 -> %2; aten::mul_(self=!%2, other=2) -> %2 @ f.py:3; " => "different"; "twice what a known instruction gives")]
    #[test_case("exp", &[OWN, PADDED, SUM], "", "" => "unclear"; "a sum over what a known instruction gives for zeros")]
    #[test_case("exp", &[OWN, PADDED, SUM], "begin 0 c10d::allreduce_(tensors=[%9])", "aten::sub_(self=!%9, other=M, alpha=1) -> %9 @ f.py:4; begin 0 c10d::allreduce_(tensors=[%9])" => "unclear"; "the exp of a zero, taken off again")]
    fn rows_of_several_sizes(def: &str, run: &[&str], from: &str, to: &str) -> String {
        let whole = if def.contains('k') { " k=k" } else { "" };
        let (op, def) = if def.contains('{') { ("rule", format!("op rule {def}\n\n")) } else { (def, String::new()) };
        let end = if run.contains(&ALL) {
            "  nvswitch:ag1: all_gather a group=chip axis=t order=[0 1] → y.g : {t:5▹6, k:4} f32 ^  after(chip:e1)\n  chip:tr1: trim y.g axis=t → y : {t:5, k:4} f32 ^  after(nvswitch:ag1)\n"
        } else {
            "  chip:e2: sum a[t/chip, k] over=t → y.p : {k:4} f32 +chip  after(chip:e1)\n  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {k:4} f32 ^  after(chip:e2)\n"
        };
        let system = format!(r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

{def}program
  chip:ld1: load x ← ext → x : {{t:5, k:4}} f32 ^
  chip:pd1: pad x axis=t 5→6 → x.s : {{t:5▹6/chip, k:4}} f32  after(chip:ld1)
  chip:e1: {op} x.s[t/chip, k]{whole} → a : {{t:5▹6/chip, k:4}} f32  after(chip:pd1)
{end}  return y
"#);
        let text = run.concat();
        assert!(text.contains(from), "{text}");
        let text = text.replace(from, to).replace("op::rule", &format!("op::{op}"));
        let log = |r: usize| {
            let own = text.replace("start=A", &format!("start={}", 3 * r)).replace("end=B", &format!("end={}", 3 + 2 * r)).replace("end=N", &format!("end={}", 3 - r)).replace("[N,", &format!("[{},", 3 - r)).replace(",N]", &format!(",{}]", 3 - r)).replace("0, M]", &format!("0, {r}]")).replace("other=M", &format!("other={r}"));
            (format!("{r}"), format!(r#"moonlet recording 1
rank {r} of 2
op {op} f g.py:1
input x %0:float32[5,4]&0 at [0,0]
{}result %9 @ f.py:7
finished
"#, own.replace("; ", "\n")))
        };
        let said = told(&system, &[log(0), log(1)]);
        said.split([':', ',']).next().unwrap().to_string()
    }

    /// The reason is the line that does something else, as for equal pieces, and not the cut. `x.sin()` is the function.
    #[test_case("`matmul` of `x` and `w`, which the plan does not compute", "aten::t(self=%1) -> %7:float32[4,N]&0 @ f.py:1; "; "without the function")]
    #[test_case("`scale by=2.0` of `a`, which the plan does not compute", "CALLaten::mul(self=%2, other=2) -> %6:float32[N,4]&6 @ f.py:3; aten::t(self=%6) -> %7:float32[4,N]&6 @ f.py:1; "; "twice the result")]
    #[test_case("`rule` of `a` for `x`, and `x` in the plan", "CALLcall 1 op::rule(x=%2) @ f.py:3; aten::sin(self=%2) -> %6:float32[N,4]&6 @ g.py:1; called 1 -> %6; aten::t(self=%6) -> %7:float32[4,N]&6 @ f.py:1; "; "the function twice")]
    #[test_case("`flip` of cells A to B of `a`, which is not understood here", "CALLaten::flip(self=%2, dims=[0]) -> %6:float32[N,4]&6 @ f.py:3; aten::t(self=%6) -> %7:float32[4,N]&6 @ f.py:1; "; "the rows turned")]
    fn the_line_that_is_another_one(why: &str, steps: &str) {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

op rule x{*} → {*}

program
  chip:ld1: load x ← ext → x : {t:5, k:4} f32 ^
  chip:ld2: load w ← ext → w : {t:5, o:2} f32 ^
  chip:pd1: pad x axis=t 5→6 → x.s : {t:5▹6/chip, k:4} f32  after(chip:ld1)
  chip:pd2: pad w axis=t 5→6 → w.s : {t:5▹6/chip, o:2} f32  after(chip:ld2)
  chip:e1: rule x.s[t/chip, k] → a : {t:5▹6/chip, k:4} f32  after(chip:pd1)
  chip:m1: matmul a[t/chip, k], w.s[t/chip, o] contract=t → y.p : {k:4, o:2} f32 +chip  after(chip:e1, chip:pd2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {k:4, o:2} f32 ^  after(chip:m1)
  return y
"#;
        let own = |text: &str, r: usize| text.replace("CALL", CALL).replace("[N,", &format!("[{},", 3 - r)).replace(",N]", &format!(",{}]", 3 - r)).replace("A to B", &format!("{} to {}", 3 * r, 3 + 2 * r));
        let log = |r: usize| {
            let text = own(steps, r).replace("; ", "\n");
            (format!("{r}"), format!(r#"moonlet recording 1
rank {r} of 2
op rule f g.py:1
input x %1:float32[{n},4]&0 at [{at},0]
input w %3:float32[{n},2]&3 at [{at},0]
{text}aten::mm(self=%7, mat2=%3) -> %9:float32[4,2]&9 @ f.py:3
begin 0 c10d::allreduce_(tensors=[%9]) group 0 [0,1] reduce sum @ f.py:5
waited 0
result %9 @ f.py:7
finished
"#, n = 3 - r, at = 3 * r))
        };
        let said = told(system, &[log(0), log(1)]);
        assert!(said.starts_with(&format!("unclear: rank 0 1, f.py:3: {why}")) || said.starts_with(&format!("unclear: rank 0, f.py:3: {}", own(why, 0))), "{said}");
    }

    /// A rank cuts all 5 rows into 2 and 3, calls the function for each, and joins what it gives.
    #[test_case("x{*} → {*}", "" => "matches"; "each cell for itself")]
    #[test_case("x{*, k} → {*, k}", " k=k" => "matches"; "each row for itself")]
    #[test_case("x{*, t} → {*, t}", " t=t" => "unclear"; "a function that needs all rows at once")]
    fn in_two_calls(def: &str, keys: &str) -> String {
        joined(def, &format!("x[t, k]{keys}"), 4, "x=%N", ["", ""])
    }

    /// The system gives the function the same value twice, and the run something else the second time.
    #[test_case("w=%N" => "unclear"; "twice the same")]
    #[test_case("w=%8" => "unclear"; "another one")]
    fn two_arguments(w: &str) -> String {
        joined("x{*}, w{*} → {*}", "x[t, k], x[t, k]", 4, &format!("x=%N, {w}"), ["", ""])
    }

    /// The rows of a rank with as many columns: 3 of the 5 rows, and 3 columns.
    #[test_case("", "x=%N", ["", ""] => "unclear"; "not said")]
    #[test_case(" [t, k]", "x=%N", ["", ""] => "matches"; "said")]
    fn as_many_columns(axes: &str, args: &str, more: [&str; 2]) -> String {
        joined("x{*} → {*}", "x[t, k]", 3, &format!("{args}|{axes}"), more)
    }

    /// With as many rows as columns the sizes do not say that the function turned what it got, and `ops=` can say it wrongly.
    #[test_case(""; "not said")]
    #[test_case(" [t, k]"; "said wrongly")]
    fn turned_inside(axes: &str) {
        let turn = ["aten::t(self=%3) -> %6:float32[5,2]&3 @ g.py:2\n", "aten::t(self=%4) -> %7:float32[5,3]&4 @ g.py:2\n"];
        assert_eq!(joined("x{*} → {*}", "x[t, k]", 5, &format!("x=%N|{axes}"), turn), "unclear");
    }

    /// `more`: the last steps of the function, which give %6 and %7. Then the columns are joined.
    fn joined(def: &str, reads: &str, k: usize, args: &str, more: [&str; 2]) -> String {
        let (dim, a, b) = if more[0].is_empty() { (0, 3, 4) } else { (1, 6, 7) };
        let (args, axes) = args.split_once('|').unwrap_or((args, ""));
        let args = |n: &str| args.replace('N', n);
        let system = format!(r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

op rule {def}

program
  chip:ld1: load x ← ext → x : {{t:5, k:{k}}} f32 ^
  chip:e1: rule {reads} → y : {{t:5, k:{k}}} f32 ^  after(chip:ld1)
  return y
"#);
        let run = format!(r#"aten::split_with_sizes(self=%0, split_sizes=[2, 3], dim=0) -> [%1:float32[2,{k}]&0, %2:float32[3,{k}]&0] @ f.py:1
aten::exp(self=%1) -> %8:float32[2,{k}]&8 @ f.py:1
call 0 op::rule({}) @ f.py:2
aten::sin(self=%1) -> %3:float32[2,{k}]&3 @ g.py:1
{}called 0 -> %{a}
call 1 op::rule({}) @ f.py:2
aten::sin(self=%2) -> %4:float32[3,{k}]&4 @ g.py:1
{}called 1 -> %{b}
aten::cat(tensors=[%{a}, %{b}], dim={dim}) -> %5:float32[5,{k}]&5 @ f.py:3
"#, args("1"), more[0], args("2"), more[1]);
        let said = told(&system, &[("0".into(), format!(r#"moonlet recording 1
rank 0 of 1
op rule f g.py:1{axes}
input x %0:float32[5,{k}]&0 at [0,0]
{run}result %5 @ f.py:4
finished
"#))]);
        said.split([':', ',']).next().unwrap().to_string()
    }
}
