//! `moonlet why`: for one line of communication, what the value is like before it, what made it so, and who needs it to be different.
//!
//! All of it is from the types, the axis rules of the instructions and which line reads which value ([`trace`]). It says no more than
//! that: not whether another program would be faster, and also if nobody needs what the line does. With the placement, also which line
//! of it the split goes back to ([`origin`]).

mod origin;
mod trace;

use crate::error::Error;
use crate::show::text::{listed, some, value, wrap};
use crate::sources::Sources;
use moonlet::ops::Kind;
use moonlet::verify::{verify_file, State};
use moonlet::{Axis, Digit, Hop, InstrId, InstrRef, Layer, Name, Placed, SystemFile, Type, ValueName};
use origin::Origin;
use std::path::Path;
use trace::{held, undone, At, End, Held, Lines, Made, Needed, Other, Start, Way};

/// So many lines are named in one place.
const NAMED: usize = 5;
/// The sum of more devices is not written out.
const SHOWN: usize = 4;
/// What stands before the text of an answer.
const LABEL: usize = 13;

/// The answer about the line `id`, as `bus:ar1`, in lines that are at most `w` wide if the names allow it. `placement` is the one that
/// the system was made from.
pub fn run(file: &str, id: &str, w: usize, placement: Option<&Sources>) -> Result<String, Error> {
    let system = SystemFile::parse(file, &crate::read(Path::new(file))?)?;
    sound(&system).map_err(Error::file(file))?;
    let origin = placement.map(|p| Origin::of(p, file, &system)).transpose()?;
    origin.iter().flat_map(|(_, warnings)| warnings).for_each(|w| eprintln!("{w}"));
    let lines = answer(system, id, w, origin.map(|(o, _)| o)).map_err(Error::file(file))?;
    Ok(lines.into_iter().map(|l| l.trim_end().to_string() + "\n").collect())
}

/// Without this, the types say nothing.
fn sound(system: &SystemFile) -> Result<(), Error> {
    let report = verify_file(system)?;
    report.violations.first().map_or(Ok(()), |first| Err(Error::WhyBroken { count: report.violations.len(), first: first.clone().into() }))
}

fn answer(system: SystemFile, id: &str, w: usize, origin: Option<Origin>) -> Result<Vec<String>, Error> {
    let looped = every(&system).into_iter().find(|l| matches!(l.at.id.layer, Some(Layer::Loop(_))) && l.called(id)).map(|l| l.at);
    let system = if system.has_layers() { system.unroll_layers()? } else { system };
    let (section, line) = find(&system, id, looped)?;
    let s = &system.sections[section];
    let levels = system.levels(section)?;
    let order = system.order().into_iter().filter(|(k, _)| *k == section).map(|(_, i)| &s.program.instrs[i]);
    let lines = Lines::new(order, s.returns.as_ref(), &levels);
    let at = lines.all.iter().position(|l| std::ptr::eq(l.placed, line)).expect("it is one of them");
    let asked = Asked { section: s.name(), lines, at, w, origin };
    match line.instr.op.kind() {
        Kind::Send { hops, .. } => Ok(asked.sent(hops)),
        Kind::Move { x, from } => Ok(asked.moved(&system, x, from)),
        Kind::Collective(c) if c.root(&line.instr.op).is_none() => Ok(asked.together()),
        Kind::Collective(_) => Err(Error::WhyRoot { line: line.instr.op.to_string() }),
        Kind::Load { .. } | Kind::Compute | Kind::Loop { .. } => Err(alone(line)),
    }
}

fn alone(p: &Placed) -> Error {
    Error::WhyAlone { line: format!("{}: {}", reference(None, p), p.instr.op) }
}

fn reference(section: Option<&Name>, p: &Placed) -> InstrRef {
    InstrRef { section: section.cloned(), binary: p.binary.clone(), id: p.instr.id.clone() }
}

fn talks(p: &Placed) -> bool {
    matches!(p.instr.op.kind(), Kind::Send { .. } | Kind::Move { .. } | Kind::Collective(_))
}

/// A line of the file.
struct Written<'a> {
    section: usize,
    /// The loops that it is in, the outermost first.
    loops: Vec<&'a InstrId>,
    at: InstrRef,
    placed: &'a Placed,
}

impl Written<'_> {
    /// Whether somebody means this line. The names of the program and of the loops can be left out: `train/lp1/noc:ar1` is also
    /// `train/noc:ar1`, `lp1/noc:ar1` and `noc:ar1`.
    fn called(&self, id: &str) -> bool {
        let (before, name) = id.rsplit_once('/').map_or((None, id), |(b, n)| (Some(b), n));
        if self.own() != name {
            return false;
        }
        let Some(before) = before else { return true };
        let program = self.at.section.as_ref().map(Name::to_string);
        let all: Vec<String> = self.loops.iter().map(|l| l.to_string()).collect();
        (0..=all.len()).any(|k| {
            let loops = &all[k..];
            let with = program.iter().chain(loops).map(String::as_str).collect::<Vec<_>>().join("/");
            (!loops.is_empty() && loops.join("/") == before) || (program.is_some() && with == before)
        })
    }

    fn own(&self) -> String {
        reference(None, self.placed).to_string()
    }

    /// Its name with the program and the loops.
    fn full(&self) -> String {
        let program = self.at.section.iter().map(Name::to_string);
        program.chain(self.loops.iter().map(|l| l.to_string())).chain([self.own()]).collect::<Vec<_>>().join("/")
    }
}

/// All lines, also those inside of loops.
fn every(system: &SystemFile) -> Vec<Written<'_>> {
    fn add<'a>(section: usize, name: Option<&Name>, p: &'a Placed, loops: &[&'a InstrId], out: &mut Vec<Written<'a>>) {
        out.push(Written { section, loops: loops.to_vec(), at: reference(name, p), placed: p });
        let inside = [loops, &[&p.instr.id]].concat();
        p.instr.bodies.iter().flat_map(|b| &b.lines).for_each(|l| add(section, name, l, &inside, out));
    }
    let mut all = vec![];
    for (k, s) in system.sections.iter().enumerate() {
        s.program.instrs.iter().for_each(|p| add(k, s.name(), p, &[], &mut all));
    }
    all
}

/// The program and the line. `looped` is the line that is meant if the loops over layers are not written out.
fn find<'a>(system: &'a SystemFile, id: &str, looped: Option<InstrRef>) -> Result<(usize, &'a Placed), Error> {
    let all = every(system);
    let found: Vec<&Written> = all.iter().filter(|l| l.called(id)).collect();
    match found[..] {
        [l] => return Ok((l.section, l.placed)),
        [] => {}
        _ => return Err(Error::WhySeveral { id: id.to_string(), all: found.iter().map(|l| l.full()).collect::<Vec<_>>().join(", ") }),
    }
    if let Some(r) = looped {
        let rounds = all.iter().map(|l| &l.at).filter(|a| (&a.section, &a.binary, &a.id.name) == (&r.section, &r.binary, &r.id.name));
        return Err(Error::WhyRound { line: r.clone().into(), rounds: some(rounds.map(InstrRef::to_string), NAMED).join(", ") });
    }
    let talk = all.iter().filter(|l| talks(l.placed)).map(Written::full);
    Err(Error::WhyNoLine { id: id.to_string(), known: some(talk, 2 * NAMED).join(", ") })
}

/// A line of communication and its program.
struct Asked<'a> {
    /// The name of the program, if it has one.
    section: Option<&'a Name>,
    lines: Lines<'a>,
    at: usize,
    w: usize,
    /// The placement, if it was given.
    origin: Option<Origin<'a>>,
}

/// What is said about several lines: `m1 matmul, e1 silu keep tok`.
fn several(names: Vec<String>, one: &str, more: &str) -> String {
    let word = if names.len() == 1 { one } else { more };
    format!("{} {word}", listed(some(names, NAMED)).join(" "))
}

/// Digits, and what is true for all of them.
type Answers<T> = Vec<(Vec<Digit>, T)>;

/// Adds a digit to those with the same answer.
fn group<T: PartialEq>(all: &mut Answers<T>, d: &Digit, answer: T) {
    match all.iter_mut().find(|a| a.1 == answer) {
        Some(a) => a.0.push(d.clone()),
        None => all.push((vec![d.clone()], answer)),
    }
}

fn digits(ds: &[Digit], before: &str) -> String {
    ds.iter().map(|d| format!("{before}{d}")).collect::<Vec<_>>().join(" ")
}

impl<'a> Asked<'a> {
    /// `m1 matmul`, or `m1 matmul in lp2` if the line in question is not in that loop.
    fn line(&self, k: usize) -> String {
        let l = &self.lines.all[k];
        let other = l.inside.filter(|i| self.lines.around(self.at).all(|(a, _)| a != *i));
        let of = other.map_or(String::new(), |i| format!(" in {}", self.lines.all[i].placed.instr.id));
        format!("{} {}{of}", l.placed.instr.id, l.placed.instr.op.mnemonic())
    }

    fn placed(&self) -> &'a Placed {
        self.lines.all[self.at].placed
    }

    /// What the line reads.
    fn inputs(&self) -> Vec<(At, &'a Type)> {
        let all = self.placed().instr.op.operands().iter().filter_map(|o| self.lines.read_by(self.at, &o.value));
        all.map(|v| (v, self.lines.ty(v))).collect()
    }

    /// The first line: `bus:ar1  all_reduce mlp.p → mlp.s   among core, over bus`.
    fn head(&self, who: String) -> Vec<String> {
        let p = self.placed();
        let read: Vec<String> = p.instr.op.operands().iter().map(|o| value(&o.value, None)).collect();
        // a move and a send give the value another name only if they have to
        let words = [vec![format!("{} ", reference(self.section, p)), p.instr.op.mnemonic().to_string()], listed(read), vec!["→".to_string(), format!("{} ", value(&p.instr.out.name, None)), who]];
        wrap("", words.concat(), 4, self.w)
    }

    /// `label` once, and then the texts, each on a new line.
    fn part(&self, label: &str, texts: Vec<String>) -> Vec<String> {
        let mut out = vec![];
        for (k, t) in texts.into_iter().enumerate() {
            let first = format!("{:<LABEL$}", if k == 0 { format!("  {label}") } else { String::new() });
            let mut words = t.split(' ').map(String::from);
            let start = first + &words.next().unwrap_or_default();
            out.extend(wrap(&start, words, LABEL + 2, self.w));
        }
        out
    }

    /// Devices that do something together.
    fn together(&self) -> Vec<String> {
        let p = self.placed();
        let (op, out) = (&p.instr.op, &p.instr.out);
        let sets = op.stage().map(|(_, sets)| sets.iter().map(|s| format!("{{{}}}", s.iter().map(usize::to_string).collect::<Vec<_>>().join(" "))).collect::<Vec<_>>());
        let groups = sets.map_or(String::new(), |s| format!(" in the groups {}", s.join(" ")));
        let who = op.level().map_or(String::new(), |l| format!("among {l}{groups}, "));
        let mut loops: Vec<String> = self.lines.around(self.at).map(|(k, r)| format!("{} ({} = 0..{})", self.lines.all[k].placed.instr.id, r.name, r.count - 1)).collect();
        loops.reverse();
        let every = if loops.is_empty() { String::new() } else { format!(", in every round of {}", loops.join(" and ")) };
        let mut lines = self.head(format!("{who}over {}{every}", p.binary));

        // only what is different afterwards, which the pieces of a round never are; a stage leaves the mark until the last one is done
        let inputs = self.inputs();
        // digits with the same answer are named together
        let (mut made, mut needed): (Answers<Made>, Answers<Needed>) = (vec![], vec![]);
        let mut states: Answers<String> = vec![];
        for (x, ty) in &inputs {
            let s = State::of(ty);
            for d in s.partial.iter().chain(s.split()) {
                let before = held(ty, d);
                let stage = before == Some(Held::Part) && op.stage().is_some_and(|(l, _)| *l == d.level);
                if held(&out.ty, d) == before && !stage {
                    continue;
                }
                let state = match &before {
                    Some(Held::Piece(a)) => self.piece(ty, a),
                    _ => String::new(),
                };
                group(&mut states, d, state);
                group(&mut made, d, self.lines.back(*x, d));
                group(&mut needed, d, self.lines.on(self.lines.made_by(self.at), undone(&out.ty, ty, d), d));
            }
        }
        if made.is_empty() {
            lines.extend(self.part("state", vec!["the same before and after: it changes neither a sum nor the pieces that a device has".to_string()]));
            lines.extend(self.part("made by", inputs.iter().take(1).map(|(x, _)| self.line(x.line)).collect()));
            lines.extend(self.part("needed by", vec![self.read_by()]));
            lines.extend(self.part("begins at", self.origin.iter().map(|_| "no line: nothing is split or summed here".to_string()).collect()));
            return lines;
        }
        let mut states: Vec<String> = states.into_iter().map(|(ds, s)| if s.is_empty() { part_of_sum(&ds) } else { s }).collect();
        let rounds = inputs.first().map_or(vec![], |(_, ty)| self.of_rounds(ty, &states));
        states.extend(rounds);
        lines.extend(self.part("state", states));
        lines.extend(self.part("adds", self.adds().into_iter().collect()));
        lines.extend(self.part("made by", self.each(&made, Asked::made)));
        lines.extend(self.part("needed by", self.each(&needed, Asked::needed)));
        if let Some(o) = &self.origin {
            let mut begins: Answers<Vec<String>> = vec![];
            made.iter().for_each(|(ds, m)| ds.iter().for_each(|d| group(&mut begins, d, self.begins(o, m))));
            lines.extend(self.part("begins at", self.each(&begins, |_, _, texts| texts.clone())));
        }
        lines
    }

    /// In which order the line adds, if there are enough devices for more than one.
    fn adds(&self) -> Option<String> {
        let op = &self.placed().instr.op;
        let order = op.reduce_order()?;
        let devices = match op.stage() {
            Some((_, sets)) => sets.iter().map(Vec::len).max()?,
            None => State::of(self.inputs().first()?.1).partial_over(op.level()?).iter().try_fold(1usize, |n, d| n.checked_mul(self.lines.count(self.at, d)?))?,
        };
        if devices < 3 {
            return None;
        }
        // what is added up so far is in brackets
        let sum = order.fold(&mut |k| (k.to_string(), true), &mut |a, b| {
            let one = |(text, alone): (String, bool)| if alone { text } else { format!("({text})") };
            (format!("{} + {}", one(a), one(b)), false)
        });
        Some(match sum {
            None => "in any order (order=any): the last digits are not promised".to_string(),
            Some(_) if devices > SHOWN => format!("order={order}"),
            Some((sum, _)) => format!("{sum}, by the place in the group"),
        })
    }

    /// The texts about every group of digits. They start with the digits if there are several groups.
    fn each<T>(&self, all: &[(Vec<Digit>, T)], texts: impl Fn(&Self, &[Digit], &T) -> Vec<String>) -> Vec<String> {
        let mut out = vec![];
        for (ds, x) in all {
            let mut some = texts(self, ds, x);
            if let ([_, _, ..], Some(first)) = (all, some.first_mut()) {
                *first = format!("{}: {first}", digits(ds, ""));
            }
            out.extend(some);
        }
        out
    }

    /// `tok:8/board: each board has 1 of 2 pieces of tok`. A round has pieces too, but these are not of devices:
    /// `tok:8/(board·i): each board has 1 of 2 pieces of tok, and every round of i takes 1 of 4 pieces of that`.
    fn piece(&self, ty: &Type, axis: &Name) -> String {
        let Some(a) = ty.axes.iter().find(|a| a.name == *axis) else { return axis.to_string() };
        let round = |d: &Digit| self.lines.rounds(self.at, d);
        let mut texts: Vec<String> = vec![];
        for ds in a.split.chunk_by(|a, b| round(a).is_none() && round(b).is_none()) {
            let count = ds.iter().try_fold(1usize, |n, d| n.checked_mul(self.lines.count(self.at, d)?));
            let of = count.map_or("a piece".to_string(), |n| format!("1 of {n} pieces"));
            let who = match ds {
                [d] if round(d).is_some() => format!("every round of {d} takes"),
                [d] => format!("each {d} has"),
                _ => "each device has".to_string(),
            };
            let what = if texts.is_empty() { axis.to_string() } else { "that".to_string() };
            texts.push(format!("{who} {of} of {what}"));
        }
        format!("{a}: {}", texts.join(", and "))
    }

    /// What a round has only a part of, unless one of the texts so far says so. The communication does not change it.
    fn of_rounds(&self, ty: &Type, so_far: &[String]) -> Vec<String> {
        let round = |d: &Digit| self.lines.rounds(self.at, d).is_some();
        let cut = ty.axes.iter().filter(|a: &&Axis| a.split.iter().any(round)).map(|a| self.piece(ty, &a.name)).filter(|t| !so_far.contains(t));
        let sums = State::of(ty).partial.into_iter().filter(round).map(|d| format!("+{d}: every round of {d} has only a part of the sum"));
        cut.chain(sums).collect()
    }

    fn made(&self, ds: &[Digit], m: &Made) -> Vec<String> {
        let mut out = vec![];
        let over = ds.iter().map(Digit::to_string).collect::<Vec<_>>().join(" and ");
        for (k, axis) in &m.sums {
            out.push(format!("{} sums over {axis} (sum {axis}), and {axis} is split over {over}", self.line(*k)));
        }
        out.extend(self.way(&m.way));
        let mut starts: Vec<(String, Vec<String>)> = vec![];
        for (k, s) in &m.starts {
            let line = self.line(*k);
            let (line, what) = match s {
                Start::Loads(a) => (format!("{line} {}", self.lines.all[*k].placed.instr.out.name), format!("read only the device's piece of {a}")),
                Start::Cuts(a, v) => (line, format!("read only the device's piece of {a} of {v}, which every device has whole")),
                Start::Makes(a) => (line, format!("split {a} over {over}")),
                Start::Unknown => (line, "is where it starts; the rules do not say why".to_string()),
            };
            match starts.iter_mut().find(|(w, _)| *w == what) {
                Some((_, all)) => all.push(line),
                None => starts.push((what, vec![line])),
            }
        }
        out.extend(starts.into_iter().map(|(what, all)| {
            let one = what.replacen("read ", "reads ", 1).replacen("split ", "splits ", 1);
            several(all, &one, &what)
        }));
        out
    }

    /// Lines between: computation that keeps an axis, and communication over other links.
    fn way(&self, way: &Way) -> Vec<String> {
        let mut kept: Vec<(String, Vec<String>)> = vec![];
        for (k, a, b) in &way.keep {
            let axis = if a == b { a.to_string() } else { format!("{a} as {b}") };
            match kept.iter_mut().find(|(x, _)| *x == axis) {
                Some((_, all)) => all.push(self.line(*k)),
                None => kept.push((axis, vec![self.line(*k)])),
            }
        }
        let mut out: Vec<String> = kept.into_iter().map(|(axis, all)| several(all, &format!("keeps {axis}"), &format!("keep {axis}"))).collect();
        if !way.pass.is_empty() {
            out.push(several(way.pass.iter().map(|k| self.line(*k)).collect(), "passes it on", "pass it on"));
        }
        out
    }

    fn needed(&self, ds: &[Digit], n: &Needed) -> Vec<String> {
        let part = held(&self.before(ds), &ds[0]) == Some(Held::Part);
        let mut out: Vec<(String, String, Vec<String>)> = vec![];
        for e in &n.ends {
            let (who, one, more) = match e {
                End::Complete(k) => (self.line(*k), "needs the complete sum".to_string(), "need the complete sum".to_string()),
                End::Whole(k, a) => (self.line(*k), format!("needs all of {a} (whole {a})"), format!("need all of {a} (whole {a})")),
                End::Sums(k, a) => (self.line(*k), format!("sums over {a} (sum {a}): with pieces, the result would be a partial sum"), format!("sum over {a} (sum {a}): with pieces, the results would be partial sums")),
                End::OwnPiece(k, a, v) => (self.line(*k), format!("reads only the device's piece of {a} of {v}"), format!("read only the device's piece of {a} of {v}")),
                End::Refused(k, a, why) => (self.line(*k), format!("does not work with pieces of {a}: {why}"), String::new()),
                End::OtherPiece(k, piece, v) => (self.line(*k), format!("reads other pieces of {v} than those that the device had: {piece}"), String::new()),
                End::Carries(k, c, v) => {
                    let (what, v) = match v {
                        Other::First(v) => ("begins with", v),
                        Other::Yields(v) => ("goes on with", v),
                    };
                    let whole = if part { "is the complete sum" } else { "is whole" };
                    (self.line(*k), format!("carries it from round to round as {c}, and {what} {v}, which {whole}"), String::new())
                }
                End::Joins(k, a) => (self.line(*k), format!("puts its rounds together along {a}, which it cannot do with pieces of the pieces of a round"), String::new()),
                End::Unknown(k) => (self.line(*k), "reads it; the rules do not say what it would do without".to_string(), "read it; the rules do not say what they would do without".to_string()),
                End::Returned(v) if part => (format!("the result {v}"), "must be the complete sum".to_string(), String::new()),
                End::Returned(v) => (format!("the result {v}"), "is returned whole".to_string(), String::new()),
                End::Unread(v) => (format!("nobody: {v}"), "is neither read nor returned".to_string(), String::new()),
            };
            match out.iter_mut().find(|o| o.0 == one && !more.is_empty()) {
                Some(o) => o.2.push(who),
                None => out.push((one, more, vec![who])),
            }
        }
        let mut texts: Vec<String> = some(out.into_iter().map(|(one, more, who)| several(who, &one, &more)), NAMED);
        texts.extend(self.way(&n.way).into_iter().map(|t| format!("on the way, {t}")));
        texts
    }

    /// The type of the value with this digit, before the communication.
    fn before(&self, ds: &[Digit]) -> Type {
        let types = self.inputs().into_iter().map(|(_, t)| t);
        types.into_iter().find(|t| held(t, &ds[0]).is_some()).unwrap_or(&self.placed().instr.out.ty).clone()
    }

    /// The lines that read the result, or that nobody does.
    fn read_by(&self) -> String {
        let (v, at) = (&self.placed().instr.out.name, self.lines.made_by(self.at));
        let readers: Vec<String> = self.lines.readers(at).map(|k| self.line(k)).collect();
        let to = if self.lines.returned(at) { Some("and it is returned".to_string()) } else { self.lines.yielder(at).map(|k| format!("and {} yields it", self.lines.all[k].placed.instr.id)) };
        match (readers.is_empty(), to) {
            (true, None) => format!("nobody: {v} is neither read nor returned"),
            (true, Some(_)) if self.lines.returned(at) => format!("the result {v}"),
            (true, Some(to)) => format!("{v}: no line reads it, {to}"),
            (false, to) => several(readers, &format!("reads {v}"), &format!("read {v}")) + &to.map_or(String::new(), |t| format!(", {t}")),
        }
    }

    /// From one group of devices to another.
    fn sent(&self, hops: &[Hop]) -> Vec<String> {
        let p = self.placed();
        let place = |end: fn(&Hop) -> usize| hops.iter().map(|h| format!("{}:{}", h.digit, end(h))).collect::<Vec<_>>().join(" ");
        let (from, to) = (place(|h| h.from), place(|h| h.to));
        let x = &p.instr.op.operands()[0].value;
        let mut out = self.head(format!("from {from} to {to}, over {}", p.binary));
        out.extend(self.part("state", vec![format!("@{}: only the devices of {from} have {x}", from.replace(' ', " @"))]));
        let maker = self.lines.read_by(self.at, x).map(|v| format!("{} makes {x} there", self.line(v.line)));
        out.extend(self.part("made by", maker.into_iter().collect()));
        out.extend(self.part("needed by", vec![format!("on {to}, {}", self.read_by())]));
        out.extend(self.part("begins at", self.origin.iter().map(|o| self.groups(o, hops)).collect()));
        out
    }

    /// From another program of the file.
    fn moved(&self, system: &SystemFile, x: &ValueName, from: &Name) -> Vec<String> {
        let p = self.placed();
        let (to, out) = (self.section.map_or(String::new(), |t| format!(" to {t}")), &p.instr.out);
        let mut lines = self.head(format!("from {from}{to}, over {}", p.binary));
        lines.extend(self.part("state", vec![format!("only the device of the program {from} has {x}")]));
        let maker = system.section(from).and_then(|k| system.sections[k].program.instrs.iter().find(|i| i.instr.outs().any(|o| o.name == *x)));
        lines.extend(self.part("made by", maker.iter().map(|m| format!("{from}/{} {} makes {x} there", reference(None, m), m.instr.op.mnemonic())).collect()));
        let cut: Vec<String> = out.ty.axes.iter().filter(|a| !a.split.is_empty()).map(|a| self.piece(&out.ty, &a.name)).collect();
        lines.extend(self.part("needed by", [vec![self.read_by()], cut].concat()));
        lines
    }
}

/// `+core: each core has only a part of the sum`.
fn part_of_sum(ds: &[Digit]) -> String {
    let who = if let [Digit { level, part: None }] = ds { level.to_string() } else { "device".to_string() };
    format!("{}: each {who} has only a part of the sum", digits(ds, "+"))
}
