//! `moonlet why`: for one line of communication, what the value is like before it, what made it so, and who needs it to be different.
//!
//! All of it is from the types, the axis rules of the instructions and which line reads which value ([`trace`]). It says no more than
//! that: not whether another program would be faster, and also if nobody needs what the line does.

mod trace;

use crate::error::Error;
use crate::show::text::{listed, some, value, wrap};
use moonlet::ops::Kind;
use moonlet::verify::{verify_file, State};
use moonlet::{Digit, Hop, InstrRef, Layer, Name, Placed, SystemFile, Type, ValueName};
use std::path::Path;
use trace::{held, undone, End, Held, Lines, Made, Needed, Start, Way};

/// So many lines are named in one place.
const NAMED: usize = 5;
/// What stands before the text of an answer.
const LABEL: usize = 13;

/// The answer about the line `id`, as `bus:ar1`, in lines that are at most `w` wide if the names allow it.
pub fn run(file: &str, id: &str, w: usize) -> Result<String, Error> {
    let system = SystemFile::parse(file, &crate::read(Path::new(file))?)?;
    let lines = answer(system, id, w).map_err(Error::file(file))?;
    Ok(lines.into_iter().map(|l| l.trim_end().to_string() + "\n").collect())
}

fn answer(system: SystemFile, id: &str, w: usize) -> Result<Vec<String>, Error> {
    let report = verify_file(&system)?;
    if let Some(first) = report.violations.first() {
        return Err(Error::WhyBroken { count: report.violations.len(), first: first.clone().into() });
    }
    let looped = every(&system).into_iter().map(|e| e.0).find(|r| matches!(r.id.layer, Some(Layer::Loop(_))) && called(r, id));
    let system = if system.has_layers() { system.unroll_layers()? } else { system };
    let (section, line) = find(&system, id, looped)?;
    let s = &system.sections[section];
    let levels = system.levels(section)?;
    let order = system.order().into_iter().filter(|(k, _)| *k == section).map(|(_, i)| &s.program.instrs[i]);
    let lines = Lines::new(order.collect(), s.returns.as_ref(), &levels);
    let at = lines.all.iter().position(|p| std::ptr::eq(*p, line)).expect("it is one of them");
    let asked = Asked { section: s.name(), lines, at, w };
    match line.instr.op.kind() {
        Kind::Send { hops, .. } => Ok(asked.sent(hops)),
        Kind::Move { x, from } => Ok(asked.moved(&system, x, from)),
        Kind::Collective(c) if c.root(&line.instr.op).is_none() => Ok(asked.together()),
        Kind::Collective(_) => Err(Error::WhyRoot { line: line.instr.op.to_string() }),
        Kind::Load { .. } | Kind::Compute(_) | Kind::Loop { .. } => Err(alone(line)),
    }
}

fn alone(p: &Placed) -> Error {
    Error::WhyAlone { line: format!("{}: {}", reference(None, p), p.instr.op) }
}

fn reference(section: Option<&Name>, p: &Placed) -> InstrRef {
    InstrRef { section: section.cloned(), binary: p.binary.clone(), id: p.instr.id.clone() }
}

/// Whether somebody means this line. The name of the program can be left out.
fn called(r: &InstrRef, id: &str) -> bool {
    r.to_string() == id || InstrRef { section: None, ..r.clone() }.to_string() == id
}

fn talks(p: &Placed) -> bool {
    matches!(p.instr.op.kind(), Kind::Send { .. } | Kind::Move { .. } | Kind::Collective(_))
}

/// All lines, also those inside of others.
fn every(system: &SystemFile) -> Vec<(InstrRef, &Placed)> {
    system.sections.iter().flat_map(|s| s.program.instrs.iter().flat_map(Placed::every).map(|p| (reference(s.name(), p), p))).collect()
}

/// The program and the line. `looped` is the line that is meant if the loops are not written out.
fn find<'a>(system: &'a SystemFile, id: &str, looped: Option<InstrRef>) -> Result<(usize, &'a Placed), Error> {
    let own = |s: usize| system.sections[s].program.instrs.iter().map(move |p| (s, p));
    let all: Vec<(usize, &Placed, InstrRef)> = (0..system.sections.len()).flat_map(own).map(|(s, p)| (s, p, reference(system.sections[s].name(), p))).collect();
    let found: Vec<_> = all.iter().filter(|(_, _, r)| called(r, id)).collect();
    match found[..] {
        [(s, p, _)] => return Ok((*s, p)),
        [] => {}
        _ => return Err(Error::WhySeveral { id: id.to_string(), all: found.iter().map(|f| f.2.to_string()).collect::<Vec<_>>().join(", ") }),
    }
    if let Some((r, p)) = every(system).into_iter().find(|(r, _)| called(r, id)) {
        return Err(if talks(p) { Error::WhyPieces { line: r.into() } } else { alone(p) });
    }
    if let Some(r) = looped {
        let rounds = all.iter().map(|a| &a.2).filter(|a| (&a.section, &a.binary, &a.id.name) == (&r.section, &r.binary, &r.id.name));
        return Err(Error::WhyRound { line: r.clone().into(), rounds: some(rounds.map(InstrRef::to_string), NAMED).join(", ") });
    }
    let talk = all.iter().filter(|(_, p, _)| talks(p)).map(|a| a.2.to_string());
    Err(Error::WhyNoLine { id: id.to_string(), known: some(talk, 2 * NAMED).join(", ") })
}

/// A line of communication and its program.
struct Asked<'a> {
    /// The name of the program, if it has one.
    section: Option<&'a Name>,
    lines: Lines<'a>,
    at: usize,
    w: usize,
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
    fn line(&self, k: usize) -> String {
        let i = &self.lines.all[k].instr;
        format!("{} {}", i.id, i.op.mnemonic())
    }

    /// The first line: `bus:ar1  all_reduce mlp.p → mlp.s   among core, over bus`.
    fn head(&self, who: String) -> Vec<String> {
        let p = self.lines.all[self.at];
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
        let p = self.lines.all[self.at];
        let (op, out) = (&p.instr.op, &p.instr.out);
        let sets = op.stage().map(|(_, sets)| sets.iter().map(|s| format!("{{{}}}", s.iter().map(usize::to_string).collect::<Vec<_>>().join(" "))).collect::<Vec<_>>());
        let groups = sets.map_or(String::new(), |s| format!(" in the groups {}", s.join(" ")));
        let who = op.level().map_or(String::new(), |l| format!("among {l}{groups}, "));
        let mut lines = self.head(format!("{who}over {}", p.binary));

        // only what is different afterwards; a stage leaves the mark until the last one is done
        let inputs: Vec<(&ValueName, &Type)> = op.operands().iter().filter_map(|o| Some((&o.value, self.lines.maker(&o.value)?.1))).collect();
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
                group(&mut made, d, self.lines.back(x, d));
                group(&mut needed, d, self.lines.on(&out.name, undone(&out.ty, ty, d), d));
            }
        }
        if made.is_empty() {
            let x = inputs.first().map(|x| x.0);
            lines.extend(self.part("state", vec!["the same before and after: it changes neither a sum nor the pieces that a device has".to_string()]));
            lines.extend(self.part("made by", x.into_iter().filter_map(|x| self.lines.maker(x)).map(|(k, _)| self.line(k)).collect()));
            lines.extend(self.part("needed by", vec![self.read_by(&out.name)]));
            return lines;
        }
        lines.extend(self.part("state", states.into_iter().map(|(ds, s)| if s.is_empty() { part_of_sum(&ds) } else { s }).collect()));
        lines.extend(self.part("made by", self.each(&made, Asked::made)));
        lines.extend(self.part("needed by", self.each(&needed, Asked::needed)));
        lines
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

    /// `tok:8/board: each board has 1 of 2 pieces of tok`.
    fn piece(&self, ty: &Type, axis: &Name) -> String {
        let Some(a) = ty.axes.iter().find(|a| a.name == *axis) else { return axis.to_string() };
        let count = a.split.iter().try_fold(1usize, |n, d| n.checked_mul(self.lines.levels.count(d)?));
        let of = count.map_or("a piece".to_string(), |n| format!("1 of {n} pieces"));
        let who = if let [d] = &a.split[..] { d.to_string() } else { "device".to_string() };
        format!("{a}: each {who} has {of} of {axis}")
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
                Start::Loads(a) => (format!("{line} {}", self.lines.all[*k].instr.out.name), format!("read only the device's piece of {a}")),
                Start::Cuts(a, v) => (line, format!("read only the device's piece of {a} of {v}, which every device has whole")),
                Start::Makes(a) => (line, format!("split {a} over {over}")),
                Start::Loop => (line, "makes it, and what happens in its rounds is not followed".to_string()),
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
                End::Loop(k) => (self.line(*k), "reads it, and what happens in its rounds is not followed".to_string(), "read it, and what happens in their rounds is not followed".to_string()),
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
        let i = &self.lines.all[self.at].instr;
        let types = i.op.operands().iter().filter_map(|o| self.lines.maker(&o.value)).map(|(_, t)| t);
        types.into_iter().find(|t| held(t, &ds[0]).is_some()).unwrap_or(&i.out.ty).clone()
    }

    /// The lines that read a value, or that nobody does.
    fn read_by(&self, v: &ValueName) -> String {
        let readers: Vec<String> = self.lines.readers(v).map(|k| self.line(k)).collect();
        let returned = self.lines.returns == Some(v);
        match (readers.is_empty(), returned) {
            (true, true) => format!("the result {v}"),
            (true, false) => format!("nobody: {v} is neither read nor returned"),
            (false, _) => several(readers, &format!("reads {v}"), &format!("read {v}")) + if returned { ", and it is returned" } else { "" },
        }
    }

    /// From one group of devices to another.
    fn sent(&self, hops: &[Hop]) -> Vec<String> {
        let p = self.lines.all[self.at];
        let place = |end: fn(&Hop) -> usize| hops.iter().map(|h| format!("{}:{}", h.digit, end(h))).collect::<Vec<_>>().join(" ");
        let (from, to) = (place(|h| h.from), place(|h| h.to));
        let x = &p.instr.op.operands()[0].value;
        let mut out = self.head(format!("from {from} to {to}, over {}", p.binary));
        out.extend(self.part("state", vec![format!("@{}: only the devices of {from} have {x}", from.replace(' ', " @"))]));
        let maker = self.lines.maker(x).map(|(k, _)| format!("{} makes {x} there", self.line(k)));
        out.extend(self.part("made by", maker.into_iter().collect()));
        out.extend(self.part("needed by", vec![format!("on {to}, {}", self.read_by(&p.instr.out.name))]));
        out
    }

    /// From another program of the file.
    fn moved(&self, system: &SystemFile, x: &ValueName, from: &Name) -> Vec<String> {
        let p = self.lines.all[self.at];
        let (to, out) = (self.section.map_or(String::new(), |t| format!(" to {t}")), &p.instr.out);
        let mut lines = self.head(format!("from {from}{to}, over {}", p.binary));
        lines.extend(self.part("state", vec![format!("only the device of the program {from} has {x}")]));
        let maker = system.section(from).and_then(|k| system.sections[k].program.instrs.iter().find(|i| i.instr.outs().any(|o| o.name == *x)));
        lines.extend(self.part("made by", maker.iter().map(|m| format!("{from}/{} {} makes {x} there", reference(None, m), m.instr.op.mnemonic())).collect()));
        let cut: Vec<String> = out.ty.axes.iter().filter(|a| !a.split.is_empty()).map(|a| self.piece(&out.ty, &a.name)).collect();
        lines.extend(self.part("needed by", [vec![self.read_by(&out.name)], cut].concat()));
        lines
    }
}

/// `+core: each core has only a part of the sum`.
fn part_of_sum(ds: &[Digit]) -> String {
    let who = if let [Digit { level, part: None }] = ds { level.to_string() } else { "device".to_string() };
    format!("{}: each {who} has only a part of the sum", digits(ds, "+"))
}
