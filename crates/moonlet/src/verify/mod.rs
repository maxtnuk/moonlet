//! The static verifier: checks the rules of `SPEC.md` and `SPEC-PROVISIONAL.md` by looking at a [`System`] only, without running it.
//!
//! Results come in two kinds ([`SystemReport`]). What SPEC-PROVISIONAL 6 leaves undecided is never called a violation.
//! Mistakes that leave the text consistent (a different value or function of the same type) cannot be seen here, only by computing values (SPEC 4).

mod causes;
mod inputs;
mod levels;
mod line;
mod loops;
mod memory;
mod names;
mod peak;
mod peers;
mod results;
mod sections;
mod sizes;
mod state;
mod topology;

pub use crate::rule::Rule;
pub use levels::{Level, Levels, Switch};
pub use peak::{busiest, bytes, Busiest, Filled, FilledLine, FilledLoop, Held, Peak, Queued, Stay, Use};
pub use line::Line;
pub use peers::Peers;
pub(crate) use state::{join, one_level, same_set};
pub use state::{Expected, InferredResult, Remark, State, Stored};

use crate::text::code::codes;
use crate::error::TopologyError;
use crate::ops::Kind;
use crate::ir::order::ReduceOrder;
use crate::sections::{Devices, SystemFile};
use crate::program::parts::{Part, Parts};
use crate::system::{Placed, System};
use crate::text::print::After;
use crate::topology::Topology;
use crate::types::{Axis, BinaryName, Digit, Instr, InstrId, InstrRef, Name, Placement, ReduceGroup, Size, Type, ValueName};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::Rc;
use sizes::{Place, Sizes};
use topology::Wires;

/// About one line of a system file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemFinding {
    pub rule: Rule,
    /// Line number in the canonical text (from 1).
    pub line: usize,
    /// `None` for `compute`, `program`, `split`, `return` and `yield` lines.
    pub at: Option<InstrRef>,
    /// What is wrong.
    pub detail: String,
    /// What to write instead. `None` if that cannot be said for sure.
    pub help: Option<String>,
}

impl fmt::Display for SystemFinding {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:<4} ", self.rule)?;
        if let Some(at) = &self.at {
            write!(f, "{at} ")?;
        }
        write!(f, "(line {}): {}", self.line, self.detail)?;
        self.help.iter().try_for_each(|h| write!(f, "\n    help: {h}"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SystemReport {
    /// Those that can come from others stand after them, and have no help: their lines may be right.
    pub violations: Vec<SystemFinding>,
    /// How many at the end of `violations` can come from those before them.
    pub following: usize,
    /// Noted only: the rule is undecided, or SPEC defines no rule for the form.
    pub notes: Vec<SystemFinding>,
    /// When most of each memory is used (ME4), in the order of the `memory` lines. Empty without such lines, or if another rule is
    /// broken.
    pub peaks: Vec<Peak>,
    /// Memories with room for all values, of which one device needs more than an equal part: the size divided by the number of devices that
    /// share it. A device with memory of its own can stop there. Not among the `notes`, because the program keeps ME4.
    pub uneven: Vec<SystemFinding>,
}

impl System {
    /// `Err` if no levels can be taken from the topology. This does not happen for a [`System`] that was read from text.
    pub fn verify(&self) -> Result<SystemReport, TopologyError> {
        self.all().verify(Some(self.levels()?))
    }
}

impl SystemFile {
    /// The rules are applied to each program with its own devices, and then those about the programs together (SPEC-PROVISIONAL 2). `Err` as for
    /// [`System::verify`].
    pub fn verify(&self) -> Result<SystemReport, TopologyError> {
        let unnamed = self.sections.iter().find(|s| s.head.is_none());
        self.all().verify(unnamed.map(|u| u.program.levels(&self.topology)).transpose()?)
    }
}

impl Parts<'_> {
    /// `levels` are those of an unnamed program.
    fn verify(&self, levels: Option<Levels>) -> Result<SystemReport, TopologyError> {
        let (t, parts) = (self.topology, &self.parts);
        let mut report = SystemReport::default();
        // the title, the topology and the op lines come before the first program, and a blank line before every program
        let mut titles = vec![self.first_program()];
        for p in parts {
            titles.push(titles[titles.len() - 1] + p.program.splits.len() + p.program.height() + usize::from(!p.returns.is_empty()) + 2);
        }
        let devices = self.heads(&titles, &mut report);
        if !report.violations.is_empty() {
            return Ok(report);
        }
        let order = self.order();
        let mut all = vec![];
        for k in 0..parts.len() {
            let l = devices[k].as_ref().map(|d| &d.levels).or(levels.as_ref()).expect("only a named program comes without levels, and it has devices");
            let order = order.iter().filter(|o| o.0 == k).map(|o| o.1).collect();
            all.push(Checker::new(t, parts, k, (l, devices[k].as_ref()), order, titles[k] + 1));
        }
        let counted = (parts[0], all[0].levels);
        for c in &mut all {
            let mut marks = Marks::default();
            c.check(&mut marks);
            c.report.violations.extend(marks.sizes.differ());
            c.splits();
            c.returned();
        }
        for (k, f) in sections::across(t, &devices, &all)? {
            all[k].report.violations.push(f);
        }
        for c in all {
            report.violations.extend(c.report.violations);
            report.notes.extend(c.report.notes);
        }
        report.notes.extend(self.unknown_names());
        report.violations.extend(self.one_returns(&titles));
        report.following = self.causes_first(&titles, &mut report.violations);
        // a value of which nothing is wrong has one size, one maker and one place in the text
        if report.violations.is_empty() && !t.memories.is_empty() {
            let (part, levels) = counted;
            match part.peaks(t, levels, titles[0] + 1) {
                Ok((all, uneven)) => {
                    report.violations.extend(all.iter().filter_map(Peak::too_much));
                    (report.peaks, report.uneven) = (all, uneven);
                }
                Err(f) => report.violations.push(*f),
            }
        }
        Ok(report)
    }

    /// RT3. `titles` are the lines on which the programs begin, and the one after the last.
    fn one_returns(&self, titles: &[usize]) -> Option<SystemFinding> {
        let mut returning = self.parts.iter().enumerate().filter(|(_, p)| !p.returns.is_empty());
        let (line, detail) = match (returning.next(), returning.next()) {
            (None, _) => (titles[0], "one of the programs must return a value".to_string()),
            (_, Some((k, _))) => (titles[k + 1] - 2, "`return` in several programs is not supported yet".to_string()),
            _ => return None,
        };
        Some(SystemFinding { rule: Rule::RT3, line, at: None, detail, help: None })
    }
}

/// What the values of a program say about its axes and inputs, which must be the same everywhere.
#[derive(Default)]
struct Marks<'a> {
    sizes: Sizes<'a>,
    /// The axes and the element type of each input, as the first `load` of it has them.
    inputs: HashMap<&'a ValueName, (String, String)>,
}

/// For the lines of a program, or those inside of a loop, which have a checker of their own ([`loops`]). Instructions are referred to by their
/// position in `all`.
struct Checker<'a> {
    topology: &'a Topology,
    part: Part<'a>,
    levels: &'a Levels,
    /// The devices are of a kind added by an `element` line.
    added: bool,
    /// The values of this program that a `move` of another one gets.
    sent: HashSet<&'a ValueName>,
    /// Grouped by binary, in the order of the names. Findings are reported in this order.
    all: Vec<&'a Placed>,
    /// Line number in the text, per instruction.
    lines: Vec<usize>,
    /// Line number of the first `split` line, or of what stands in its place.
    first: usize,
    inside: Option<loops::Inside<'a>>,
    /// Several if names repeat.
    by_id: HashMap<(&'a BinaryName, &'a InstrId), Vec<usize>>,
    /// The instructions that make a value. If there are several (F4), checking continues with the type of the first.
    makers: HashMap<&'a ValueName, Vec<usize>>,
    readers: HashMap<&'a ValueName, Vec<usize>>,
    /// `None` if groups differ in size.
    wires: Option<Rc<Wires>>,
    report: SystemReport,
}

impl<'a> Checker<'a> {
    /// For program `k`, with its levels and, if it has a name, its devices. `order` is that of its lines, and `first` the number of the line after its title.
    fn new(t: &'a Topology, parts: &[Part<'a>], k: usize, (levels, devices): (&'a Levels, Option<&Devices>), order: Vec<usize>, first: usize) -> Checker<'a> {
        let part = parts[k];
        let program = part.program;
        let others = parts.iter().flat_map(|p| &p.program.instrs);
        let sent = others.filter_map(|p| match p.instr.op.kind() {
            Kind::Move { x, from } if part.name() == Some(from) => Some(x),
            _ => None,
        });
        let added = part.head.is_some_and(|h| h.on.kind != t.device);
        let wires = Wires::of(t, levels, devices).map(Rc::new);
        let empty = Checker {
            topology: t, part, levels, added, sent: sent.collect(), all: vec![], lines: vec![], first, inside: None,
            by_id: HashMap::new(), makers: HashMap::new(), readers: HashMap::new(), wires, report: SystemReport::default(),
        };
        empty.with(&program.instrs, order, first + program.splits.len())
    }

    /// Adds the instructions in this order. The first one is on line `at`.
    fn with(mut self, instrs: &'a [Placed], order: Vec<usize>, mut at: usize) -> Checker<'a> {
        let place = |i: usize| {
            let line = at;
            at += instrs[i].instr.height();
            (&instrs[i], line)
        };
        let mut all: Vec<_> = order.into_iter().map(place).collect();
        all.sort_by_key(|(p, _)| &p.binary);
        (self.all, self.lines) = all.into_iter().unzip();
        for (n, p) in self.all.iter().enumerate() {
            self.by_id.entry((&p.binary, &p.instr.id)).or_default().push(n);
            for o in p.instr.outs() {
                self.makers.entry(&o.name).or_default().push(n);
            }
            for v in p.instr.reads() {
                self.readers.entry(v).or_default().push(n);
            }
        }
        self
    }

    /// All rules but those about whole programs.
    fn check(&mut self, marks: &mut Marks<'a>) {
        self.names();
        self.scopes();
        self.order();
        self.marks(marks);
        for i in 0..self.all.len() {
            let known = self.op(i);
            self.placed(i, &known);
            self.topology(i);
            self.memory(i);
        }
        self.unread();
        for i in 0..self.all.len() {
            self.bodies(i, marks);
        }
    }

    fn at(&self, i: usize) -> InstrRef {
        InstrRef { section: self.part.name().cloned(), binary: self.all[i].binary.clone(), id: self.all[i].instr.id.clone() }
    }

    fn finding(&self, i: usize, rule: Rule, detail: String) -> SystemFinding {
        SystemFinding { rule, line: self.lines[i], at: Some(self.at(i)), detail, help: None }
    }

    fn bad(&mut self, i: usize, rule: Rule, detail: String) {
        // these are of many instructions, so the number does not say which one it is
        let detail = match rule {
            Rule::OP1 | Rule::OP2 => format!("`{}`: {detail}", self.all[i].instr.op.mnemonic()),
            _ => detail,
        };
        let f = self.finding(i, rule, detail);
        self.report.violations.push(f);
    }

    /// Also says what to write instead.
    fn bad_with(&mut self, i: usize, rule: Rule, detail: String, help: String) {
        self.bad(i, rule, detail);
        self.report.violations.last_mut().expect("it was just added").help = Some(help);
    }

    /// For a `split` or `return` line.
    fn bad_line(&mut self, line: usize, rule: Rule, detail: String) {
        self.report.violations.push(SystemFinding { rule, line, at: None, detail, help: None });
    }

    fn help_line(&mut self, line: usize, rule: Rule, detail: String, help: String) {
        self.report.violations.push(SystemFinding { rule, line, at: None, detail, help: Some(help) });
    }

    fn note(&mut self, i: usize, rule: Rule, detail: String) {
        let f = self.finding(i, rule, detail);
        self.report.notes.push(f);
    }

    /// As written on the line that makes it.
    fn made(&self, v: &ValueName) -> Option<&'a Type> {
        match self.makers.get(v).and_then(|m| m.first()) {
            Some(m) => self.all[*m].instr.outs().find(|o| o.name == *v).map(|o| &o.ty),
            None => self.around(v).map(|g| g.ty),
        }
    }

    /// The instruction that makes `v`, here or around the loop. `None` for what a loop carries.
    fn maker(&self, v: &ValueName) -> Option<&'a Instr> {
        match self.makers.get(v).and_then(|m| m.first()) {
            Some(m) => Some(&self.all[*m].instr),
            None => self.around(v)?.maker,
        }
    }

    fn after(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        self.all[i].instr.after.iter().filter(|r| r.section.is_none()).filter_map(|r| self.by_id.get(&(&r.binary, &r.id))).flatten().copied()
    }

    fn says(&self, i: usize) -> Place<'a> {
        Place { line: self.lines[i], section: self.part.name(), binary: &self.all[i].binary, id: &self.all[i].instr.id }
    }

    /// N2 and N3 for every value.
    fn marks(&mut self, Marks { sizes, inputs }: &mut Marks<'a>) {
        self.inputs(sizes, inputs);
        for (i, out) in self.all.clone().into_iter().enumerate().flat_map(|(i, p)| p.instr.outs().map(move |o| (i, o))) {
            let s = State::of(&out.ty);
            self.stored(i, &out.ty, &s);
            for (k, a) in out.ty.axes.iter().enumerate() {
                if out.ty.axes[..k].iter().any(|b| b.name == a.name) {
                    self.note(i, Rule::Outside, format!("axis `{}` appears twice in one type; SPEC has no rule for this", a.name));
                }
                let Some(n) = self.unpadded(i, a) else { continue };
                sizes.say(&a.name, n, a.size.is_padded(), self.says(i));
            }
        }
    }

    /// N3: the size of the axis without its padding, if it is known.
    fn unpadded(&mut self, i: usize, a: &Axis) -> Option<Size> {
        Some(match a.size {
            Size::Unknown => {
                self.note(i, Rule::Outside, format!("axis `{}` has no size; this is outside SPEC section 1, so sizes are not checked", a.name));
                return None;
            }
            Size::Exact(n) => Size::Exact(n),
            Size::UpTo(max) => Size::UpTo(max),
            Size::PaddedUpTo { max, parts, .. } => {
                if parts < 2 {
                    self.bad(i, Rule::N3, format!("the padding of `{a}` must be to a multiple of 2 or more"));
                }
                Size::UpTo(max)
            }
            Size::Padded { actual, to, .. } => {
                if to <= actual {
                    self.bad(i, Rule::N3, format!("the padded size of `{a}` must be larger than the actual size {actual}"));
                }
                Size::Exact(actual)
            }
        })
    }

    /// N1. `known` says for each result whether it is what the rules of the instruction ask for, if they say that.
    fn placed(&mut self, i: usize, known: &[Option<bool>]) {
        let all = self.levels.digits();
        for (k, out) in self.all[i].instr.outs().enumerate() {
            let (ty, s, known) = (&out.ty, State::of(&out.ty), known.get(k).copied().flatten());
            let owned: Vec<Digit> = s.owner.iter().map(|c| c.digit.clone()).collect();
            let elsewhere: Vec<Digit> = s.split().chain(&owned).cloned().collect();
            if elsewhere.iter().chain(&s.partial).chain(ty.placement.copied()).any(|d| self.count(d).is_none()) {
                continue; // L1 and LP2 say so
            }
            if let Some(d) = s.doubled() {
                self.bad(i, Rule::N1, format!("digit `{d}` must appear in only one of `/`, `+` and `@`, and only once: `{ty}`"));
                continue;
            }
            let right = Type { placement: Placement::of(&all, &elsewhere, &s.partial), ..ty.clone() };
            let write = || format!("write `{right}`");
            // where the type has this digit, if not in `^`
            let place = |d: &Digit| match () {
                _ if s.split().any(|e| e.overlaps(d)) => Some("/"),
                _ if s.partial.iter().any(|e| e.overlaps(d)) => Some("+"),
                _ if owned.iter().any(|e| e.overlaps(d)) => Some("@"),
                _ => None,
            };
            let copied: Vec<&Digit> = ty.placement.copied().filter(|d| self.levels.level(&d.level).is_some()).collect();
            let missing: Vec<&Digit> = all.iter().filter(|d| place(d).is_none() && !copied.iter().any(|c| c.overlaps(d))).collect();
            if let Placement::Full(_) = ty.placement {
                let other: Vec<_> = all.iter().filter_map(|d| Some((d, place(d)?))).collect();
                if let Some((d, at)) = other.first() {
                    // the levels in `@` are named, so `^` can only mean the rest
                    let sure = known == Some(true) || other.iter().all(|(_, at)| *at == "@");
                    self.n1(i, format!("`^` alone says that every level is the same, but `{d}` is in `{at}`: `{ty}`"), sure.then(write));
                }
            } else if let Some((d, at)) = copied.iter().find_map(|d| Some((d, place(d)?))) {
                let sure = known == Some(true) || missing.is_empty() && copied.iter().all(|d| place(d).is_none_or(|at| at == "@"));
                self.n1(i, format!("`{d}` is in both `^` and `{at}`: `{ty}`"), sure.then(write));
            } else if let Some((_, d)) = copied.iter().enumerate().find(|(k, d)| copied[..*k].iter().any(|e| e.overlaps(d))) {
                self.n1(i, format!("`{d}` is in `^` twice: `{ty}`"), missing.is_empty().then(write));
            } else if let [d, ..] = missing[..] {
                let each = join(&missing);
                let help = match known {
                    Some(true) => write(),
                    // the rule of the result has said what it must be
                    Some(false) => continue,
                    None => match self.as_read(&out.name, ty, &missing) {
                        Some((right, by)) => format!("write `{} : {right}`, because `{by}` reads it in these pieces", out.name),
                        None => format!("say what each `{}` has: `^{d}` if it is the same on all, `{d}` in `/` or `+` if each has a part, or `@{d}:0` if only the first has it", d.level),
                    },
                };
                self.n1(i, format!("nothing says how the value is placed over `{each}`: `{ty}`"), Some(help));
            } else if let Placement::Full(_) = right.placement {
                self.n1(i, format!("a value that is the same on every level is written with one `^`: `{ty}`"), Some(write()));
            }
        }
    }

    /// `ty` with the pieces in which every line reads the value `v`, and the first of these lines. `None` if they differ, or leave out one of the
    /// `missing` digits.
    fn as_read(&self, v: &ValueName, ty: &Type, missing: &[&Digit]) -> Option<(Type, InstrRef)> {
        let readers = self.readers.get(v)?;
        let mut all = readers.iter().flat_map(|r| self.all[*r].instr.op.written_axes()).filter(|x| x.value == *v).map(|x| x.axes.iter().map(|a| &a.split));
        let first: Vec<_> = all.next()?.collect();
        let mut right = ty.clone();
        if first.len() != ty.axes.len() || !all.all(|x| x.eq(first.iter().copied())) {
            return None;
        }
        right.axes.iter_mut().zip(first).for_each(|(a, split)| a.split = split.clone());
        let s = State::of(&right);
        let fits = |a: &Axis| self.product(&a.split).is_some_and(|c| a.size.cells().is_some_and(|n| c > 0 && n % c == 0));
        if !missing.iter().all(|d| s.split().any(|e| e == *d)) || !right.axes.iter().all(fits) {
            return None;
        }
        Some((results::repaired(&self.levels.digits(), &s, &right)?, self.at(readers[0])))
    }

    fn n1(&mut self, i: usize, detail: String, help: Option<String>) {
        let f = SystemFinding { help, ..self.finding(i, Rule::N1, detail) };
        self.report.violations.push(f);
    }

    /// SP1.
    fn splits(&mut self) {
        let splits = &self.part.program.splits;
        for (i, x) in splits.iter().enumerate() {
            let line = self.first + i;
            if self.part.head.is_some() {
                self.bad_line(line, Rule::SP1, "`split` lines in a named program are not supported yet".to_string());
                continue;
            }
            match self.levels.level(&x.level) {
                None => self.bad_line(line, Rule::SP1, format!("the split level `{}` must be a level of the topology, which has {}", x.level, codes(self.levels.levels.iter().map(|l| &l.name)))),
                Some(l) => {
                    let product = x.parts.iter().try_fold(1usize, |a, b| a.checked_mul(*b));
                    if product != Some(l.count) {
                        self.bad_line(line, Rule::SP1, format!("the product of the digits must be the count of `{}`, {}: `{x}`", x.level, l.count));
                    }
                }
            }
            if splits[..i].iter().any(|y| y.level == x.level) {
                self.help_line(line, Rule::SP1, format!("`{}` must have only one `split` line", x.level), "leave out one of them".to_string());
            }
        }
    }

    /// RT3 · RT4 · ME5.
    fn returned(&mut self) {
        let line = self.first + self.part.program.splits.len() + self.part.program.height();
        for (k, r) in self.part.returns.iter().enumerate() {
            if self.part.returns[..k].contains(r) {
                self.help_line(line, Rule::RT3, format!("`{r}` is returned twice, and its name says which result it is"), "name it once".to_string());
            } else {
                self.returns(line, r);
            }
        }
    }

    /// `line` returns the value `r`.
    fn returns(&mut self, line: usize, r: &'a ValueName) {
        if !self.makers.contains_key(r) {
            let detail = format!("no instruction makes `{r}`, which is returned");
            let help = self.unread_like(r);
            self.report.violations.push(SystemFinding { rule: Rule::RT3, line, at: None, detail, help });
        }
        if let Some((i, ty)) = self.makers.get(r).and_then(|m| m.first()).zip(self.made(r)) {
            let partial = State::of(ty).partial;
            if !partial.is_empty() {
                // after another mistake, such as a whole value in every summand, adding up would give a wrong value
                let help = self.report.violations.is_empty().then(|| match self.adding(r, &partial) {
                    Some((lines, whole, _)) => format!("add {} before it, and return `{whole}`", added(&lines)),
                    None => format!("instead, return the result of {}", self.added_up(r, &partial)),
                });
                let detail = format!("the returned value `{r}` is still a partial sum over `{}` where `{}` makes it: `{ty}`", join(&partial), self.at(*i));
                self.report.violations.push(SystemFinding { rule: Rule::RT4, line, at: None, detail, help });
            }
        }
        if let Some(m) = self.made(r).and_then(|ty| self.topology.elsewhere(ty)) {
            self.help_line(line, Rule::ME5, format!("the returned value must be in the default memory, but `{r}` is in `{m}`"), format!("copy `{r}` to the default memory, and return that"));
        }
    }

    /// One all_reduce for each level, the inner ones first (L8).
    fn added_up(&self, v: &ValueName, partial: &[Digit]) -> String {
        let mut levels: Vec<&Name> = vec![];
        for d in partial {
            if !levels.contains(&&d.level) {
                let at = levels.iter().position(|l| self.levels.inside(&d.level, l)).unwrap_or(levels.len());
                levels.insert(at, &d.level);
            }
        }
        let one = self.reduction(v, levels[0], partial);
        let more: String = levels[1..].iter().map(|l| self.group_and_order(l, partial)).map(|(group, order)| format!(", then one with `group={group}` and `order={order}`")).collect();
        format!("`{one}`{more}")
    }

    /// `all_reduce y.p group=chip op=sum order=[0 1]`
    fn reduction(&self, v: &ValueName, level: &Name, partial: &[Digit]) -> String {
        let (group, order) = self.group_and_order(level, partial);
        format!("all_reduce {v} group={group} op=sum order={order}")
    }

    fn group_and_order(&self, level: &Name, partial: &[Digit]) -> (ReduceGroup, ReduceOrder) {
        let here: Vec<Digit> = partial.iter().filter(|d| d.level == *level).cloned().collect();
        let group = ReduceGroup::over(level, &here, self.levels.level(level).map_or(0, |l| l.parts.len()));
        (group, self.levels.product(&here).map_or_else(ReduceOrder::any, ReduceOrder::up))
    }

    /// The lines that add up `v`, one for each level with the inner ones first (L8), and what the last one makes: its name, and itself.
    /// `y.p` → `nvswitch:ar1: all_reduce y.p … → y : …  after(chip:m1)`. `None` if a line here cannot do it.
    fn adding(&self, v: &ValueName, partial: &[Digit]) -> Option<(Vec<String>, ValueName, InstrRef)> {
        let (ty, m) = (self.made(v)?, *self.makers.get(v)?.first()?);
        if self.added || self.topology.elsewhere(ty).is_some() {
            return None;
        }
        let mut levels: Vec<&Level> = partial.iter().map(|d| self.levels.level(&d.level)).collect::<Option<_>>()?;
        levels.sort_by_key(|l| std::cmp::Reverse(self.levels.levels.iter().position(|k| k.name == l.name)));
        levels.dedup_by_key(|l| &l.name);
        let free = |n: &ValueName| !self.makers.contains_key(n) && self.around(n).is_none() && !self.part.program.every().iter().any(|p| p.instr.outs().any(|o| o.name == *n));
        let with = |s: &str| ValueName { suffix: v.suffix.iter().cloned().chain(Name::new(s)).collect(), ..v.clone() };
        let mut whole = v.clone();
        if whole.suffix.pop().is_none_or(|s| s.as_str() != "p") || !free(&whole) {
            whole = with("sum");
        }
        let (mut lines, mut x, mut by, mut state) = (vec![], v.clone(), self.at_home(m), State::of(ty));
        for (k, l) in levels.iter().enumerate() {
            let (here, rest): (Vec<Digit>, _) = state.partial.into_iter().partition(|d| d.level == l.name);
            state.partial = rest;
            let y = if k + 1 == levels.len() { whole.clone() } else { with(l.name.as_str()) };
            let used = |id: &InstrId| self.part.program.every().iter().any(|p| p.binary == l.link && p.instr.id == *id);
            let id = (1..).filter_map(|n| Some(InstrId { name: Name::new(&format!("ar{n}"))?, ..self.all[m].instr.id.clone() })).find(|id| !used(id))?;
            let to = InstrRef { section: None, binary: l.link.clone(), id };
            let made = results::repaired(&self.levels.digits(), &state, ty).filter(|_| free(&y))?;
            lines.push(format!("{to}: {} → {y} : {made}  {}", self.reduction(&x, &l.name, &here), After(&[by])));
            (x, by) = (y, to);
        }
        Some((lines, x, by))
    }
}

/// ``the line `…` ``
fn added(lines: &[String]) -> String {
    match lines {
        [one] => format!("the line `{one}`"),
        all => format!("the lines `{}`", all.join("` and `")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// Two programs with a `split` line each, which no named program can have yet, and with a `return` each.
    #[test]
    fn findings_after_the_first_program_are_on_their_lines() {
        let program = |name: &str| format!("\nprogram {name}\n  split chip = chip.a:2 × chip.b:1\n  chip:ld1: load x ← ext → x : {{tok:8}} f64 ^\n  return x\n");
        let text = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n{}{}", program("a on chip[0]"), program("b on chip[1]"));
        let r = SystemFile::parse("t", &text).unwrap().verify().unwrap();
        let line = |n: usize| text.lines().nth(n - 1).unwrap();
        let found: Vec<_> = r.violations.iter().map(|f| (f.rule, f.line, line(f.line).trim())).collect();
        assert_eq!(found, [(Rule::SP1, 6, "split chip = chip.a:2 × chip.b:1"), (Rule::SP1, 11, "split chip = chip.a:2 × chip.b:1"), (Rule::RT3, 13, "return x")]);
    }

    /// The lines of a program on 2 nodes of 4 chips: those of its violations, with the rules.
    #[test_case("  split chip = chip.a:2 × chip.b:1\n  return y" => "SP1 7, RT3 9"; "a digit too few, and a value that is not there")]
    #[test_case("  split node = node.a:2 × node.b:1\n  split chip = chip.a:3 × chip.b:2\n  return x" => "SP1 8"; "in the second split")]
    #[test_case("  split node = node.a:2 × node.b:1\n  split chip = chip.a:4 × chip.b:1\n  return x" => ""; "two levels")]
    #[test_case("  split chip = chip.a:4 × chip.b:1\n  split chip = chip.a:1 × chip.b:4\n  return x" => "SP1 8"; "one level twice")]
    fn split_and_return_lines(lines: &str) -> String {
        let (splits, end) = lines.split_at(lines.find("  return").unwrap());
        report(&format!("{splits}  chip:ld1: load x ← ext → x : {{tok:8}} f64 ^\n{end}\n"))
    }

    /// The first violation of a program on 2 nodes of 6 chips, with its help. A `load` leaves open what each device has.
    #[test_case("", "{t:6}" => "N1 nothing says how the value is placed over `node · chip`: `{t:6} f64` | say what each `node` has: `^node` if it is the same on all, `node` in `/` or `+` if each has a part, or `@node:0` if only the first has it"; "nothing")]
    #[test_case("", "{t:6/chip}" => "N1 nothing says how the value is placed over `node`: `{t:6/chip} f64` | say what each `node` has: `^node` if it is the same on all, `node` in `/` or `+` if each has a part, or `@node:0` if only the first has it"; "a level is missing")]
    #[test_case(SPLIT, "{t:6/chip.b} ^node" => "N1 nothing says how the value is placed over `chip.a`: `{t:6/chip.b} f64 ^node` | say what each `chip` has: `^chip.a` if it is the same on all, `chip.a` in `/` or `+` if each has a part, or `@chip.a:0` if only the first has it"; "a digit is missing")]
    #[test_case("", "{t:6} ^ @node:1" => "N1 `^` alone says that every level is the same, but `node` is in `@`: `{t:6} f64 ^ @node:1` | write `{t:6} f64 ^chip @node:1`"; "all levels, but not all have it")]
    #[test_case("", "{t:6/chip} ^" => "N1 `^` alone says that every level is the same, but `chip` is in `/`: `{t:6/chip} f64 ^` | "; "all levels, but one has pieces")]
    #[test_case("", "{t:6} ^node ^chip @node:1" => "N1 `node` is in both `^` and `@`: `{t:6} f64 ^node ^chip @node:1` | write `{t:6} f64 ^chip @node:1`"; "an owner and the same")]
    #[test_case("", "{t:6/chip} ^node ^chip" => "N1 `chip` is in both `^` and `/`: `{t:6/chip} f64 ^node ^chip` | "; "pieces and the same")]
    #[test_case("", "{t:6/chip} ^node ^node" => "N1 `node` is in `^` twice: `{t:6/chip} f64 ^node ^node` | write `{t:6/chip} f64 ^node`"; "twice")]
    #[test_case("", "{t:6} ^node ^node" => "N1 `node` is in `^` twice: `{t:6} f64 ^node ^node` | "; "twice, and nothing says what each chip has")]
    #[test_case("", "{t:6} ^node ^chip" => "N1 a value that is the same on every level is written with one `^`: `{t:6} f64 ^node ^chip` | write `{t:6} f64 ^`"; "one by one")]
    #[test_case(SPLIT, "{t:6} ^node ^chip.a ^chip.b" => "N1 a value that is the same on every level is written with one `^`: `{t:6} f64 ^node ^chip.a ^chip.b` | write `{t:6} f64 ^`"; "one by one, with digits")]
    #[test_case("", "{t:6} ^" => ""; "the same on every level")]
    #[test_case("", "{t:6/chip} ^node" => ""; "pieces")]
    #[test_case("", "{t:6} @node:1 @chip:0" => ""; "on one device")]
    #[test_case(SPLIT, "{t:6/chip.b} ^node ^chip.a" => ""; "pieces over a digit")]
    fn marks_of_a_load(split: &str, ty: &str) -> String {
        first(&format!("{split}  chip:ld1: load x ← ext → x : {}\n  return x\n", ty.replacen('}', "} f64", 1)))
    }

    /// How other lines read the value `x`, of which `ty` does not say how it is placed.
    #[test_case("{t:6}", &["x[t/chip]"] => "say what each `node` has"; "node is not said")]
    #[test_case("{t:6} ^node", &["x[t/chip]"] => "write `x : {t:6/chip} f64 ^node`, because `chip:e1` reads it in these pieces"; "one line")]
    #[test_case("{t:6} ^node", &["x[t/chip]", "x[t/chip]"] => "write `x : {t:6/chip} f64 ^node`, because `chip:e1` reads it in these pieces"; "two lines")]
    #[test_case("{t:6} ^node", &["x[t/chip]", "x[t]"] => "say what each `chip` has"; "one reads all of it")]
    #[test_case("{t:6} ^node", &["x[t]"] => "say what each `chip` has"; "nobody reads pieces")]
    #[test_case("{t:6}", &["x[t/node]"] => "say what each `node` has"; "chip is not said")]
    #[test_case("{t:6, h:6} ^node", &["x[t/chip, h/chip]"] => "say what each `chip` has"; "chip cuts two axes")]
    fn marks_that_other_lines_say(ty: &str, reads: &[&str]) -> String {
        let lines: String = reads.iter().enumerate().map(|(k, x)| format!("  chip:e{}: silu {x} → y{k} : {{t:6}} f64 ^  after(chip:ld1)\n", k + 1)).collect();
        let first = first(&format!("  chip:ld1: load x ← ext → x : {}\n{lines}  return y0\n", ty.replacen('}', "} f64", 1)));
        first.split_once(" | ").unwrap().1.split(':').take(if first.contains("because") { 9 } else { 1 }).collect::<Vec<_>>().join(":")
    }

    /// No type is recommended that is a mistake too: 7 cells have no 4 equal pieces.
    #[test]
    fn a_reader_with_pieces_that_do_not_fit() {
        let lines = "  chip:ld1: load x ← ext → x : {t:7} f64\n  chip:e1: silu x[t/chip] → y : {t:7/chip} f64  after(chip:ld1)\n  return y\n";
        let text = format!("topology\n  level chip device\n  level node = chip × 4  nvswitch\n\nprogram\n{lines}");
        let r = System::parse("t", &text).unwrap().verify().unwrap();
        let n1 = r.violations.iter().find(|f| f.rule == Rule::N1).unwrap();
        assert!(n1.help.as_ref().unwrap().starts_with("say what each `chip` has"), "{n1:?}");
    }

    /// The rule of the result says what each device has, so the help is the type.
    #[test_case("{t:6/chip}" => "N1 nothing says how the value is placed over `node`: `{t:6/chip} f64` | write `{t:6/chip} f64 ^node`"; "a level is missing")]
    #[test_case("{t:6/chip} ^" => "N1 `^` alone says that every level is the same, but `chip` is in `/`: `{t:6/chip} f64 ^` | write `{t:6/chip} f64 ^node`"; "all levels, but one has pieces")]
    #[test_case("{t:6/chip} ^node" => ""; "right")]
    fn marks_of_a_computed_value(ty: &str) -> String {
        first(&format!("  chip:ld1: load x ← ext → x : {{t:6/chip}} f64 ^node\n  chip:e1: silu x[t/chip] → y : {}  after(chip:ld1)\n  return y\n", ty.replacen('}', "} f64", 1)))
    }

    /// The help of OP2 already has the marks, so a missing one is not a second mistake.
    #[test]
    fn a_wrong_type_without_a_mark_is_one_mistake() {
        assert_eq!(report("  chip:ld1: load x ← ext → x : {t:8/chip} f64 ^node\n  chip:e1: silu x[t/chip] → y : {t:8/node} f64  after(chip:ld1)\n  return y\n"), "OP2 8");
    }

    /// The loop `i` is not a level: `^` alone stands next to `/i` and `+i`.
    #[test_case("^ +i" => ""; "the same on every device, and a part of the sum over the rounds")]
    #[test_case("^node ^chip +i" => "N1 a value that is the same on every level is written with one `^`: `{h:4} f64 ^node ^chip +i` | write `{h:4} f64 ^ +i`"; "one by one")]
    #[test_case("+i" => "N1 nothing says how the value is placed over `node · chip`: `{h:4} f64 +i` | write `{h:4} f64 ^ +i`"; "only the loop")]
    #[test_case("^" => "OP2 `matmul` of these inputs gives `{h:4} f64 ^ +i`, but the line says `{h:4} f64 ^` | write `p : {h:4} f64 ^ +i`"; "the same is not added up")]
    fn marks_in_a_loop(marks: &str) -> String {
        let loads = "  chip:ld1: load x ← ext → x : {t:6, h:4} f64 ^\n  chip:ld2: load w ← ext → w : {t:6} f64 ^\n";
        let body = format!("    chip:m1: matmul x[t/i, h], w[t/i] contract=t → p : {{h:4}} f64 {marks}\n    yield p\n");
        first(&format!("{loads}  chip:lp1: loop i:2 → y : {{h:4}} f64 ^  after(chip:ld1, chip:ld2)\n{body}  return y\n"))
    }

    const SPLIT: &str = "  split chip = chip.a:2 × chip.b:3\n";

    fn first(lines: &str) -> String {
        let text = format!("topology\n  level chip device\n  level node = chip × 6  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n{lines}");
        let r = System::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}")).verify().unwrap();
        r.violations.first().map(|f| format!("{} {} | {}", f.rule, f.detail, f.help.as_deref().unwrap_or_default())).unwrap_or_default()
    }

    /// `y.p` sums `h` away, which is split as `split` says, and is returned.
    #[test_case("chip" => "`chip` where `chip:m1` makes it: `{} f64 ^node +chip`\nadd the line `nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1 2 3] → y : {} f64 ^  after(chip:m1)` before it, and return `y`"; "over one level")]
    #[test_case("(node·chip)" => "`node · chip` where `chip:m1` makes it: `{} f64 +node +chip`\nadd the lines `nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1 2 3] → y.p.chip : {} f64 +node ^chip  after(chip:m1)` and `ib:ar1: all_reduce y.p.chip group=node op=sum order=[0 1] → y : {} f64 ^  after(nvswitch:ar1)` before it, and return `y`"; "over two levels, the inner one first")]
    #[test_case("(chip.a·chip.b)" => "`chip.a · chip.b` where `chip:m1` makes it: `{} f64 ^node +chip.a +chip.b`\nadd the line `nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1 2 3] → y : {} f64 ^  after(chip:m1)` before it, and return `y`"; "over two digits of one level")]
    fn a_returned_partial_sum(split: &str) -> String {
        let same = if split.contains("node") { "" } else { " ^node" };
        let marks: String = split.trim_matches(['(', ')']).split('·').map(|d| format!(" +{d}")).collect();
        let (load, digits) = (|v: &str| format!("  chip:l{v}: load {v} ← ext → {v} : {{h:8/{split}}} f64{same}\n"), if split.contains('.') { "  split chip = chip.a:4 × chip.b:1\n" } else { "" });
        let sum = format!("  chip:m1: matmul a[h/{split}], b[h/{split}] contract=h → y.p : {{}} f64{same}{marks}  after(chip:la, chip:lb)\n");
        let r = verified(&format!("{digits}{}{}{sum}  return y.p\n", load("a"), load("b")));
        let [f] = &r.violations.into_iter().filter(|f| f.rule == Rule::RT4).collect::<Vec<_>>()[..] else { panic!("one is expected") };
        assert!(r.notes.iter().all(|n| n.rule != Rule::RT2), "said twice");
        format!("{}\n{}", f.detail.strip_prefix("the returned value `y.p` is still a partial sum over ").unwrap(), f.help.as_ref().unwrap())
    }

    /// `w` would be added once for each chip, so the advice cannot be to add up `y`.
    #[test]
    fn a_partial_sum_with_another_mistake_is_not_to_be_added_up() {
        let load = |v: &str, tail: &str| format!("  chip:l{v}: load {v} ← ext → {v} : {{t:4{tail}\n");
        let r = verified(&format!(
            "{}{}  chip:e1: sumsq a[t, h/chip] over=h → s.p : {{t:4}} f64 ^node +chip  after(chip:la)\n  chip:e2: add w[t], s.p[t] → y : {{t:4}} f64 ^node +chip  after(chip:lw, chip:e1)\n  return y\n",
            load("a", ", h:8/chip} f64 ^node"),
            load("w", "} f64 ^")
        ));
        let found: Vec<_> = r.violations.iter().map(|f| (f.rule, f.help.as_deref())).collect();
        assert_eq!(found, [(Rule::O3, Some("nothing adds up `s.p`, so add the line `nvswitch:ar1: all_reduce s.p group=chip op=sum order=[0 1 2 3] → s : {t:4} f64 ^  after(chip:e1)` before it. Then read `s` in place of `s.p` here, and write `after(chip:lw, nvswitch:ar1)`")), (Rule::RT4, None)]);
    }

    /// Only partial sums are a mistake. Pieces are as good as the whole value, and padded cells are noted.
    #[test_case("{tok:8/chip} f64 ^node" => (vec![], 0); "split")]
    #[test_case("{tok:8} f64 ^" => (vec![], 0); "whole")]
    fn a_returned_value_that_is_no_partial_sum(ty: &str) -> (Vec<Rule>, usize) {
        let r = verified(&format!("  chip:ld1: load x ← ext → x : {ty}\n  return x\n"));
        (r.violations.iter().map(|f| f.rule).collect(), r.notes.iter().filter(|n| n.rule == Rule::RT2).count())
    }

    #[test]
    fn a_returned_value_with_padded_cells() {
        let r = verified("  chip:ld1: load x ← ext → x : {tok:7} f64 ^\n  chip:pd1: pad x axis=tok 7→8 → y : {tok:7▹8} f64 ^  after(chip:ld1)\n  return y\n");
        assert_eq!(r.violations, []);
        assert_eq!(r.notes.iter().map(|n| n.detail.as_str()).collect::<Vec<_>>(), ["the returned value `y` has padded cells: `{tok:7▹8} f64 ^` (SPEC-PROVISIONAL 6.2)"]);
    }

    /// Every value of `return` is looked at by itself.
    #[test_case("x.pd, s" => "RT2 `x.pd`"; "two values, one of them padded")]
    #[test_case("s, x.pd" => "RT2 `x.pd`"; "in another order")]
    #[test_case("s, z" => "RT3 no instruction makes `z`, which is returned"; "the second is not there")]
    #[test_case("s, x.pd, s" => "RT3 `s` is returned twice, and its name says which result it is, RT2 `x.pd`"; "one twice")]
    #[test_case("s, s.p" => "RT4 the returned value `s.p` is still a partial sum over `chip` where `chip:e1` makes it: `{} f64 ^node +chip`"; "the second is a partial sum")]
    fn several_returned_values(all: &str) -> String {
        let r = verified(&format!("  chip:ld1: load x ← ext → x : {{h:7}} f64 ^\n  chip:pd1: pad x axis=h 7→8 → x.pd : {{h:7▹8/chip}} f64 ^node  after(chip:ld1)\n  chip:e1: sumsq x.pd[h/chip] over=h → s.p : {{}} f64 ^node +chip  after(chip:pd1)\n  nvswitch:ar1: all_reduce s.p group=chip op=sum order=[0 1 2 3] → s : {{}} f64 ^  after(chip:e1)\n  return {all}\n"));
        assert!(r.violations.iter().all(|f| f.line == 11), "the line of return");
        let wrong = r.violations.iter().map(|f| format!("{} {}", f.rule, f.detail.split("; return").next().unwrap()));
        let padded = r.notes.iter().filter(|n| n.rule == Rule::RT2).map(|n| format!("RT2 {}", n.detail.split(' ').nth(3).unwrap()));
        wrong.chain(padded).collect::<Vec<_>>().join(", ")
    }

    #[test_case(1 => "N3 8"; "of every number")]
    #[test_case(2 => ""; "of 2")]
    fn padding_is_to_a_multiple(of: usize) -> String {
        report(&format!("  chip:ld1: load x ← ext → x : {{tok:..8}} f64 ^\n  chip:pd1: pad x axis=tok ..8→×{of} → y : {{tok:..8▹×{of}}} f64 ^  after(chip:ld1)\n  return y\n"))
    }

    fn report(program: &str) -> String {
        let r = verified(program);
        r.violations.iter().map(|f| format!("{} {}", f.rule, f.line)).collect::<Vec<_>>().join(", ")
    }

    fn verified(program: &str) -> SystemReport {
        let text = format!("topology\n  level chip device\n  level node = chip × 4  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n{program}");
        SystemFile::parse("t", &text).unwrap_or_else(|e| panic!("{e}\n{text}")).verify().unwrap()
    }
}
