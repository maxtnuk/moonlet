//! The static verifier: checks the rules of `SPEC.md` by looking at a [`System`] only, without running it.
//!
//! Results come in two kinds ([`SystemReport`]). What SPEC section 6 leaves undecided is never called a violation.
//! Mistakes that leave the text consistent (a different value or function of the same type) cannot be seen here, only by computing values (SPEC 4).

mod levels;
mod line;
mod loops;
mod sections;
mod state;
mod topology;

pub use crate::rule::Rule;
pub use levels::{Level, Levels, Switch};
pub use line::Line;
pub(crate) use state::{join, overlap, same_set};
pub use state::{transfer, Expected, Remark, State, Stored, Transfer};

use crate::error::TopologyError;
use crate::ops::{runs, Attr, Fate, Kind};
use crate::sections::SystemFile;
use crate::system::{order, Part, Placed, System};
use crate::topology::Topology;
use crate::types::*;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::Rc;

/// One statement about one line of a system file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemFinding {
    pub rule: Rule,
    /// Line number in the canonical text (from 1).
    pub line: usize,
    /// `None` for `program`, `split`, `return` and `yield` lines.
    pub at: Option<InstrRef>,
    /// What should be different, and how.
    pub detail: String,
}

impl fmt::Display for SystemFinding {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:<4} ", self.rule)?;
        if let Some(at) = &self.at {
            write!(f, "{at} ")?;
        }
        write!(f, "(line {}): {}", self.line, self.detail)
    }
}

/// The result of [`verify_system`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SystemReport {
    /// Broken rules.
    pub violations: Vec<SystemFinding>,
    /// Noted only: the rule is undecided, or SPEC defines no rule for the form.
    pub notes: Vec<SystemFinding>,
}

/// Checks a system file.
/// `Err` if no levels can be taken from the topology. This does not happen for a [`System`] that was read from text.
pub fn verify_system(s: &System) -> Result<SystemReport, TopologyError> {
    verify_parts(&s.topology, s.ops.len(), &[s.part()], Some(s.levels()?))
}

/// Checks a system file that can have several programs. The rules are applied to each program with its own devices, and then
/// those about the programs together (SPEC 3.7). `Err` as for [`verify_system`].
pub fn verify_file(s: &SystemFile) -> Result<SystemReport, TopologyError> {
    let unnamed = s.sections.iter().find(|s| s.head.is_none());
    verify_parts(&s.topology, s.ops.len(), &s.parts(), unnamed.map(|u| u.program.levels(&s.topology)).transpose()?)
}

/// `ops` is the number of `op` lines, and `levels` are those of an unnamed program.
fn verify_parts(t: &Topology, ops: usize, parts: &[Part], levels: Option<Levels>) -> Result<SystemReport, TopologyError> {
    let mut report = SystemReport::default();
    // the title, the topology and the op lines come before the first program, and a blank line before every program
    let mut titles = vec![first_program(t, ops)];
    for p in parts {
        titles.push(titles[titles.len() - 1] + p.program.splits.len() + p.program.height() + p.returns.iter().len() + 2);
    }
    let devices = sections::heads(t, parts, &titles, &mut report);
    if !report.violations.is_empty() {
        return Ok(report);
    }
    let order = order(&t.device, parts);
    let mut all = vec![];
    for k in 0..parts.len() {
        let l = devices[k].as_ref().map(|d| &d.levels).or(levels.as_ref()).expect("only a named program comes without levels, and it has devices");
        let order = order.iter().filter(|o| o.0 == k).map(|o| o.1).collect();
        all.push(Checker::new(t, parts, k, l, order, titles[k] + 1));
    }
    for c in &mut all {
        c.check(&mut Marks::of(c.part.program));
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
    let mut returning = parts.iter().enumerate().filter(|(_, p)| p.returns.is_some());
    let detail = match (returning.next(), returning.next()) {
        (None, _) => Some((titles[0], "one of the programs must return a value".to_string())),
        (_, Some((k, _))) => Some((titles[k + 1] - 2, "return in several programs is not supported yet".to_string())),
        _ => None,
    };
    report.violations.extend(detail.map(|(line, detail)| SystemFinding { rule: Rule::RT3, line, at: None, detail }));
    Ok(report)
}

/// What [`Checker::marks`] compares between all values of a program.
struct Marks<'a> {
    /// The digits that some type names.
    every: Vec<&'a Digit>,
    /// The actual size of every axis, and the first instruction that says so.
    sizes: HashMap<&'a Name, (Size, String)>,
}

/// Checks the lines of a program, or those inside of a loop, which have a checker of their own ([`loops`]).
/// Instructions are referred to by their position in `all`.
struct Checker<'a> {
    part: Part<'a>,
    levels: &'a Levels,
    /// The devices are of a kind added by an `element` line.
    added: bool,
    /// Values that a `move` of another program reads.
    sent: HashSet<&'a ValueName>,
    /// Grouped by binary, in the order of the names. Findings are reported in this order.
    all: Vec<&'a Placed>,
    /// Line number in the text, per instruction.
    lines: Vec<usize>,
    /// Line number of the first `split` line, or of what stands in its place.
    first: usize,
    /// The loop that the lines are in.
    inside: Option<loops::Inside<'a>>,
    /// Several if names repeat.
    by_id: HashMap<(&'a BinaryName, &'a InstrId), Vec<usize>>,
    /// The instructions that make a value. If there are several (F4), checking continues with the type of the first.
    makers: HashMap<&'a ValueName, Vec<usize>>,
    readers: HashMap<&'a ValueName, Vec<usize>>,
    /// The links between elements, for L10. `None` in a named program.
    joins: Option<Rc<topology::Joins>>,
    report: SystemReport,
}

impl<'a> Checker<'a> {
    /// The checker of program `k`. `order` is that of its lines, and `first` the number of the line after its title.
    fn new(t: &Topology, parts: &[Part<'a>], k: usize, levels: &'a Levels, order: Vec<usize>, first: usize) -> Checker<'a> {
        let part = parts[k];
        let program = part.program;
        let others = parts.iter().flat_map(|p| &p.program.instrs);
        let sent = others.filter_map(|p| match p.instr.op.kind() {
            Kind::Move { x, from } if part.name() == Some(from) => Some(x),
            _ => None,
        });
        let added = part.head.is_some_and(|h| h.on.kind != t.device);
        let joins = part.head.is_none().then(|| topology::Joins::of(t)).flatten().map(Rc::new);
        let empty = Checker {
            part, levels, added, sent: sent.collect(), all: vec![], lines: vec![], first, inside: None,
            by_id: HashMap::new(), makers: HashMap::new(), readers: HashMap::new(), joins, report: SystemReport::default(),
        };
        empty.with(&program.instrs, order, first + program.splits.len())
    }

    /// With these instructions, written in this order from line `at`.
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
            self.op(i);
            self.topology(i);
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
        SystemFinding { rule, line: self.lines[i], at: Some(self.at(i)), detail }
    }

    fn bad(&mut self, i: usize, rule: Rule, detail: String) {
        let f = self.finding(i, rule, detail);
        self.report.violations.push(f);
    }

    /// A violation on a `split` or `return` line.
    fn bad_line(&mut self, line: usize, rule: Rule, detail: String) {
        self.report.violations.push(SystemFinding { rule, line, at: None, detail });
    }

    fn note(&mut self, i: usize, rule: Rule, detail: String) {
        let f = self.finding(i, rule, detail);
        self.report.notes.push(f);
    }

    /// The type of a value, as written on the line that makes it.
    fn made(&self, v: &ValueName) -> Option<&'a Type> {
        match self.makers.get(v).and_then(|m| m.first()) {
            Some(m) => self.all[*m].instr.outs().find(|o| o.name == *v).map(|o| &o.ty),
            None => self.around(v).map(|g| g.ty),
        }
    }

    /// The instruction that makes a value, here or around the loop.
    fn maker(&self, v: &ValueName) -> Option<&'a Instr> {
        match self.makers.get(v).and_then(|m| m.first()) {
            Some(m) => Some(&self.all[*m].instr),
            None => self.around(v)?.maker,
        }
    }

    fn after(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        self.all[i].instr.after.iter().filter(|r| r.section.is_none()).filter_map(|r| self.by_id.get(&(&r.binary, &r.id))).flatten().copied()
    }

    /// F3 · F4 · F5 · F7.
    fn names(&mut self) {
        for i in 0..self.all.len() {
            let ins = &self.all[i].instr;
            let first = self.by_id[&(&self.all[i].binary, &ins.id)][0];
            if first != i {
                let line = self.lines[first];
                self.bad(i, Rule::F3, format!("instruction names must be unique, but line {line} has the same one"));
            } else if self.inside.as_ref().is_some_and(|n| n.ids.contains(&(&self.all[i].binary, &ins.id))) {
                self.bad(i, Rule::F3, "instruction names must be unique, but an instruction outside of the loop has the same one".to_string());
            }
            for (k, o) in ins.outs().enumerate() {
                let first = self.makers[&o.name][0];
                if first != i {
                    let other = self.at(first);
                    self.bad(i, Rule::F4, format!("value {} must be made by one instruction only, but {other} makes it too", o.name));
                } else if ins.outs().take(k).any(|p| p.name == o.name) {
                    self.bad(i, Rule::F4, format!("the results of an instruction must have different names: {}", o.name));
                } else if self.around(&o.name).is_some() {
                    self.bad(i, Rule::F4, format!("value {} must be made by one instruction only, but there is one with this name outside of the loop, or carried by it", o.name));
                }
            }
            for r in &ins.after {
                if let Some(why) = self.crosses(r) {
                    self.bad(i, Rule::LP6, why);
                } else if r.section.is_none() && !self.by_id.contains_key(&(&r.binary, &r.id)) {
                    self.bad(i, Rule::F5, format!("{r}, named in after, must exist"));
                }
            }
            for v in ins.op.inputs() {
                if self.made(v).is_none() && !self.hidden(i, v) {
                    self.bad(i, Rule::F7, format!("some instruction must make {v}, which is read here"));
                }
            }
        }
    }

    /// F6 · F8.
    fn order(&mut self) {
        // 0 not seen, 1 in progress, 2 done
        let mut seen = vec![0u8; self.all.len()];
        for root in 0..self.all.len() {
            if seen[root] != 0 {
                continue;
            }
            seen[root] = 1;
            let mut stack = vec![(root, self.after(root).collect::<Vec<_>>())];
            while let Some((i, todo)) = stack.last_mut() {
                let i = *i;
                match todo.pop() {
                    None => {
                        seen[i] = 2;
                        stack.pop();
                    }
                    Some(p) if seen[p] == 0 => {
                        seen[p] = 1;
                        stack.push((p, self.after(p).collect()));
                    }
                    Some(p) if seen[p] == 1 => {
                        let at = self.at(p);
                        self.bad(i, Rule::F6, format!("after leads back to this instruction through {at}; it must not form a cycle"));
                    }
                    Some(_) => {}
                }
            }
        }
        for i in 0..self.all.len() {
            for v in self.all[i].instr.reads() {
                let Some(m) = self.makers.get(v).cloned() else { continue };
                if !self.reaches(i, &m) {
                    let at = self.at(m[0]);
                    self.bad(i, Rule::F8, format!("{at}, which makes {v} read here, must be an ancestor through after"));
                }
            }
        }
    }

    /// Whether one of `goals` is an after ancestor of `i`. It is nearly always the direct parent, so no table of ancestors is built.
    fn reaches(&self, i: usize, goals: &[usize]) -> bool {
        if self.after(i).any(|p| goals.contains(&p)) {
            return true;
        }
        let mut stack: Vec<_> = self.after(i).collect();
        let mut seen: HashSet<_> = stack.iter().copied().collect();
        while let Some(p) = stack.pop() {
            if goals.contains(&p) {
                return true;
            }
            stack.extend(self.after(p).filter(|q| seen.insert(*q)));
        }
        false
    }

    /// DT2 · DT4.
    fn stored(&mut self, i: usize, ty: &Type, s: &State) {
        let (e, name) = (&ty.elem, ty.elem.dtype.name());
        match (&e.along, e.dtype.block()) {
            (Some(a), 1) => self.bad(i, Rule::DT2, format!("every cell of {name} is stored by itself, so it must be written without ({a}): {ty}")),
            (None, n) if n > 1 => self.bad(i, Rule::DT2, format!("{n} cells of {name} share a scale, so the type must say along which axis, as in {name}(<axis>): {ty}")),
            (Some(a), _) if s.axis(a).is_none() => self.bad(i, Rule::DT2, format!("{a}, along which cells of {name} share a scale, must be an axis of the value: {ty}")),
            _ => {}
        }
        if !s.partial.is_empty() && !e.dtype.adds() {
            self.bad(i, Rule::DT4, format!("values of {name} cannot be added, so none can be a partial sum: {ty}"));
        }
    }

    /// DT5 · DT6: how a result is stored.
    fn elem(&mut self, i: usize, want: &State, out: &Value) {
        let (found, state) = (&out.ty.elem, State::of(&out.ty));
        match &want.elem {
            Stored::As(want) if want != found => self.bad(i, Rule::DT5, format!("the element type of {} must be {want}, found {found}; only convert changes it", out.name)),
            Stored::Adds if !found.dtype.adds() => {
                let detail = format!("what is computed must have an element type whose values can be added, but {} is {found}; write another one, and convert the result", out.name);
                self.bad(i, Rule::DT5, detail);
            }
            Stored::Any if found.dtype.whole_scale() && state.split().next().is_some() => {
                let detail = format!("all cells of {} share a scale, but devices that convert only a piece would each choose their own; convert the value before it is split: {}", found.dtype.name(), out.ty);
                self.bad(i, Rule::DT6, detail);
            }
            _ => {}
        }
    }

    /// Marks on each value: N1 – N5.
    fn marks(&mut self, Marks { every, sizes }: &mut Marks<'a>) {
        for (i, out) in self.all.clone().into_iter().enumerate().flat_map(|(i, p)| p.instr.outs().map(move |o| (i, o))) {
            let s = State::of(&out.ty);
            self.stored(i, &out.ty, &s);
            if let Some(d) = s.doubled() {
                self.bad(i, Rule::N1, format!("digit {d} must appear in only one of /, + and @: {}", out.ty));
            }
            for (k, a) in out.ty.axes.iter().enumerate() {
                if out.ty.axes[..k].iter().any(|b| b.name == a.name) {
                    self.note(i, Rule::Outside, format!("axis {} appears twice in one type; SPEC has no rule for this", a.name));
                }
                let n = match a.size {
                    Size::Unknown => {
                        self.note(i, Rule::Outside, format!("axis {} has no size; this is outside SPEC section 1, so sizes are not checked", a.name));
                        continue;
                    }
                    Size::Exact(n) => Size::Exact(n),
                    Size::UpTo(max) => Size::UpTo(max),
                    Size::PaddedUpTo { max, parts, .. } => {
                        if parts < 2 {
                            self.bad(i, Rule::N3, format!("the padding of {a} must be to a multiple of 2 or more"));
                        }
                        Size::UpTo(max)
                    }
                    Size::Padded { actual, to, .. } => {
                        if to <= actual {
                            self.bad(i, Rule::N3, format!("the padded size of {a} must be larger than the actual size {actual}"));
                        }
                        Size::Exact(actual)
                    }
                };
                let (want, at) = sizes.entry(&a.name).or_insert_with(|| (n, self.at(i).to_string()));
                if *want != n {
                    let show = |s: Size| if let Some(max) = s.bound() { format!("..{max}") } else { s.most().unwrap_or_default().to_string() };
                    self.bad(i, Rule::N2, format!("the actual size of axis {} must be as in {at}, {}, found {}", a.name, show(*want), show(n)));
                }
            }
            let used: Vec<_> = s.split().chain(&s.partial).collect();
            let copied: Vec<_> = match &out.ty.placement {
                Placement::Full => used.clone(),
                Placement::Marks(m) => m.iter().filter(|m| m.kind == MarkKind::Replicated).map(|m| &m.digit).collect(),
            };
            let wrong: Vec<_> = copied.iter().filter(|d| used.iter().any(|u| overlap(u, d))).collect();
            if !wrong.is_empty() {
                self.bad(i, Rule::N4, format!("{} is split or partial here, so it must not be marked ^: {}", join(wrong), out.ty));
                continue;
            }
            let rest: Vec<_> = every.iter().copied().filter(|d| !used.contains(d)).collect();
            let as_wide = match &out.ty.placement {
                Placement::Full => true,
                Placement::Marks(_) => !used.is_empty() && same_set(&rest, &copied),
            };
            if !as_wide {
                let want = if used.is_empty() { "^".to_string() } else { join(rest.iter().map(|d| format!("^{d}"))) };
                self.note(i, Rule::N5, format!("if every replicated digit were marked, the tail would be {want}, found {} (SPEC 6.1)", out.ty));
            }
        }
    }

    /// Meaning of instructions (3.2 – 3.4).
    fn op(&mut self, i: usize) {
        let ins = &self.all[i].instr;
        if let Kind::Move { .. } = ins.op.kind() {
            return; // compared with the other program later
        }
        // if no instruction makes it, F7 has already said so
        let Some(made) = ins.op.inputs().into_iter().map(|v| self.made(v)).collect::<Option<Vec<_>>>() else { return };
        let t = transfer(&ins.op, &made);
        let (expected, others) = (t.expected.clone(), t.more.clone());
        self.report(i, t);
        let got = State::of(&ins.out.ty);
        let rule = ins.op.def().output_rule();
        let want = match expected {
            Some(Expected::Outside(what)) => {
                self.note(i, Rule::Outside, format!("SPEC defines no state rule for {what}, so the state is not checked"));
                return;
            }
            Some(Expected::Load) => {
                self.load(i, &got);
                return;
            }
            None => None,
            Some(Expected::Exact(want)) => {
                self.shape(i, rule, &want, &got);
                Some(want)
            }
            Some(Expected::Stage { mid, last }) => {
                let more = same_set(&got.partial, &mid.partial);
                let want = if more { mid } else { last };
                self.shape(i, rule, &want, &got);
                Some(want)
            }
            Some(Expected::Regrouped { mut state, read, made }) => {
                let new = |s: &State| -> Vec<Axis> { made.iter().filter_map(|n| s.axis(n).cloned()).collect() };
                let digits = |axes: Vec<Axis>| axes.into_iter().flat_map(|a| a.split).collect::<Vec<_>>();
                if digits(new(&state)) == digits(new(&got)) {
                    for a in state.axes.iter_mut().filter(|a| made.contains(&a.name)) {
                        a.split = got.axis(&a.name).map(|o| o.split.clone()).unwrap_or_default();
                    }
                }
                self.shape(i, rule, &state, &got);
                for axes in [read, new(&got)] {
                    if let Err(e) = runs(&axes, &|d| self.levels.count(d)) {
                        self.bad(i, Rule::L11, format!("every device must have one run of the cells of {}: {e}", join(&axes)));
                    }
                }
                Some(state)
            }
            Some(Expected::Pad { mut state, may_split }) => {
                for a in &mut state.axes {
                    let Some(o) = got.axis(&a.name).filter(|o| o.split != a.split) else { continue };
                    if !may_split.contains(&a.name) {
                        self.bad(i, Rule::PD5, format!("only a whole axis that is being padded can become split on this line: expected {a}, found {o}"));
                    }
                    a.split = o.split.clone();
                }
                self.shape(i, rule, &state, &got);
                Some(state)
            }
        };
        if let (Some(_), Kind::Collective(c)) = (&want, ins.op.kind()) {
            self.ask(i, |line, t| c.check(line, t));
        }
        self.cut_loads(i);
        self.pad_values(i, &made, &got);
        if let Some(want) = want {
            self.owner(i, &want, &got);
            self.elem(i, &want, &ins.out);
        }
        // the results after the first; nothing is known if the inputs do not say what they must be
        for (k, o) in ins.more.iter().enumerate() {
            let other = State::of(&o.ty);
            if let Some(want) = others.get(k) {
                if !want.same_shape(&other) {
                    self.bad(i, rule, format!("the result {} must be {want}, found {}", o.name, o.ty));
                }
                self.elem(i, want, o);
            }
            self.pad_values(i, &made, &other);
            if !same_set(&got.owner, &other.owner) {
                self.bad(i, Rule::O4, format!("all results of an instruction must be on the same devices: {} : {}, {} : {}", ins.out.name, ins.out.ty, o.name, o.ty));
            }
        }
    }

    fn report(&mut self, i: usize, t: Transfer) {
        t.broken.into_iter().for_each(|r| self.bad(i, r.rule, r.detail));
        t.open.into_iter().for_each(|r| self.note(i, r.rule, r.detail));
    }

    /// Lets an instruction check conditions of its own.
    fn ask(&mut self, i: usize, check: impl Fn(&Line, &mut Transfer)) {
        let mut t = Transfer::default();
        check(&Line { checker: self, at: i }, &mut t);
        self.report(i, t);
    }

    fn shape(&mut self, i: usize, rule: Rule, want: &State, got: &State) {
        if !want.same_shape(got) {
            self.bad(i, rule, format!("the output must be {want}, found {}", self.all[i].instr.out.ty));
        }
    }

    /// LD1 · LD2.
    fn load(&mut self, i: usize, got: &State) {
        let ins = &self.all[i].instr;
        if let Kind::Load { source, .. } = ins.op.kind() && *source != ins.out.name {
            self.bad(i, Rule::LD1, format!("the output must have the name of the input, {source}, found {}", ins.out.name));
        }
        let padded = got.axes.iter().any(|a| a.size.is_padded());
        if !got.partial.is_empty() || padded || !ins.after.is_empty() {
            self.bad(i, Rule::LD2, format!("a load has no partial sum, padding or after: {}", ins.out.ty));
        }
    }

    /// Cutting a value that was loaded whole (SPEC 6.3).
    fn cut_loads(&mut self, i: usize) {
        for x in self.all[i].instr.op.written_axes() {
            let Some(m) = self.maker(&x.value) else { continue };
            if !matches!(m.op.kind(), Kind::Load { .. }) {
                continue;
            }
            for (r, a) in x.axes.iter().zip(&m.out.ty.axes) {
                if r.name == a.name && a.split.is_empty() && !r.split.is_empty() {
                    self.note(i, Rule::LD3, format!("{} was loaded whole and its axis {} is read cut as /({}); whether that is intended depends on the placement (SPEC 6.3)", x.value, a.name, join(&r.split)));
                }
            }
        }
    }

    /// N6 · PD3 · PD4. `pad` is the only instruction that makes padding.
    fn pad_values(&mut self, i: usize, made: &[&Type], got: &State) {
        let op = &self.all[i].instr.op;
        let pads = op.computes("pad").and_then(|c| Some((c.axis("axis").ok()?, c.number("value").ok()?)));
        for a in &got.axes {
            let Some(value) = a.size.fill() else { continue };
            if let Some((_, v)) = pads.filter(|(axis, _)| a.name == **axis) {
                if v != value {
                    self.bad(i, Rule::PD3, format!("the padding value in the type must equal value={v}, found {a}"));
                }
                continue;
            }
            let from = match op.attrs() {
                [Attr::Renaming { from, to, .. }] if a.name == *to => std::slice::from_ref(from),
                [Attr::Unflatten { from, to }] if to.iter().any(|(n, _)| a.name == *n) => std::slice::from_ref(from),
                [Attr::Flatten { from, to }] if a.name == *to => from,
                _ => std::slice::from_ref(&a.name),
            };
            let read: Vec<u64> = made
                .iter()
                .flat_map(|t| &t.axes)
                .filter(|b| from.contains(&b.name))
                .filter_map(|b| b.size.fill())
                .collect();
            if !read.is_empty() && !read.contains(&value) {
                self.bad(i, Rule::N6, format!("the padding value must stay {{{}}} as in the value read, found {a}", read[0]));
            }
        }
        if let Some((axis, value)) = pads && value != 0 {
            if let Some(why) = self.summed(i, axis) {
                self.bad(i, Rule::PD4, format!("axis {axis} {why}, so its padding value must be 0, the identity of the sum, found {value}"));
            } else {
                self.note(i, Rule::PD4, format!("the padding value of axis {axis} is {value}, and the axis is never summed; whether cells that are thrown away must also be 0 is undecided (SPEC 6.5)"));
            }
        }
    }

    /// Whether an axis of the value made by `i` is summed away somewhere (following renames). What other programs do with it is not followed.
    fn summed(&self, i: usize, axis: &Name) -> Option<&'static str> {
        let mut stack = vec![(i, axis.clone())];
        let mut seen: HashSet<_> = stack.iter().cloned().collect();
        while let Some((m, axis)) = stack.pop() {
            let outs = self.all[m].instr.outs().map(|o| &o.name);
            if outs.clone().any(|v| self.sent.contains(v)) {
                return Some("goes to another program, where it may be summed");
            }
            if outs.clone().any(|v| self.yields().contains(v)) {
                return Some("is yielded by a loop, after which it may be summed");
            }
            for (v, &r) in outs.flat_map(|v| self.readers.get(v).into_iter().flatten().map(move |r| (v, r))) {
                let mut next = vec![];
                let op = &self.all[r].instr.op;
                match op.kind() {
                    Kind::Compute(c) => {
                        for k in op.operands().iter().enumerate().filter(|(_, o)| o.value == *v).map(|(k, _)| k) {
                            match c.fate(op, k, &axis) {
                                Fate::Summed => return Some("is summed later"),
                                Fate::Dropped => {}
                                Fate::Stays(name) => next.push(name),
                            }
                        }
                    }
                    Kind::Loop { .. } => return Some("goes into a loop, where it may be summed"),
                    _ => next.push(axis.clone()),
                }
                for next in next {
                    if seen.insert((r, next.clone())) {
                        stack.push((r, next));
                    }
                }
            }
        }
        None
    }

    /// O4 and SD1. What is computed from a value with an owner can be held only by that owner.
    fn owner(&mut self, i: usize, want: &State, got: &State) {
        let op = &self.all[i].instr.op;
        let kept = want.owner.iter().all(|c| got.owner.contains(c));
        let extra = got.owner.iter().any(|c| !want.owner.contains(c));
        let show = |s: &State| if s.owner.is_empty() { "all devices".to_string() } else { join(s.owner.iter().map(|c| format!("@{c}"))) };
        match op.kind() {
            Kind::Send { .. } if !kept || extra => self.bad(i, Rule::SD1, format!("the owner of the output must be {}, found {}", show(want), show(got))),
            _ if !kept => self.bad(i, Rule::O4, format!("the value read is held only by {}, so the output must have that owner too, found {}", show(want), show(got))),
            Kind::Collective(_) if extra => {
                self.bad(i, op.def().output_rule(), format!("the owner of the output must be that of the input, {}, found {}", show(want), show(got)))
            }
            _ => {}
        }
    }

    /// SP1.
    fn splits(&mut self) {
        let splits = &self.part.program.splits;
        for (i, x) in splits.iter().enumerate() {
            let line = self.first + i;
            if self.part.head.is_some() {
                self.bad_line(line, Rule::SP1, "split lines in a named program are not supported yet".to_string());
                continue;
            }
            match self.levels.level(&x.level) {
                None => self.bad_line(line, Rule::SP1, format!("the split level {} must be a level of the topology, which has {}", x.level, join(self.levels.levels.iter().map(|l| &l.name)))),
                Some(l) => {
                    let product = x.parts.iter().try_fold(1usize, |a, b| a.checked_mul(*b));
                    if product != Some(l.count) {
                        self.bad_line(line, Rule::SP1, format!("the product of the digits must be the count of {}, {}: {x}", x.level, l.count));
                    }
                }
            }
            if splits[..i].iter().any(|y| y.level == x.level) {
                self.bad_line(line, Rule::SP1, format!("{} must have only one split line", x.level));
            }
            if x.parts.iter().enumerate().any(|(k, n)| x.parts[..k].contains(n)) {
                self.bad_line(line, Rule::SP1, format!("two digits have the same name, so a reference to it is ambiguous: {x}"));
            }
        }
    }

    /// RT3.
    fn returned(&mut self) {
        let Some(r) = self.part.returns else { return };
        if !self.makers.contains_key(r) {
            let line = self.first + self.part.program.splits.len() + self.part.program.height();
            self.bad_line(line, Rule::RT3, format!("some instruction must make the returned value {r}"));
        }
    }

    /// Values nobody reads, and a returned value that is not whole (SPEC 6.2): there is no rule, so they are only noted.
    fn unread(&mut self) {
        let r = self.part.returns;
        for i in 0..self.all.len() {
            for name in self.all[i].instr.outs().map(|o| &o.name) {
                if Some(name) != r && !self.readers.contains_key(name) && !self.sent.contains(name) && !self.yields().contains(name) {
                    self.note(i, Rule::RT1, format!("{name} is neither read nor returned (SPEC 6.2)"));
                }
            }
        }
        let Some(&i) = r.and_then(|r| self.makers.get(r)).and_then(|m| m.first()) else { return };
        let Some(out) = self.all[i].instr.outs().find(|o| Some(&o.name) == r) else { return };
        let s = State::of(&out.ty);
        let padded = s.axes.iter().any(|a| a.size.is_padded());
        if s.split().next().is_some() || !s.partial.is_empty() || padded {
            self.note(i, Rule::RT2, format!("the returned value {} is not whole: {} (SPEC 6.2)", out.name, out.ty));
        }
    }
}

impl<'a> Marks<'a> {
    fn of(p: &'a crate::system::Program) -> Marks<'a> {
        let mut every: Vec<&Digit> = vec![];
        for t in p.every().into_iter().flat_map(|p| p.instr.outs()).map(|o| &o.ty) {
            let marks = match &t.placement {
                Placement::Full => &[][..],
                Placement::Marks(m) => m,
            };
            let ds = t.axes.iter().flat_map(|a| &a.split).chain(marks.iter().map(|m| &m.digit)).chain(t.owner.iter().map(|c| &c.digit));
            for d in ds {
                if !every.contains(&d) {
                    every.push(d);
                }
            }
        }
        Marks { every, sizes: HashMap::new() }
    }
}

/// The number of the line `program`, if `ops` lines are definitions.
pub(crate) fn first_program(t: &Topology, ops: usize) -> usize {
    t.to_string().lines().count() + 3 + if ops > 0 { ops + 1 } else { 0 }
}
