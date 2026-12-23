//! The text of device programs and of the run plan. **Provisional.** Reading is strict, as in `moonlet`: text that is not in
//! canonical form is an error, so text that is read prints back byte for byte.
//! Only a [`Decimal`](moonlet::Decimal) can be written in several ways; `split` writes the canonical one.

use crate::{Crew, Error, Fingerprint, Machine, MachineError};
use moonlet::ops::{Instructions, Kind, Party};
use moonlet::topology::MemoryLine;
use moonlet::{ops, Coord, Digit, Instr, InstrRef, Name, Op, OpDef, ParseError, ParseReason, Placed, Type, Value, ValueName};
use std::collections::HashMap;
use std::fmt::{self, Display};
use std::sync::Arc;

const PROGRAM_TITLE: &str = "moonlet device program (provisional)";
const PLAN_TITLE: &str = "moonlet run plan (provisional)";

/// What one device does. Devices that do the same share a program and differ only by their number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceProgram {
    /// The system that this program was made from.
    pub source: Fingerprint,
    /// The name of the program of the system that this device runs. `None` if it has none.
    pub section: Option<Name>,
    /// The devices of all named programs, in the order of the system. Empty if the program has no name.
    pub crews: Vec<Crew>,
    /// The levels of this program. For a named program, devices are numbered within it here; see [`DeviceProgram::local`].
    pub machine: Machine,
    /// The `memory` lines of the topology, unchanged. A program with a name has none (SPEC 1.2).
    pub memories: Vec<MemoryLine>,
    /// The definitions that the system brings (`op` lines).
    pub ops: Vec<Arc<OpDef>>,
    /// In the order of the system. All devices follow this order when they communicate.
    pub steps: Vec<Step>,
    /// Those of the returned values that this device holds, in the order of the system.
    pub returns: Vec<ValueName>,
}

/// How to find the type of a value.
type TypeOf<'a, 'f> = &'f dyn Fn(&ValueName) -> Option<&'a Type>;

/// The values that a program makes or receives, by name. Made by [`DeviceProgram::values`].
///
/// [`DeviceProgram::type_of`] looks at one line after the other, so whoever asks for every line should make this first. It borrows
/// the program, so the lines cannot change while it is there.
pub struct Values<'a> {
    own: HashMap<&'a ValueName, &'a Value>,
    /// Those around a loop, if these are the values inside of it.
    around: Option<&'a Values<'a>>,
}

impl<'a> Values<'a> {
    pub fn get(&self, value: &ValueName) -> Option<&'a Value> {
        self.own.get(value).copied().or_else(|| self.around?.get(value))
    }

    /// What the lines inside of the loop `i` see, which is one of the lines with these values. `carried` are the [`carried`] values of it.
    pub fn inside<'b>(&'b self, i: &'b Instr, carried: &'b [Value]) -> Values<'b> {
        let made = i.bodies.iter().flat_map(|b| &b.lines).flat_map(|p| p.instr.outs());
        Values { own: made.chain(carried).map(|v| (&v.name, v)).collect(), around: Some(self) }
    }
}

/// The values that a loop carries, under the names that they have inside of it. They have the types of the results (LP4).
pub fn carried(i: &Instr) -> Vec<Value> {
    let Kind::Loop { carry, .. } = i.op.kind() else { return vec![] };
    carry.iter().zip(i.outs()).map(|(c, o)| Value { name: c.name.clone(), ty: o.ty.clone() }).collect()
}

/// One line of a device program: the line of the system, or the receiving side of a `send`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    /// The name of the program of the system that has the line. It differs from that of the device on the sending side of a `move`.
    pub section: Option<Name>,
    /// The line of the system, unchanged. Its `after` can name instructions of other devices; this device does not wait for those.
    pub placed: Placed,
    /// This device gets the value from another one: a `send` that is written `recv`, or a `move` of its own program.
    pub receives: bool,
}

impl Step {
    /// The full name of the instruction, which is the same on all devices.
    pub fn id(&self) -> InstrRef {
        InstrRef { section: self.section.clone(), binary: self.placed.binary.clone(), id: self.placed.instr.id.clone() }
    }

    /// The values that this device reads for the line, also those that the lines inside of it read from outside.
    pub fn reads(&self) -> Vec<&ValueName> {
        match self.placed.instr.op.kind() {
            _ if self.receives => vec![],
            Kind::Move { x, .. } => vec![x],
            _ => self.placed.instr.reads(),
        }
    }
}

impl DeviceProgram {
    /// Reads the text of a `.prog` file. `file` is the name to use in errors.
    pub fn parse(file: &str, text: &str) -> Result<DeviceProgram, ParseError> {
        DeviceProgram::parse_with(file, text, &ops::known())
    }

    /// Like [`DeviceProgram::parse`], with another table of instructions than the default one.
    pub fn parse_with(file: &str, text: &str, known: &Instructions) -> Result<DeviceProgram, ParseError> {
        read(file, text, |c| {
            c.exact(PROGRAM_TITLE)?;
            let source = fingerprint(c)?;
            let (mut section, mut crews, mut splits, mut memories, mut ops) = (None, vec![], vec![], vec![], vec![]);
            let first = c.next()?;
            let machine = if let Some(name) = first.strip_prefix("section ") {
                let name = Name::new(name).ok_or_else(|| form("expected the name of a program"))?;
                loop {
                    match c.next()? {
                        "" => break,
                        line if defines(line, &mut ops, known)? => {}
                        line => crews.push(crew(line)?),
                    }
                }
                let own = crews.iter().find(|c| c.name == name).ok_or_else(|| form(format!("no line says which devices {name} has")))?;
                section = Some(name);
                own.machine.clone()
            } else {
                let levels = levels(first.strip_prefix("levels ").ok_or_else(|| form("expected a line that starts with 'levels '"))?)?;
                let mut line = c.next()?;
                while !line.is_empty() {
                    if line.starts_with("memory ") {
                        memories.push(MemoryLine::read_with(line, known)?);
                    } else if !defines(line, &mut ops, known)? {
                        splits.push(line.parse()?);
                    }
                    line = c.next()?;
                }
                let machine = Machine::new(levels, splits).map_err(misfit)?;
                fit(&memories, &machine)?;
                machine
            };
            c.exact("program")?;
            let (mut steps, mut returns) = (vec![], vec![]);
            while let Ok(line) = c.next() {
                let line = line.strip_prefix("  ").ok_or_else(|| form("expected a line indented by two spaces"))?;
                match line.strip_prefix("return ") {
                    Some(all) => returns = all.split(", ").map(str::parse).collect::<Result<_, _>>()?,
                    None if c.inside().next().is_some() => {
                        let text: String = std::iter::once(line).chain(c.inside()).flat_map(|l| ["  ", l, "\n"]).collect();
                        let placed = Placed::read_lines(&text, &ops, known).map_err(|e| {
                            c.at += e.line - 1;
                            e.reason
                        })?;
                        (0..c.inside().count()).try_for_each(|_| c.next().map(drop))?;
                        steps.push(Step { section: section.clone(), placed, receives: false });
                    }
                    None => steps.push(step(line, section.as_ref(), &ops, known)?),
                }
            }
            Ok(DeviceProgram { source, section, crews, machine, memories, ops, steps, returns })
        })
    }

    /// The type of a value that this program makes or receives.
    pub fn type_of(&self, value: &ValueName) -> Option<&Type> {
        self.made().find(|v| v.name == *value).map(|v| &v.ty)
    }

    /// All values that this program makes or receives, to find many of them.
    pub fn values(&self) -> Values<'_> {
        let mut all = HashMap::new();
        for v in self.made() {
            all.entry(&v.name).or_insert(v);
        }
        Values { own: all, around: None }
    }

    /// What a line of another program makes is not here, and its name can mean something else.
    fn made(&self) -> impl Iterator<Item = &Value> {
        self.steps.iter().filter(|s| s.section == self.section).flat_map(|s| s.placed.instr.outs())
    }

    /// The devices of the named program `name`.
    pub fn crew(&self, name: &Name) -> Result<&Crew, Error> {
        self.crews.iter().find(|c| c.name == *name).ok_or_else(|| Error::NoProgram { name: name.clone() })
    }

    /// The number of a device of the run within this program, which is the one that [`Machine`] uses.
    /// They are the same if the program has no name.
    pub fn local(&self, device: usize) -> Result<usize, Error> {
        let Some(name) = &self.section else { return Ok(device) };
        self.crew(name)?.devices.iter().position(|d| *d == device).ok_or_else(|| Error::NotRunning { device, name: name.clone() })
    }

    /// The devices that take part in a line of this program together with `device`, or `None` if it is not communication.
    /// Like [`DeviceProgram::group`], and for a `move` first the sender and then the receivers.
    pub fn members(&self, s: &Step, device: usize) -> Result<Option<Vec<usize>>, Error> {
        self.members_of(s, device, &|v| self.type_of(v))
    }

    /// Like [`DeviceProgram::members`], for whoever asks for many lines. `values` are those of this program.
    pub fn members_with(&self, s: &Step, device: usize, values: &Values) -> Result<Option<Vec<usize>>, Error> {
        self.members_of(s, device, &|v| values.get(v).map(|v| &v.ty))
    }

    fn members_of<'a>(&self, s: &Step, device: usize, type_of: TypeOf<'a, '_>) -> Result<Option<Vec<usize>>, Error> {
        let i = &s.placed.instr;
        let Kind::Move { from, .. } = i.op.kind() else { return self.group_of(i, device, type_of) };
        let to = self.crew(s.section.as_ref().ok_or(Error::Unnamed)?)?;
        let [sender] = self.crew(from)?.devices[..] else { return Err(unsupported("a move from several devices is not supported yet", &i.op)) };
        let mut all = vec![sender];
        for (k, d) in to.devices.iter().enumerate() {
            if to.machine.holds(&i.out.ty.owner, k)? {
                all.push(*d);
            }
        }
        Ok(Some(all))
    }

    /// The devices that take part in an instruction of this program together with `device`, or `None` if it is not communication.
    ///
    /// For a collective they are in the order of their numbers within the group, to which `order=[…]` refers.
    /// For `send` and `recv` they are the sender and the receiver. For `move`, see [`DeviceProgram::members`].
    ///
    /// All numbers are those of the run.
    pub fn group(&self, i: &Instr, device: usize) -> Result<Option<Vec<usize>>, Error> {
        self.group_of(i, device, &|v| self.type_of(v))
    }

    /// Like [`DeviceProgram::group`], with the values that the line sees. So `i` can be inside of a loop, see [`Values::inside`].
    pub fn group_with(&self, i: &Instr, device: usize, values: &Values) -> Result<Option<Vec<usize>>, Error> {
        self.group_of(i, device, &|v| values.get(v).map(|v| &v.ty))
    }

    fn group_of<'a>(&self, i: &Instr, device: usize, type_of: TypeOf<'a, '_>) -> Result<Option<Vec<usize>>, Error> {
        let Some(name) = &self.section else { return self.local_group(i, device, type_of) };
        let crew = self.crew(name)?;
        let group = self.local_group(i, self.local(device)?, type_of)?;
        Ok(group.map(|g| g.into_iter().map(|d| crew.devices[d]).collect()))
    }

    fn local_group<'a>(&self, i: &Instr, device: usize, type_of: TypeOf<'a, '_>) -> Result<Option<Vec<usize>>, Error> {
        let (m, op) = (&self.machine, &i.op);
        let c = match op.kind() {
            // the lines inside of a loop have groups of their own
            Kind::Load { .. } | Kind::Compute | Kind::Loop { .. } => return Ok(None),
            Kind::Move { .. } => return Err(unsupported("not supported yet", op)),
            Kind::Send { hops, .. } => {
                let (from, to) = m.ends(hops, device)?.ok_or_else(|| Error::NotAnEnd { device, line: op.to_string() })?;
                return Ok(Some(vec![from, to]));
            }
            // on the other devices of the group, no line of this program makes the value read
            Kind::Collective(c) if c.root(op).is_some() => return Err(unsupported("not supported yet", op)),
            Kind::Collective(c) => c,
        };
        let input = |x: &ValueName| type_of(x).ok_or_else(|| Error::NotMade { value: x.clone() });
        let inputs = op.inputs().into_iter().map(input).collect::<Result<Vec<_>, _>>()?;
        let group = match c.party(op, &inputs, &i.out.ty) {
            Party::Digits(digits) => m.group(&digits, device)?,
            Party::Pieces(digits) => {
                let group = m.group(&digits, device)?;
                // without order=, nothing on the line says which device has piece k, so it must be the k-th
                for (k, d) in group.iter().enumerate().filter(|_| op.order().is_none()) {
                    if m.piece(&digits, *d)? != k {
                        return Err(unsupported("pieces over several digits in another order than that of the split line are not supported yet without order=", op));
                    }
                }
                group
            }
            Party::Stage { level, sets, partial } => {
                if !m.covers(&partial, level) {
                    return Err(unsupported(format!("a stage over a part of {level} is not supported yet"), op));
                }
                m.stage(level, sets, device)?
            }
        };
        Ok(Some(group))
    }
}

fn unsupported(what: impl Into<String>, op: &Op) -> Error {
    Error::Unsupported { what: what.into(), line: op.to_string() }
}

impl Display for DeviceProgram {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{PROGRAM_TITLE}\nsource {}\n", self.source)?;
        match &self.section {
            None => {
                writeln!(f, "levels {}", self.machine.levels())?;
                self.memories.iter().try_for_each(|m| writeln!(f, "{m}"))?;
                self.machine.splits().iter().try_for_each(|s| writeln!(f, "{s}"))?;
            }
            Some(name) => {
                writeln!(f, "section {name}")?;
                self.crews.iter().try_for_each(|c| writeln!(f, "{c}"))?;
            }
        }
        self.ops.iter().try_for_each(|d| writeln!(f, "op {d}"))?;
        f.write_str("\nprogram\n")?;
        for s in &self.steps {
            f.write_str("  ")?;
            if s.section != self.section {
                s.section.iter().try_for_each(|n| write!(f, "{n}/"))?;
            }
            // the lines inside of a line are indented with it
            writeln!(f, "{}", s.to_string().replace('\n', "\n  "))?;
        }
        if self.returns.is_empty() {
            return Ok(());
        }
        writeln!(f, "  return {}", self.returns.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", "))
    }
}

impl Display for Step {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let line = self.placed.to_string();
        // the first ": " ends the name of the instruction
        f.write_str(&if self.receives { line.replacen(": send ", ": recv ", 1) } else { line })
    }
}

impl std::str::FromStr for Step {
    type Err = ParseReason;
    /// Reads a line of a program without a name.
    fn from_str(line: &str) -> Result<Step, ParseReason> {
        own_step(line, &[], &ops::known())
    }
}

/// Whether a line is the definition of an instruction, which is then added to `ops`.
fn defines(line: &str, ops: &mut Vec<Arc<OpDef>>, known: &Instructions) -> Result<bool, ParseReason> {
    let Some(def) = line.strip_prefix("op ") else { return Ok(false) };
    known.declare(ops, OpDef::read_with(def, known)?)?;
    Ok(true)
}

fn own_step(line: &str, ops: &[Arc<OpDef>], known: &Instructions) -> Result<Step, ParseReason> {
    let receives = line.split_once(": ").is_some_and(|(_, op)| op.starts_with("recv "));
    let placed = if receives { Placed::read_with(&line.replacen(": recv ", ": send ", 1), ops, known) } else { Placed::read_with(line, ops, known) }?;
    Ok(Step { section: None, placed, receives })
}

/// A line of the program `own`. `train/pcie:mv1: …` is a line of another one.
fn step(line: &str, own: Option<&Name>, ops: &[Arc<OpDef>], known: &Instructions) -> Result<Step, ParseReason> {
    let other = line.split_once(':').and_then(|(binary, _)| binary.split_once('/')).filter(|_| own.is_some());
    let Some((name, _)) = other else {
        let s = own_step(line, ops, known)?;
        let receives = s.receives || matches!(s.placed.instr.op.kind(), Kind::Move { .. });
        return Ok(Step { section: own.cloned(), receives, ..s });
    };
    let s = own_step(&line[name.len() + 1..], ops, known)?;
    Ok(Step { section: Some(Name::new(name).ok_or_else(|| form("expected the name of a program before '/'"))?), ..s })
}

/// `devices train on chip 0 1  levels chip × 2`. A program on a single device can have no levels.
impl Display for Crew {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "devices {} on {}", self.name, self.kind)?;
        self.devices.iter().try_for_each(|d| write!(f, " {d}"))?;
        let levels = self.machine.levels();
        if levels.is_empty() { Ok(()) } else { write!(f, "  levels {levels}") }
    }
}

fn crew(line: &str) -> Result<Crew, ParseReason> {
    let wrong = || form(format!("expected 'devices <program> on <kind> <number> …  levels …', found '{line}'"));
    let (left, all) = line.split_once("  levels ").map_or((line, None), |(l, r)| (l, Some(r)));
    let (name, rest) = left.strip_prefix("devices ").and_then(|l| l.split_once(" on ")).ok_or_else(wrong)?;
    let (kind, devices) = rest.split_once(' ').ok_or_else(wrong)?;
    let devices = devices.split(' ').map(|d| d.parse().map_err(|_| wrong())).collect::<Result<Vec<_>, _>>()?;
    let machine = Machine::new(all.map_or(Ok(vec![]), levels)?, vec![]).map_err(misfit)?;
    if devices.len() != machine.devices() {
        return Err(form(format!("the levels make {} devices, but there are {}: '{line}'", machine.devices(), devices.len())));
    }
    Ok(Crew { name: Name::new(name).ok_or_else(wrong)?, kind: Name::new(kind).ok_or_else(wrong)?, devices, machine })
}

/// Which device runs which program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunPlan {
    pub source: Fingerprint,
    pub devices: Vec<PlanLine>,
}

/// `device 5 node:1 chip:1 runs p0`, or `device 2 cpu cpu:0 runs p1` in a system with named programs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanLine {
    pub device: usize,
    /// The kind of device. `None` if the programs of the system have no names, because then there is only one kind.
    pub kind: Option<Name>,
    /// Outermost level first.
    pub coords: Vec<Coord>,
    /// Name of the file without `.prog`.
    pub program: Name,
}

impl RunPlan {
    /// Reads the text of `run.plan`. `file` is the name to use in errors.
    pub fn parse(file: &str, text: &str) -> Result<RunPlan, ParseError> {
        read(file, text, |c| {
            c.exact(PLAN_TITLE)?;
            let source = fingerprint(c)?;
            let mut devices = vec![];
            while let Ok(line) = c.next() {
                devices.push(plan_line(line).ok_or_else(|| form("expected 'device <number> [<kind>] <level>:<number> … runs <program>'"))?);
            }
            Ok(RunPlan { source, devices })
        })
    }
}

impl Display for RunPlan {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{PLAN_TITLE}\nsource {}\n", self.source)?;
        self.devices.iter().try_for_each(|d| writeln!(f, "{d}"))
    }
}

impl Display for PlanLine {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "device {}", self.device)?;
        self.kind.iter().try_for_each(|k| write!(f, " {k}"))?;
        self.coords.iter().try_for_each(|c| write!(f, " {c}"))?;
        write!(f, " runs {}", self.program)
    }
}

fn plan_line(line: &str) -> Option<PlanLine> {
    let (left, program) = line.strip_prefix("device ")?.split_once(" runs ")?;
    let mut left = left.split(' ').peekable();
    let device = left.next()?.parse().ok()?;
    let kind = left.next_if(|w| !w.contains(':')).map(Name::new);
    if kind == Some(None) {
        return None;
    }
    let coord = |c: &str| {
        let (level, index) = c.split_once(':')?;
        Some(Coord { digit: Digit { level: Name::new(level)?, part: None }, index: index.parse().ok()? })
    };
    Some(PlanLine { device, kind: kind.flatten(), coords: left.map(coord).collect::<Option<_>>()?, program: Name::new(program)? })
}

fn levels(s: &str) -> Result<Vec<(Name, usize)>, ParseReason> {
    s.split(", ").map(level).collect()
}

fn level(s: &str) -> Result<(Name, usize), ParseReason> {
    let l = s.split_once(" × ").and_then(|(l, n)| Some((Name::new(l)?, n.parse().ok()?)));
    l.ok_or_else(|| form(format!("expected '<level> × <count>', found '{s}'")))
}

fn form(reason: impl Into<String>) -> ParseReason {
    ParseReason::Form(reason.into())
}

/// Whether it is clear which memory a value is in, and who shares it.
fn fit(memories: &[MemoryLine], machine: &Machine) -> Result<(), ParseReason> {
    let default = memories.iter().filter(|m| m.from.is_none()).count();
    if default != 1 && !memories.is_empty() {
        return Err(form(format!("one memory must have no from, the default one, but {default} have none")));
    }
    let mut outermost: Option<&MemoryLine> = None;
    for (k, m) in memories.iter().enumerate() {
        if memories[..k].iter().any(|o| o.name == m.name) {
            return Err(form(format!("there are two memories {}", m.name)));
        }
        if let Some(from) = m.from.as_ref().filter(|f| memories.iter().all(|o| o.name != f.memory)) {
            return Err(form(format!("there is no memory {}: {m}", from.memory)));
        }
        if machine.has(&m.of) {
            continue;
        }
        let first = outermost.get_or_insert(m);
        if first.of != m.of {
            return Err(form(format!("{} and {} are not among the levels, but only one can be the name of the outermost group", first.of, m.of)));
        }
    }
    Ok(())
}

/// Levels that are written well, but do not make a machine.
fn misfit(e: MachineError) -> ParseReason {
    form(e.to_string())
}

fn fingerprint(c: &mut Cursor) -> Result<Fingerprint, ParseReason> {
    c.after("source ")?.parse().map_err(|e: Error| form(e.to_string()))
}

/// Consumes lines from the front.
struct Cursor<'a> {
    lines: std::str::Lines<'a>,
    /// Number of the line last read (from 1).
    at: usize,
}

impl<'a> Cursor<'a> {
    fn next(&mut self) -> Result<&'a str, ParseReason> {
        self.at += 1;
        self.lines.next().ok_or_else(|| form("the text ends too early"))
    }

    /// The lines inside of the last one, without the indentation of that one.
    fn inside(&self) -> impl Iterator<Item = &'a str> + use<'a> {
        self.lines.clone().map_while(|l| l.strip_prefix("  ").filter(|l| l.starts_with("  ")))
    }

    fn after(&mut self, start: &str) -> Result<&'a str, ParseReason> {
        self.next()?.strip_prefix(start).ok_or_else(|| form(format!("expected a line that starts with '{start}'")))
    }

    fn exact(&mut self, want: &str) -> Result<(), ParseReason> {
        if self.next()? == want { Ok(()) } else { Err(form(format!("expected '{want}'"))) }
    }
}

/// Reads with `item`, which may be lenient about spacing, and then compares with the canonical text.
fn read<T: Display>(file: &str, text: &str, item: impl FnOnce(&mut Cursor) -> Result<T, ParseReason>) -> Result<T, ParseError> {
    let fail = |line, reason| ParseError { file: file.to_string(), line, column: 0, reason, rule: None };
    let mut c = Cursor { lines: text.lines(), at: 0 };
    let x = item(&mut c).map_err(|e| fail(c.at, e))?;
    let canonical = x.to_string();
    if canonical != text {
        let same = canonical.split('\n').zip(text.split('\n')).take_while(|(a, b)| a == b).count();
        let want = canonical.split('\n').nth(same).unwrap_or("");
        return Err(fail(same + 1, form(format!("the canonical form has '{want}' here"))));
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::ops::{AttrKind, Collective, Instruction, Syntax};
    use moonlet::verify::{Expected, Transfer};
    use test_case::test_case;

    /// Chip 1 of a program on chips 0 and 1; device 2 is the processor that prepares its input.
    const TRAIN: &str = "moonlet device program (provisional)
source fnv1a64:0000000000000000
section train
devices prep on cpu 2
devices train on chip 0 1  levels chip × 2
op twice x{*} → {*}

program
  pcie:mv1: move x from=prep → x : {tok:8} f64 @chip:1  after(prep/cpu:m1)
  chip:e1: twice x[tok] → y : {tok:8} f64 @chip:1  after(pcie:mv1)
  return y
";

    fn train() -> DeviceProgram {
        DeviceProgram::parse("t", TRAIN).unwrap()
    }

    #[test]
    fn definitions_are_there_in_a_named_program_too() {
        assert_eq!(train().ops.len(), 1);
        assert_eq!(train().to_string(), TRAIN);
    }

    #[test_case("section train", "section test", 7; "a program without devices")]
    #[test_case("× 2", "× 3", 5; "too few devices")]
    #[test_case("  chip:e1: twice", "  chip:e1: thrice", 10; "an unknown instruction")]
    #[test_case("tok:8} f64 @chip:1  after(p", "tok:8} f64  @chip:1  after(p", 9; "a space too many")]
    fn errors_are_on_their_line(old: &str, new: &str, line: usize) {
        assert_eq!(DeviceProgram::parse("t", &TRAIN.replacen(old, new, 1)).unwrap_err().line, line);
    }

    #[test]
    fn a_move_goes_from_the_sender_to_the_devices_that_hold_the_result() {
        let p = train();
        assert_eq!(p.members(&p.steps[0], 1).unwrap(), Some(vec![2, 1]));
        assert_eq!(p.members(&p.steps[1], 1).unwrap(), None);
    }

    #[test]
    fn only_the_side_that_sends_reads() {
        let mut step = train().steps.remove(0);
        assert_eq!(step.reads(), Vec::<&ValueName>::new());
        step.receives = false;
        assert_eq!(step.reads(), [&"x".parse().unwrap()]);
    }

    #[test]
    fn devices_are_counted_within_their_program() {
        let text = TRAIN.replace("cpu 2", "cpu 0").replace("chip 0 1", "chip 1 2");
        let mut p = DeviceProgram::parse("t", &text).unwrap();
        assert_eq!([p.local(1).unwrap(), p.local(2).unwrap()], [0, 1]);
        assert!(matches!(p.local(0), Err(Error::NotRunning { device: 0, .. })));
        p.section = None;
        assert_eq!(p.local(2).unwrap(), 2);
    }

    const MEMORIES: &str = "moonlet device program (provisional)
source fnv1a64:0000000000000000
levels chip × 2, core × 6
memory ram of board  dram size=16GiB
memory hbm of chip  dram size=1536MiB align=64  from ram bw=32
memory scratch of core  scratchpad size=512KiB  from hbm
split core = core⟨3⟩ × core⟨2⟩
op twice x{*} → {*}

program
  core:ld1: load x ← ext → x : {tok:8} f64 ^
  return x
";

    /// `board` is not among the levels, so it is the group of all devices.
    #[test]
    fn memories_of_every_level() {
        let p = DeviceProgram::parse("t", MEMORIES).unwrap();
        assert_eq!(p.to_string(), MEMORIES);
        assert_eq!(p.memories.iter().map(|m| (m.name.as_str(), p.machine.sharing(&m.of))).collect::<Vec<_>>(), [("ram", 12), ("hbm", 6), ("scratch", 1)]);
    }

    #[test_case("of core", "of rack" => "board and rack are not among the levels, but only one can be the name of the outermost group"; "two groups without a level")]
    #[test_case("size=16GiB", "size=16GiB  from hbm" => "one memory must have no from, the default one, but 0 have none"; "no default memory")]
    #[test_case(" align=64  from ram bw=32", "" => "one memory must have no from, the default one, but 2 have none"; "two default memories")]
    #[test_case("memory scratch", "memory hbm" => "there are two memories hbm"; "a name twice")]
    #[test_case("  from hbm", "  from l2" => "there is no memory l2: memory scratch of core  scratchpad size=512KiB  from l2"; "from nowhere")]
    #[test_case("scratchpad size", "sram size" => "unknown kind of memory 'sram'; there are cache, dram, scratchpad. Another one has to be registered in the program that reads the file (moonlet::memory::register)"; "an unknown kind")]
    #[test_case("16GiB", "16384MiB" => "the canonical form has 'memory ram of board  dram size=16GiB' here"; "a size in another unit")]
    #[test_case("memory ram of board  dram size=16GiB\n", "" => "one memory must have no from, the default one, but 0 have none"; "the default memory is missing")]
    fn wrong_memories(old: &str, new: &str) -> String {
        assert!(MEMORIES.contains(old));
        DeviceProgram::parse("t", &MEMORIES.replacen(old, new, 1)).unwrap_err().reason.to_string()
    }

    /// An instruction that puts pieces together, but has no `order=`.
    struct Join(Syntax);

    impl Instruction for Join {
        fn syntax(&self) -> &Syntax {
            &self.0
        }
        fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
            Kind::Collective(self)
        }
        fn transfer(&self, _: &Op, _: &[&Type], _: &mut Transfer) -> Option<Expected> {
            None
        }
    }

    impl Collective for Join {
        fn party<'a>(&self, _: &'a Op, inputs: &[&Type], _: &Type) -> Party<'a> {
            Party::Pieces(inputs[0].axes[0].split.clone())
        }
    }

    #[test_case("node·chip" => Ok(Some(vec![0, 1, 2, 3])); "in the order of the devices")]
    #[test_case("chip·node" => Err("pieces over several digits in another order".to_string()); "in another order")]
    fn pieces_without_an_order(split: &str) -> Result<Option<Vec<usize>>, String> {
        let mut known = Instructions::standard();
        known.add(Join(Syntax::names("gather_up", 1).attr("group", AttrKind::Level))).unwrap();
        let text = format!("{PROGRAM_TITLE}\nsource fnv1a64:0000000000000000\nlevels node × 2, chip × 2\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:4/({split})}} f64\n  ib:j1: gather_up x group=node → y : {{t:4}} f64 ^  after(chip:ld1)\n");
        let p = DeviceProgram::parse_with("t", &text, &known).unwrap();
        p.members(&p.steps[1], 3).map_err(|e| {
            let Error::Unsupported { what, .. } = e else { panic!("{e}") };
            what.split(" than ").next().unwrap().to_string()
        })
    }

    /// The table gives what looking at the lines gives. The sending side of a `move` belongs to the other program, whose `x` is not
    /// the one here; and of two values with one name, which `split` never makes, the first counts.
    #[test]
    fn the_table_of_values_says_the_same_as_the_lines() {
        let text = "moonlet device program (provisional)
source fnv1a64:0000000000000000
section prep
devices prep on cpu 0
devices train on chip 1 2  levels chip × 2

program
  cpu:ld1: load w ← ext → w : {tok:8} f64 ^
  train/pcie:mv1: move w from=prep → x : {tok:8/chip} f64  after(cpu:ld1)
  cpu:e1: silu w[tok] → y : {tok:8} f64 ^  after(cpu:ld1)
  cpu:e2: convert w[tok] → y : {tok:8} f32 ^  after(cpu:ld1)
";
        let p = DeviceProgram::parse("t", text).unwrap();
        let values = p.values();
        let shown = |name: &str| {
            let name = name.parse().unwrap();
            assert_eq!(values.get(&name).map(|v| &v.ty), p.type_of(&name), "{name}");
            values.get(&name).map(|v| v.ty.to_string())
        };
        assert_eq!(["w", "x", "y", "z"].map(shown), [Some("{tok:8} f64 ^".to_string()), None, Some("{tok:8} f64 ^".to_string()), None]);
        assert_eq!(p.members_with(&p.steps[1], 0, &values).unwrap(), Some(vec![0, 1, 2]));
    }
}
