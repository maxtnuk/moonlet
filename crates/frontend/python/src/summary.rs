//! What `print` says of a plan: which piece each device has, what it computes and what it sends. Everything is in the plan already.

use crate::programs::work;
use moonlet::memory::Piece;
use moonlet::ops::Kind;
use moonlet::{Coord, Instr, Layer, Name, Op, Placed, SystemFile, Type, counted};
use moonlet_split::{DEVICES, DeviceLine, DeviceList, DeviceProgram, Machine, PROGRAM, Values, split};
use moonlet_utils::text::{join, ranges, size, some, spans};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap};
use std::error::Error;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The lines for values and for communication in a block, if there are one, two or more blocks.
const ROWS: [usize; 3] = [6, 4, 2];
/// How many blocks are shown. A block is for devices that do the same.
const BLOCKS: usize = 3;
const OPERATIONS: usize = 6;
/// Layers in more runs than this are only counted.
const RUNS: usize = 4;

/// `names`: the inputs that the model calls differently, as pairs of its name and that in the plan.
#[pyfunction]
pub(crate) fn summary(py: Python, plan: &str, names: Vec<(String, String)>) -> PyResult<String> {
    // a print never fails, also if nobody has checked the text
    let missing = |why| format!("{}\n  no summary: {}", head(plan).unwrap_or_else(|_| "a plan".to_string()), reason(why));
    work(py, || said(plan, &names).unwrap_or_else(missing))
}

/// What is wrong with a plan, without the names of files that `split` would write.
fn reason(why: Box<dyn Error>) -> String {
    match why.downcast_ref() {
        Some(moonlet_split::Error::Parse(e)) if e.line > 0 => format!("line {}: {}", e.line, e.reason),
        Some(moonlet_split::Error::Violations { first, .. }) => format!("line {}: {}: {}", first.line, first.rule, first.detail),
        Some(moonlet_split::Error::Undefined { note }) => format!("line {}: {}", note.line, note.detail),
        _ => why.to_string(),
    }
}

/// `2 chips, 4 steps`, or as much of it as is known.
#[pyfunction]
pub(crate) fn steps(py: Python, plan: &str) -> PyResult<String> {
    let steps = || -> Result<String> {
        let all = SystemFile::parse("plan", plan)?.unroll_layers()?.sections;
        Ok(counted(all.iter().flat_map(|s| &s.program.instrs).filter(|p| !loads(&p.instr)).count(), "step"))
    };
    work(py, || join(number(plan).into_iter().chain(steps()), ", "))
}

fn loads(i: &Instr) -> bool {
    matches!(i.op.kind(), Kind::Load { .. })
}

/// `2 chips`, or `1 cpu, 2 chips` for programs on several kinds.
fn number(plan: &str) -> Result<String> {
    let file = SystemFile::parse("plan", plan)?;
    let mut kinds: Vec<(&Name, usize)> = vec![];
    for (k, s) in file.sections.iter().enumerate() {
        let kind = s.head.as_ref().map_or(&file.topology.device, |h| &h.on.kind);
        add(&mut kinds, kind, file.levels(k)?.levels.iter().map(|l| l.count).product());
    }
    Ok(join(kinds.into_iter().map(|(kind, n)| counted(n, kind.as_str())), ", "))
}

/// `8 chips: 2 racks of 2 nodes of 2`
fn head(plan: &str) -> Result<String> {
    let file = SystemFile::parse("plan", plan)?;
    let levels = if let [_] = file.sections[..] { file.levels(0)?.levels } else { vec![] };
    let nested = levels.split_last().filter(|(_, outer)| !outer.is_empty());
    let nested = nested.map(|(inner, outer)| format!(": {} of {}", join(outer.iter().map(|l| counted(l.count, l.name.as_str())), " of "), inner.count));
    Ok(number(plan)? + &nested.unwrap_or_default())
}

fn add<T: PartialEq>(all: &mut Vec<(T, usize)>, one: T, n: usize) {
    match all.iter_mut().find(|a| a.0 == one) {
        Some(a) => a.1 += n,
        None => all.push((one, n)),
    }
}

fn said(plan: &str, names: &[(String, String)]) -> Result<String> {
    let (files, head) = (split(plan)?, head(plan)?);
    let list = DeviceList::parse(DEVICES, &files[DEVICES])?.devices;
    let topology = SystemFile::parse("plan", plan)?.topology;
    let (device, words) = (&topology.device, Words::of(plan, names, topology.levels.len() > 1)?);
    let mut programs: Vec<&Name> = vec![];
    for d in &list {
        if !programs.contains(&&d.program) {
            programs.push(&d.program);
        }
    }
    let mut blocks: Vec<(Does, Vec<&DeviceLine>, usize)> = vec![];
    for name in programs {
        let own: Vec<&DeviceLine> = list.iter().filter(|d| d.program == *name).collect();
        let file = format!("{name}{PROGRAM}");
        let program = DeviceProgram::parse(&file, &files[&file])?;
        let does = Does::of(&program, own[0].device, &words)?;
        match blocks.iter_mut().find(|b| b.0.alike(&does)) {
            Some(b) => {
                b.0.join(does);
                b.1.extend(own);
                b.2 += 1;
            }
            None => blocks.push((does, own, 1)),
        }
    }
    if let [(does, all, 1)] = &blocks[..] {
        let same = if all.len() > 1 { ", all do the same" } else { "" };
        return Ok(join([head + same].into_iter().chain(does.lines(all.len(), ROWS[0], &words)), "\n"));
    }
    let mut out = vec![format!("{head}, not all do the same")];
    let rows = ROWS[(blocks.len() - 1).min(ROWS.len() - 1)];
    let shown = if blocks.len() > BLOCKS { BLOCKS - 1 } else { blocks.len() };
    for (does, all, groups) in &blocks[..shown] {
        out.push(who(all, device, *groups));
        out.extend(does.lines(all.len(), rows, &words));
    }
    if let more @ 1.. = blocks[shown..].iter().map(|b| b.1.len()).sum::<usize>() {
        out.push(format!("and {}, which do something else", counted(more, &format!("more {device}"))));
    }
    Ok(out.join("\n"))
}

/// `chips 0-3 (rack 0)`, with the coordinates that all of them have.
fn who(all: &[&DeviceLine], device: &Name, groups: usize) -> String {
    let mut numbers: Vec<usize> = all.iter().map(|d| d.device).collect();
    numbers.sort_unstable();
    let kind = all[0].kind.as_ref().unwrap_or(device);
    let kind = if numbers.len() == 1 { kind.to_string() } else { counted(numbers.len(), kind.as_str()).split_off(numbers.len().to_string().len() + 1) };
    let shared: Vec<&Coord> = all[0].coords.iter().filter(|c| numbers.len() > 1 && all.iter().all(|d| d.coords.contains(c))).collect();
    let mut notes: Vec<String> = shared.iter().map(|c| format!("{} {}", c.digit, c.index)).collect();
    if groups > 1 {
        notes.push(format!("{groups} groups, each with values of its own"));
    }
    format!("{kind} {}{}", ranges(&numbers), if notes.is_empty() { String::new() } else { format!(" ({})", notes.join(", ")) })
}

/// What one device has and does. The last number of each is how often.
#[derive(Default)]
struct Does {
    has: Vec<(Has, usize)>,
    /// Which layers each of `has` is of. Empty if it is of none.
    layers: Vec<BTreeSet<usize>>,
    /// What it receives, with the names of the values.
    receives: Vec<(Sent, Vec<String>, usize)>,
    /// The names of the operations, in the order of the plan.
    computes: Vec<String>,
    sends: Vec<(Sent, Vec<String>, usize)>,
}

#[derive(PartialEq)]
struct Has {
    name: String,
    /// What the plan calls it.
    base: Name,
    shape: String,
    bytes: u64,
    /// The axes of which it is only a piece.
    divided: Vec<Name>,
}

/// Values that are alike and go the same way are one line.
#[derive(PartialEq)]
struct Sent {
    /// `None` for a message from one device to another.
    how: Option<String>,
    over: Option<String>,
    axes: Vec<Name>,
    bytes: u64,
    at_most: bool,
}

/// Where a line stands.
struct Around<'r, 'a> {
    /// The devices and the sizes of the pieces. In a loop, those of its first round.
    machine: &'r Machine,
    values: &'r Values<'a>,
    /// How often the device does it.
    times: usize,
    /// Whether the device has the result. One that only sends a message does not.
    makes: bool,
    /// It is the line of another program, whose levels are not those of `machine`.
    elsewhere: bool,
    /// The program that the line is of, if it has a name.
    section: Option<&'r Name>,
}

/// What the summary calls things.
struct Words<'a> {
    names: &'a [(String, String)],
    /// Whether there are several kinds of links.
    links: bool,
    /// The layers that the plan has of each input.
    layers: HashMap<Name, BTreeSet<usize>>,
    /// The values with the name of an input that they are computed from, by program: `down` is `the dot with p.layers.down`.
    computed: HashMap<(Option<Name>, Name), String>,
}

impl<'a> Words<'a> {
    fn of(plan: &str, names: &'a [(String, String)], links: bool) -> Result<Words<'a>> {
        let mut words = Words { names, links, layers: HashMap::new(), computed: HashMap::new() };
        for s in SystemFile::parse("plan", plan)?.unroll_layers()?.sections {
            let (section, lines) = (s.head.as_ref().map(|h| &h.name), every(&s.program.instrs));
            let mut inputs = BTreeSet::new();
            for i in lines.iter().filter(|i| loads(i)) {
                let name = &i.out.name;
                inputs.insert(name.base.as_str());
                if let Some(Layer::Number(n)) = name.layer {
                    words.layers.entry(name.base.clone()).or_default().insert(n);
                }
            }
            for i in lines.iter().filter(|i| matches!(i.op.kind(), Kind::Compute)) {
                let base = &i.out.name.base;
                let read = i.reads().into_iter().filter(|v| inputs.contains(v.base.as_str())).map(|v| words.input(&v.base));
                if let Some(input) = read.into_iter().find(|n| n.rsplit_once('.').is_some_and(|(_, last)| last == base.as_str())) {
                    words.computed.insert((section.cloned(), base.clone()), format!("the {} with {input}", operation(&i.op)));
                }
            }
        }
        Ok(words)
    }

    /// What the model calls an input.
    fn input(&self, base: &Name) -> String {
        self.names.iter().find(|n| n.1 == base.as_str()).map_or_else(|| base.to_string(), |n| n.0.clone())
    }
}

/// With those in loops.
fn every(lines: &[Placed]) -> Vec<&Instr> {
    lines.iter().flat_map(|p| std::iter::once(&p.instr).chain(p.instr.bodies.iter().flat_map(|b| every(&b.lines)))).collect()
}

fn operation(op: &Op) -> String {
    match op.mnemonic() {
        "matmul" if op.to_string().contains(" contract=") => "dot",
        "matmul" => "outer",
        other => other,
    }
    .to_string()
}

impl Does {
    fn of(program: &DeviceProgram, device: usize, words: &Words) -> Result<Does> {
        let mut does = Does::default();
        let (local, values) = (program.local(device)?, program.values());
        for step in &program.steps {
            let elsewhere = step.section != program.section;
            let makes = !elsewhere && program.machine.holds(&step.placed.instr.out.ty.owner, local)?;
            does.line(&step.placed, &Around { machine: &program.machine, values: &values, times: 1, makes, elsewhere, section: step.section.as_ref() }, words)?;
        }
        Ok(does)
    }

    /// Whether both do the same, also if it is with other layers.
    fn alike(&self, other: &Does) -> bool {
        self.has == other.has && self.receives == other.receives && self.computes == other.computes && self.sends == other.sends
    }

    fn join(&mut self, other: Does) {
        self.layers.iter_mut().zip(other.layers).for_each(|(a, b)| a.extend(b));
    }

    fn line(&mut self, p: &Placed, at: &Around, words: &Words) -> Result<()> {
        let (i, m) = (&p.instr, at.machine);
        match i.op.kind() {
            Kind::Load { .. } => {
                let base = &i.out.name.base;
                let mut divided = vec![];
                for a in &i.out.ty.axes {
                    if m.pieces(&a.split)? > 1 {
                        divided.push(a.name.clone());
                    }
                }
                divided.sort();
                let has = Has { name: words.input(base), base: base.clone(), shape: shape(m, &i.out.ty)?, bytes: bytes(m, &i.out.ty)?, divided };
                let k = self.has.iter().position(|h| h.0 == has).unwrap_or(self.has.len());
                add(&mut self.has, has, at.times);
                self.layers.resize_with(self.has.len(), BTreeSet::new);
                if let Some(Layer::Number(n)) = i.out.name.layer {
                    self.layers[k].insert(n);
                }
            }
            Kind::Compute => {
                self.computes.extend(std::iter::repeat_n(operation(&i.op), at.times));
            }
            Kind::Loop { rounds, .. } => {
                let (machine, carried) = (m.in_round(&rounds.name, rounds.count, 0), i.carried());
                let inside = Around { machine: &machine, values: &at.values.inside(i, &carried), times: at.times * rounds.count, makes: true, elsewhere: at.elsewhere, section: at.section };
                i.bodies.iter().flat_map(|b| &b.lines).try_for_each(|l| self.line(l, &inside, words))?;
            }
            kind => {
                let message = matches!(kind, Kind::Send { .. } | Kind::Move { .. });
                let reads = if let Kind::Move { x, .. } = kind { vec![x] } else { i.reads() };
                let read = reads.into_iter().filter_map(|v| at.values.get(v)).map(|v| bytes(m, &v.ty)).sum::<Result<u64>>()?;
                let sent = Sent {
                    how: (!message).then(|| i.op.mnemonic().to_string()),
                    over: words.links.then(|| p.binary.to_string()),
                    axes: i.out.ty.axes.iter().map(|a| a.name.clone()).collect(),
                    // the whole value: what is read for a `reduce_scatter`, and what is made for an `all_gather`
                    bytes: read.max(if at.elsewhere { 0 } else { bytes(m, &i.out.ty)? }),
                    at_most: i.out.ty.axes.iter().any(|a| a.size.bound().is_some()),
                };
                let base = &i.out.name.base;
                let name = words.computed.get(&(at.section.cloned(), base.clone())).cloned().unwrap_or_else(|| base.to_string());
                let all = if message && at.makes { &mut self.receives } else { &mut self.sends };
                match all.iter_mut().find(|s| s.0 == sent) {
                    Some((_, names, n)) => {
                        *n += at.times;
                        if !names.contains(&name) {
                            names.push(name);
                        }
                    }
                    None => all.push((sent, vec![name], at.times)),
                }
            }
        }
        Ok(())
    }

    fn lines(&self, devices: usize, rows: usize, words: &Words) -> Vec<String> {
        let mut all = vec![];
        let mut row = |label: &str, texts: Vec<String>| {
            all.extend(texts.into_iter().enumerate().map(|(k, t)| format!("  {:<11}{t}", if k == 0 { label } else { "" })));
        };
        let has = self.has.iter().zip(&self.layers).map(|((h, n), own)| (format!("{}{}: {}", h.name, of_layers(own, *n, words.layers.get(&h.base)), h.shape), h.bytes.saturating_mul(*n as u64), &h.divided[..]));
        row(if devices > 1 { "each has" } else { "has" }, largest(has.collect(), rows));
        let sent = |all: &[(Sent, Vec<String>, usize)]| largest(all.iter().map(|(s, names, n)| (s.text(names, *n), s.bytes.saturating_mul(*n as u64), &[][..])).collect(), rows);
        row("receives", sent(&self.receives));
        if !self.computes.is_empty() {
            row("computes", vec![self.operations()]);
        }
        row("sends", sent(&self.sends));
        all
    }

    /// `dot, silu, dot` in their order if they are few, and else `dot ×12, silu ×6`.
    fn operations(&self) -> String {
        if self.computes.len() <= OPERATIONS {
            return self.computes.join(", ");
        }
        let mut all = vec![];
        self.computes.iter().for_each(|c| add(&mut all, c, 1));
        all.sort_by_key(|a| std::cmp::Reverse(a.1));
        some(all.into_iter().map(|(c, n)| format!("{c}{}", times(n))), OPERATIONS).join(", ")
    }
}

impl Sent {
    fn text(&self, names: &[String], n: usize) -> String {
        let what = if names.len() > 2 { format!("{} values", names.len()) } else { names.join(" and ") };
        let head = match &self.how {
            Some(how) => format!("{how}{} of {what}", times(n)),
            None => format!("{what}{}", times(n)),
        };
        let over = self.over.as_ref().map_or(String::new(), |l| format!(" over {l}"));
        let (most, each) = (if self.at_most { "at most " } else { "" }, if n > 1 { " each" } else { "" });
        let unit = if size(self.bytes).contains(' ') { "" } else { " bytes" };
        format!("{head}{over}, {most}{}{unit}{each}", size(self.bytes))
    }
}

fn times(n: usize) -> String {
    if n > 1 { format!(" ×{n}") } else { String::new() }
}

/// `, layers 0-2 of 6` for `n` layers of those that the plan has, or `, layers 1-4 of 6, 1 in each group` if `own` is what several groups have together.
fn of_layers(own: &BTreeSet<usize>, n: usize, all: Option<&BTreeSet<usize>>) -> String {
    // in a loop over pieces, one layer can be loaded several times
    if own.len() < n || own.is_empty() {
        return times(n);
    }
    let numbers: Vec<usize> = own.iter().copied().collect();
    // "layers 2 3 of 3" would be wrong for a plan with the layers 2 to 4 of a model
    let of = all.filter(|a| a.len() > own.len() && a.last() == Some(&(a.len() - 1))).map_or(String::new(), |a| format!(" of {}", a.len()));
    let which = match spans(&numbers).len() {
        1..=RUNS => format!("layer{} {}{of}", if own.len() > 1 { "s" } else { "" }, ranges(&numbers)),
        _ => format!("{}{of} layers", own.len()),
    };
    format!(", {which}{}", if own.len() > n { format!(", {n} in each group") } else { String::new() })
}

/// In their order if they are few, and else those with the most bytes first. Of those divided along the same axes, the largest one is always there:
/// a small `x` can be the only one that is divided by tokens.
fn largest(mut all: Vec<(String, u64, &[Name])>, n: usize) -> Vec<String> {
    if all.len() > n + 1 {
        all.sort_by_key(|a| std::cmp::Reverse(a.1));
        let first = |k: usize| !all[k].2.is_empty() && all[..k].iter().all(|a| a.2 != all[k].2);
        let mut order: Vec<usize> = (0..all.len()).collect();
        order.sort_by_key(|k| !first(*k));
        order[..n].sort_unstable();
        all = order.into_iter().map(|k| all[k].clone()).collect();
    }
    some(all.into_iter().map(|a| a.0), n)
}

/// `tok 8, ffn 4 of 16, f32`, `h at most 25 of 49, f32` if some devices have fewer, or `tok up to 8, f32`.
fn shape(m: &Machine, ty: &Type) -> Result<String> {
    if ty.axes.is_empty() {
        return Ok(format!("one number, {}", ty.elem));
    }
    let axes = ty.axes.iter().map(|a| {
        let pieces = m.pieces(&a.split)?;
        let whole = a.size.actual().or(a.size.bound());
        let up_to = if a.size.bound().is_some() { "up to " } else { "" };
        Ok(match (whole, a.size.most()) {
            (Some(all), Some(most)) if pieces > 1 => {
                let at_most = if up_to.is_empty() && most > all { "at most " } else { up_to };
                format!("{} {at_most}{} of {all}", a.name, most.div_ceil(pieces))
            }
            (Some(all), _) => format!("{} {up_to}{all}", a.name),
            _ => a.name.to_string(),
        })
    });
    Ok(format!("{}, {}", axes.collect::<Result<Vec<_>>>()?.join(", "), ty.elem))
}

/// The bytes of the piece of a device. With an upper bound, the most that they can be.
fn bytes(m: &Machine, ty: &Type) -> Result<u64> {
    let axes = ty.axes.iter().map(|a| Ok((&a.name, a.size.most().unwrap_or(0).div_ceil(m.pieces(&a.split)?) as u64)));
    Ok(Piece { axes: axes.collect::<Result<_>>()?, elem: &ty.elem }.bytes())
}

