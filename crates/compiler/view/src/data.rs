use super::json::{Axis, Clock, Devices, Does, Exposed, Has, Level, Line, Loop, Measured, Pairs, Plan, Value as Shown};
use super::memories::{Memories, Memory};
use super::programs::{Part, Sent};
use super::rounds::{Around, Made, Rounds};
use super::states::{states, Named};
use super::windows::{Window, Windows};
use super::{Error, Page};
use moonlet::ops::Kind;
use moonlet::topology::ElementId;
use moonlet::verify::Levels;
use moonlet::{Digit, Elem, Instr, Layer, Name, Section, System, SystemFile, Type, Value, ValueName};
use moonlet_cost::{schedule, Fact, Seconds, Times, Work};
use std::collections::{BTreeMap, HashMap};

/// From where to where on every axis, and for a part of a sum its number and how many there are.
type Share = (Vec<(usize, usize)>, Option<(usize, usize)>);

pub struct Data<'a> {
    file: &'a str,
    /// Without loops over layers.
    system: System,
    levels: Levels,
    facts: &'a [Fact],
    clocks: Vec<Clock<'a>>,
    /// By the name of the line that communicates.
    why: &'a HashMap<String, String>,
    measured: Option<Measured<'a>>,
    placement: Option<&'a str>,
    memories: Option<Memories>,
    /// If it is one of the named programs of a file.
    part: Option<Part>,
    /// `None` if no speeds can be given.
    speeds_by: Option<&'a str>,
}

impl<'a> Data<'a> {
    pub fn new(page: &'a Page) -> Result<Data<'a>, Error> {
        let facts = &page.facts[..];
        let flat = SystemFile::from(page.system.clone()).unroll_layers()?;
        let Some(only) = flat.sections.first().cloned() else { return Err(moonlet_cost::Error::NamedPrograms.into()) };
        let system = System::new(flat.topology.clone(), only.program, only.returns);
        let rounds = Rounds::new(&system.program.instrs, facts);
        let memories = Memories::new(&flat, &rounds)?;
        if let (Some((file, _)), Some(_)) = (page.measured, &memories) {
            return Err(Error::Imitated { file: file.to_string() });
        }
        let filled = memories.as_ref().map(|m| (m, &rounds));
        let order = memories.as_ref().map(|m| one_by_one(facts, m));
        let mut clocks = vec![order.unwrap_or_else(|| clock("order", None, facts, &steps(facts), true, None))];
        if let Some((from, model)) = page.speeds {
            let time = |f: &Fact| f.work.time(model).map_err(|why| Error::NoTime { line: f.at.clone(), why: why.to_string() });
            let seconds = facts.iter().map(time).collect::<Result<Vec<_>, _>>()?;
            // JSON has no infinity
            if let Some((f, _)) = facts.iter().zip(&seconds).find(|(_, s)| !s.is_finite()) {
                return Err(Error::NoTime { line: f.at.clone(), why: format!("with the speeds {from}, it never ends") });
            }
            clocks.extend([true, false].map(|overlap| clock("estimate", Some(from), facts, &seconds, overlap, filled)));
        }
        // the last one, so that a plan without it has the others at the same places. With several memories, more would be in them than the plan ever has
        if memories.is_none() {
            clocks.push(together(facts));
        }
        let levels = system.levels()?;
        for c in &mut clocks {
            c.kinds = Some(kinds(&levels, memories.as_ref().map_or(&[], |m| &m.all), c));
        }
        let measured = page.measured.map(|(file, printed)| {
            let last = printed.lines().last().filter(|l| l.starts_with("{\"warning\""));
            last.map(|json| Measured { file, json }).ok_or(Error::NoTimes { file: file.to_string() })
        });
        Ok(Data { file: page.file, levels, system, facts, clocks, why: &page.why, measured: measured.transpose()?, placement: page.placement, memories, part: None, speeds_by: Some(page.speeds_by) })
    }

    /// `file` has no loops over layers, and `clocks` have the times of the lines that send too.
    #[allow(clippy::too_many_arguments, reason = "each is a field")]
    pub fn of_program(name: &'a str, file: &SystemFile, section: &Section, levels: Levels, facts: &'a [Fact], mut clocks: Vec<Clock<'a>>, why: &'a HashMap<String, String>, part: Part) -> Data<'a> {
        let system = System::new(file.topology.clone(), section.program.clone(), section.returns.clone());
        for c in &mut clocks {
            c.kinds = Some(kinds(&levels, &[], c));
        }
        Data { file: name, system, levels, facts, clocks, why, measured: None, placement: None, memories: None, part: Some(part), speeds_by: None }
    }

    /// `prep on cpu[0]`
    pub fn head(&self) -> Option<String> {
        self.part.as_ref().map(|p| p.head.to_string())
    }

    /// Only what they read and return. Whether both compute the same is not looked at.
    pub fn same_model(&self, other: &Data) -> Result<(), Error> {
        let differ = |what: &'static str, [a, b]: [Vec<String>; 2]| {
            let only = |x: &[String], y: &[String]| x.iter().find(|n| !y.contains(n)).cloned();
            let (file, name) = match (only(&a, &b), only(&b, &a)) {
                (Some(name), _) => (self.file, name),
                (None, Some(name)) => (other.file, name),
                (None, None) => return Ok(()),
            };
            Err(Error::OtherModel { files: [self.file.to_string(), other.file.to_string()], only: file.to_string(), what, name })
        };
        differ("reads", [self.read(), other.read()])?;
        differ("returns", [self.returned(), other.returned()])
    }

    fn read(&self) -> Vec<String> {
        let source = |i: &Instr| if let Kind::Load { source, .. } = i.op.kind() { Some(source.to_string()) } else { None };
        self.system.program.every().iter().filter_map(|p| source(&p.instr)).collect()
    }

    /// `y : {tok:8, h:4}`, with whole sizes.
    fn returned(&self) -> Vec<String> {
        let made = |v: &ValueName| self.system.program.instrs.iter().flat_map(|p| p.instr.outs()).find(|o| o.name == *v);
        let sizes = |v: &Value| v.ty.axes.iter().map(|a| format!("{}:{}", a.name, a.size.most().map_or("?".to_string(), |n| n.to_string()))).collect::<Vec<_>>().join(", ");
        self.system.returns.iter().map(|v| format!("{v} : {{{}}}", made(v).map(sizes).unwrap_or_default())).collect()
    }

    /// Without comments, which say nothing about where anything is.
    pub fn placement(&self) -> Option<Vec<&'a str>> {
        Some(self.placement?.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect())
    }

    /// `own`: the lines that only its placement has.
    pub fn plan(&self, name: String, own: Option<Vec<String>>) -> Plan<'_> {
        let program = &self.system.program.instrs;
        let all = Rounds::new(program, self.facts);
        let windows = Windows::new(program.iter().map(|p| &p.instr));
        let mut shares = Shares::default();
        let has: Vec<usize> = all.values.iter().map(|v| shares.place(self.layout(v, &all), self.devices())).collect();
        Plan {
            file: self.file,
            name,
            own,
            levels: self.shown_levels(),
            pairs: self.pairs(),
            top: self.part.as_ref().map(|p| p.head.on.to_string()).or_else(|| Some(self.system.topology.levels.last()?.name.to_string())),
            program: self.part.as_ref().map(|p| p.head.name.to_string()),
            digits: self.digits(),
            along: all.along().or_else(|| Some(windows.along.as_ref()?.0.to_string())),
            returns: self.system.returns.iter().filter_map(|v| all.find(&[], v)).collect(),
            values: self.values(&all, &has, &windows),
            lines: (0..all.lines.len()).map(|k| self.line(k, &all, &windows, |v| shares.all[has[v]].first().map_or(0, |h| h.bytes))).chain(self.part.iter().flat_map(|p| &p.sent).map(|s| self.sends(s, &all))).collect(),
            clocks: &self.clocks,
            measured: self.measured,
            speeds_by: self.speeds_by,
            shares: shares.all,
            run: None,
            memories: self.memories.as_ref().map(|m| &m.all[..]),
        }
    }

    fn shown_levels(&self) -> Vec<Level<'_>> {
        let links = self.system.topology.graph().map(|g| g.levels).unwrap_or_default();
        let on = self.part.as_ref().map(|p| &p.head.on.kind);
        // what joins devices of an added kind is only in `edge` lines
        let joined = |name: &Name| links.iter().find(|g| g.sub == *name).filter(|_| on.is_none_or(|kind| *kind == self.system.topology.device));
        let mut all: Vec<_> = self.levels.levels.iter().map(|l| {
            let by = joined(&l.name);
            Level { name: l.name.as_str(), count: l.count, link: by.map(|_| l.link.as_str()), bw: by.and_then(|g| g.link.bw).map(|b| b.to_string()), shape: by.and_then(|g| g.shape.word()).unwrap_or("switch") }
        }).collect();
        if let (true, Some(kind)) = (all.is_empty(), on) {
            // one device, which differs from no other one
            all.push(Level { name: kind.as_str(), count: 1, link: None, bw: None, shape: "switch" });
        }
        all
    }

    /// What `edge` lines join, without the elements that compute nothing, such as `nic`.
    fn pairs(&self) -> Vec<Pairs> {
        let edges = self.system.topology.graph().map(|g| g.edges).unwrap_or_default();
        let number = |e: &ElementId| {
            let inside = e.base == self.levels.leaf && e.index.len() == self.levels.levels.len();
            inside.then(|| e.index.iter().zip(&self.levels.levels).fold(0, |n, (k, l)| n * l.count + k))
        };
        let mut all: Vec<Pairs> = vec![];
        for e in edges.iter().filter(|e| e.level.is_none()) {
            let (Some(a), Some(b)) = (number(&e.a), number(&e.b)) else { continue };
            let (link, bw) = (e.link.kind.to_string(), e.link.bw.map(|b| b.to_string()));
            match all.iter_mut().find(|p| p.link == link && p.bw == bw) {
                Some(p) => p.between.push((a, b)),
                None => all.push(Pairs { link, bw, between: vec![(a, b)] }),
            }
        }
        all
    }

    /// The line that a `move` is in the program that sends the value.
    fn sends<'b>(&'b self, s: &'b Sent, all: &Rounds<'b>) -> Line<'b> {
        let at = s.line.at().to_string();
        Line {
            lane: s.line.binary.to_string(),
            text: s.line.to_string(),
            op: s.line.instr.op.mnemonic(),
            does: Does::Comm,
            level: None,
            order: None,
            operands: vec![],
            layer: None,
            within: None,
            piece: None,
            after: s.after.clone(),
            devices: Devices(vec![0]),
            group: 1,
            bytes: s.bytes,
            muls: None,
            reads: all.find(&[], &s.value).into_iter().collect(),
            makes: vec![],
            why: None,
            rounds: vec![],
            r#loop: None,
            other: Some(s.to),
            at,
        }
    }

    /// `own`: the bytes that a device has of a value.
    fn line<'b>(&'b self, k: usize, all: &Rounds<'b>, windows: &Windows, own: impl Fn(usize) -> u64) -> Line<'b> {
        let l = &all.lines[k];
        let (i, fact) = (&l.placed.instr, self.facts.get(k));
        let (does, group, bytes) = match (fact.map(|f| &f.work), i.op.kind()) {
            (Some(Work::Comm(c)), _) => (Does::Comm, c.group_size, c.bytes_in),
            (Some(Work::Compute(c)), Kind::Load { .. }) => (Does::Load, 1, c.bytes_written),
            (Some(Work::Compute(c)), _) => (Does::Compute, 1, c.bytes_written),
            (None, _) => (Does::Loop, 1, l.makes.iter().map(|v| own(*v)).sum()),
        };
        // the line can read less of a value than the device has
        let operands = i.op.written_axes().iter().filter_map(|o| Some((all.find(&l.around, &o.value)?, o.axes.iter().map(|a| (a.name.as_str(), names(&a.split))).collect())));
        let level = i.op.level().or_else(|| if let Kind::Send { hops, .. } = i.op.kind() { hops.first().map(|h| &h.digit.level) } else { None });
        let at = l.placed.at().to_string();
        Line {
            lane: l.placed.binary.to_string(),
            text: l.placed.to_string(),
            op: i.op.mnemonic(),
            does,
            level: level.map(|l| l.as_str()),
            order: i.op.named_attrs().find(|(key, _)| *key == "order").map(|(_, a)| a.to_string()),
            operands: operands.collect(),
            layer: if let Some(Layer::Number(n)) = &i.id.layer { Some(*n) } else { None },
            within: None,
            piece: l.around.first().map(|(_, round)| *round).or_else(|| windows.piece(i)),
            after: all.after(k, self.facts),
            devices: Devices(all.devices(k, self.facts)),
            group,
            bytes,
            muls: if let Some(Work::Compute(c)) = fact.map(|f| &f.work) { c.muls } else { None },
            reads: l.reads.clone(),
            makes: l.makes.clone(),
            why: self.why.get(&at).map(|w| w.as_str()),
            rounds: l.around.clone(),
            other: self.part.as_ref().and_then(|p| p.from.get(&k).copied()),
            r#loop: l.rounds.as_ref().map(|r| Loop { name: r.numbers.name.as_str(), first: r.numbers.first, count: r.numbers.count, ahead: r.numbers.ahead, yields: r.yields.clone() }),
            at,
        }
    }

    /// `has`: for each value, its place in the shares.
    fn values(&self, all: &Rounds, has: &[usize], windows: &Windows) -> Vec<Shown> {
        let named: Vec<Named> = all.values.iter().map(|v| Named { name: &v.value.name, around: &v.around, partial: !partial(&v.value.ty).is_empty() }).collect();
        // padding and another memory change nothing of the numbers either
        let moves = |k: usize| matches!(self.facts.get(k).map(|f| &f.work), Some(Work::Comm(_))) || ["pad", "trim", "copy"].contains(&all.lines[k].placed.instr.op.mnemonic());
        let moved = (0..all.lines.len()).filter(|k| moves(*k)).flat_map(|k| all.lines[k].reads.iter().copied().zip(all.lines[k].makes.iter().copied()));
        let of = states(&named, moved);
        all.values.iter().zip(has).zip(of).map(|((v, has), of)| Shown { state: of.map(|s| (s.short, s.summed)), ..self.value(v, *has, windows) }).collect()
    }

    fn value(&self, made: &Made, has: usize, windows: &Windows) -> Shown {
        let Made { value: v, around, later } = made;
        let ty = &v.ty;
        // a value of a loop can have the name of one of another loop
        let window = |a: &Name| if around.is_empty() { windows.of(&v.name, a) } else { None };
        let axes = ty.axes.iter().map(|a| Axis {
            name: a.name.to_string(),
            size: a.size.most(),
            actual: a.size.actual().or(a.size.bound()),
            bound: a.size.bound().is_some(),
            over: names(&a.split),
            window: window(&a.name).map(|Window { of, from, whole }| (of.to_string(), *from, *whole)),
        });
        let whole = ty.axes.iter().try_fold(1u64, |n, a| n.checked_mul(a.size.most()? as u64)).map(|n| ty.elem.dtype.bytes(n));
        Shown {
            name: v.name.to_string(),
            rounds: around.clone(),
            later: later.map(|n| n.to_string()),
            ty: ty.to_string(),
            bytes: whole,
            axes: axes.collect(),
            memory: ty.memory.as_ref().map(|m| m.to_string()),
            over: names(&partial(ty)),
            state: None,
            has,
            number: None,
            view: None,
        }
    }

    fn devices(&self) -> usize {
        self.levels.levels.iter().map(|l| l.count).product()
    }

    fn layout(&self, made: &Made, all: &Rounds) -> Layout {
        let ty = &made.value.ty;
        let cuts = |digits: &[Digit]| digits.iter().filter_map(|d| self.cut(d, &made.around, all)).collect();
        Layout {
            owner: ty.owner.iter().map(|c| (cuts(std::slice::from_ref(&c.digit)), c.index)).collect(),
            axes: ty.axes.iter().map(|a| (a.size.most().unwrap_or(0), cuts(&a.split))).collect(),
            parts: cuts(&partial(ty)),
            elem: ty.elem.clone(),
        }
    }

    /// For each digit, how far apart two devices are that differ by one in it, and its count. `chip` of 2 nodes with 4 chips: (1, 4), and `node`: (4, 2).
    fn digits(&self) -> BTreeMap<String, (usize, usize)> {
        let all = self.levels.levels.iter().flat_map(|l| std::iter::once(Digit { level: l.name.clone(), part: None }).chain(l.digits()));
        all.filter_map(|d| Some((d.to_string(), self.levels.place(&d)?))).collect()
    }

    fn cut(&self, d: &Digit, around: &Around, all: &Rounds) -> Option<Cut> {
        let round = || around.iter().find_map(|(at, round)| all.lines[*at].rounds.as_ref().filter(|r| r.numbers.name == d.level).map(|r| Cut::Time { round: *round, count: r.numbers.count }));
        self.levels.place(d).map(|(stride, count)| Cut::Devices { stride, count }).or_else(round)
    }
}

/// A digit that divides an axis.
#[derive(PartialEq)]
enum Cut {
    /// Two devices that differ by one in it are `stride` apart.
    Devices { stride: usize, count: usize },
    /// By a loop, in one round of it.
    Time { round: usize, count: usize },
}

/// All that decides who has which piece of a value. The axes have no names here.
#[derive(PartialEq)]
struct Layout {
    /// Only devices with this piece have anything.
    owner: Vec<(Vec<Cut>, usize)>,
    /// The size, and by what it is divided.
    axes: Vec<(usize, Vec<Cut>)>,
    /// Over which a sum is partial.
    parts: Vec<Cut>,
    elem: Elem,
}

impl Layout {
    fn has(&self, devices: usize) -> Vec<Has> {
        let mut has: BTreeMap<Share, Vec<usize>> = BTreeMap::new();
        for d in (0..devices).filter(|d| self.owner.iter().all(|(cuts, index)| piece(*d, cuts).0 == *index)) {
            let cells = self.axes.iter().map(|(size, cuts)| {
                let (k, of) = piece(d, cuts);
                (k * (size / of), (k + 1) * (size / of))
            });
            has.entry((cells.collect(), (!self.parts.is_empty()).then(|| piece(d, &self.parts)))).or_default().push(d);
        }
        let has = has.into_iter().map(|((cells, part), devices)| {
            let bytes = self.elem.dtype.bytes(cells.iter().map(|(a, b)| (b - a) as u64).product());
            Has { devices: Devices(devices), cells: Some(cells), part, bytes, unknown: None }
        });
        has.collect()
    }
}

/// Which piece a device has, and how many there are. The most significant digit comes first: `/(node·chip)` on chip 1 of node 1 is (3, 4) if both levels have 2.
fn piece(device: usize, cuts: &[Cut]) -> (usize, usize) {
    cuts.iter().fold((0, 1), |(k, of), cut| {
        let (n, count) = match cut {
            Cut::Devices { stride, count } => (device / stride % count, count),
            Cut::Time { round, count } => (*round, count),
        };
        (k * count + n, of * count)
    })
}

#[derive(Default)]
struct Shares {
    all: Vec<Vec<Has>>,
    /// For each of `all`.
    layouts: Vec<Layout>,
}

impl Shares {
    fn place(&mut self, layout: Layout, devices: usize) -> usize {
        self.layouts.iter().position(|l| *l == layout).unwrap_or_else(|| {
            self.all.push(layout.has(devices));
            self.layouts.push(layout);
            self.all.len() - 1
        })
    }
}

/// Loading takes no time where only the order is known.
pub fn steps(facts: &[Fact]) -> Vec<Seconds> {
    facts.iter().map(|f| if f.work.kind() == "load" { 0.0 } else { 1.0 }).collect()
}

fn names(digits: &[Digit]) -> Vec<String> {
    digits.iter().map(|d| d.to_string()).collect()
}

fn partial(ty: &Type) -> Vec<Digit> {
    ty.placement.partial().cloned().collect()
}

/// Numbers for [`Clock::kinds`]. Who has a value also did the line that made it, so the lines say that too.
fn kinds(levels: &Levels, memories: &[Memory], clock: &Clock) -> Vec<usize> {
    let mut kinds = vec![0; levels.levels.iter().map(|l| l.count).product()];
    let mut split = |of: &dyn Fn(usize) -> usize| {
        let mut known = HashMap::new();
        for (d, kind) in kinds.iter_mut().enumerate() {
            let next = known.len();
            *kind = *known.entry((*kind, of(d))).or_insert(next);
        }
    };
    for spans in &clock.spans {
        let at: HashMap<usize, usize> = spans.iter().enumerate().flat_map(|(n, s)| s.2.0.iter().map(move |d| (*d, n + 1))).collect();
        split(&|d| at.get(&d).copied().unwrap_or(0));
    }
    for (memory, of) in memories.iter().zip(clock.filled.iter().flat_map(|f| &f.of)) {
        split(&|d| of[d / memory.devices]);
    }
    kinds
}

/// What is in the memories is only known for this order. A load takes a step here too, because the memories can be fullest while it runs.
fn one_by_one<'a>(facts: &[Fact], memories: &Memories) -> Clock<'a> {
    let spans = facts.iter().zip(&memories.steps).map(|(f, s)| {
        let mut devices = f.devices.clone();
        devices.sort_unstable();
        vec![(*s as f64, *s as f64 + 1.0, Devices(devices))]
    });
    Clock { id: "order", speeds: None, overlap: false, hidden: None, exposed: None, spans: spans.collect(), filled: Some(memories.by_steps()), kinds: None }
}

/// The first step in which nothing that a line waits for is left.
fn together<'a>(facts: &[Fact]) -> Clock<'a> {
    Clock { id: "together", speeds: None, overlap: true, hidden: None, exposed: None, spans: spans(facts, &Times::by_waits(facts, &steps(facts))), filled: None, kinds: None }
}

fn spans(facts: &[Fact], times: &Times) -> Vec<Vec<(f64, f64, Devices)>> {
    (0..facts.len()).map(|i| times.spans(i).into_iter().map(|s| (s.start, s.end, Devices(s.devices))).collect()).collect()
}

fn clock<'a>(id: &'static str, speeds: Option<&'a str>, facts: &[Fact], seconds: &[Seconds], overlap: bool, memories: Option<(&Memories, &Rounds)>) -> Clock<'a> {
    let found = (overlap && speeds.is_some()).then(|| schedule(facts, seconds));
    let times = Times::new(facts, seconds, overlap);
    Clock {
        id,
        speeds,
        overlap,
        hidden: found.as_ref().and_then(|s| s.hidden),
        exposed: found.map(|s| s.exposed.iter().map(|e| Exposed { line: e.line, seconds: e.seconds, why: e.to_string() }).collect()),
        spans: spans(facts, &times),
        filled: memories.map(|(m, rounds)| m.by_times(&times, rounds)),
        kinds: None,
    }
}
