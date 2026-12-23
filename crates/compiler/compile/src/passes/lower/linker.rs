//! Puts templates together: copies them for every layer, or once for a loop over the layers, and gives instructions and values the names that they have in the file.

use super::template::*;
use super::TOP;
use crate::passes::divided::*;
use crate::table::*;
use moonlet_logical::{Pos, Problem};
use moonlet::ops::Instructions;
use moonlet::{Attr, BinaryName, Body, Carry, Hop, Instr, InstrId, InstrRef, Layer, Name, Op, Operand, Placed, Rounds, Type, Value, ValueName};
use std::collections::HashMap;

/// Something to write: a value and the instruction that makes it.
type Made = (ValueName, InstrRef);

/// Which copy of a function a line belongs to.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Which {
    /// The function that is placed has only one.
    Top,
    Layer(usize),
    /// The lines inside of a loop, which stand for several layers.
    Round,
}

/// Layers that follow each other on the same devices: one loop.
#[derive(Debug, Clone, Copy)]
struct Run {
    first: usize,
    count: usize,
    group: Option<usize>,
    /// Of the name of the loop, from 1.
    number: usize,
}

/// Lines that can be written without waiting for others.
#[derive(Debug, Clone, Copy)]
pub(super) enum Job {
    Loads,
    Sends,
    /// Lines of the function that is placed.
    Lines(usize, usize),
    Layer(FunctionId, usize),
    /// The loop with this place among those of the function.
    Loop(FunctionId, usize),
}

/// How a repeated function is called.
struct Call<'a> {
    first: ValueId,
    others: &'a [Argument],
    layers: usize,
    /// The group of devices for each layer.
    groups: Vec<Option<usize>>,
}

/// Puts templates together.
pub(super) struct Linker<'a> {
    ir: &'a Divided,
    pub(super) templates: Table<FunctionId, Template>,
    leaf: &'a BinaryName,
    calls: HashMap<FunctionId, Call<'a>>,
    /// For every input that is loaded: its number, and how many layers have an entry of their own.
    loads: HashMap<ValueId, (usize, Option<usize>)>,
    /// For those that are padded: the number of the first instruction for it, and how many there are.
    pads: HashMap<ValueId, (usize, usize)>,
    known: &'a Instructions,
    /// How many instructions of a series come before those of this function: in other repeated functions, or for the inputs.
    before: HashMap<(FunctionId, Series), usize>,
    /// What a group reads in place of a value that it does not have.
    sent: HashMap<(ValueName, usize), Made>,
    /// What makes the value that is returned: the line, which of its results, the function and the layer. `None` if it is an input.
    result: Option<(usize, usize, FunctionId, Which)>,
    /// The functions whose layers are written as loops.
    loops: HashMap<FunctionId, Vec<Run>>,
    /// What stands for the layer in the names inside of a loop.
    round: Name,
    /// The functions whose layers are written one by one although loops are asked for, and why.
    one_by_one: Vec<(FunctionId, &'static str)>,
}

impl<'a> Linker<'a> {
    pub(super) fn new(ir: &'a Divided, templates: Table<FunctionId, Template>, leaf: &'a BinaryName, known: &'a Instructions, loops: bool) -> Linker<'a> {
        let mut calls = HashMap::new();
        let mut entries: HashMap<ValueId, usize> = HashMap::new();
        for s in &ir.bodies[TOP].steps {
            let Step::Repeat { function, axis, layers, first, others, makes, .. } = s else { continue };
            let group = |l| if ir.plan.divides_layers(*axis) { ir.plan.group(l) } else { ir.bodies[TOP].values[*makes].place.group };
            calls.insert(*function, Call { first: *first, others, layers: *layers, groups: (0..*layers).map(group).collect() });
            others.iter().for_each(|a| if let Argument::Entry(v) = a { entries.insert(*v, *layers); });
        }
        // values with and without a layer are counted by themselves
        let mut numbers = [0, 0];
        let mut padded = [0, 0];
        let mut pads = HashMap::new();
        for (v, x) in ir.plan.functions[TOP].values.ids().map(|v| (v, &ir.bodies[TOP].values[v])) {
            let n = &mut padded[entries.contains_key(&v) as usize];
            let axes = x.shape.axes.iter().filter(|x| x.padded.is_some()).count();
            if axes > 0 {
                pads.insert(v, (*n + 1, axes));
            }
            *n += axes;
        }
        let loads = ir.plan.functions[TOP].values.ids().map(|v| {
            let layers = entries.get(&v).copied();
            let n = &mut numbers[layers.is_some() as usize];
            *n += 1;
            (v, (*n, layers))
        });
        let loads = loads.collect();
        let mut before = HashMap::from([((TOP, Series::Pad), padded[0])]);
        let mut sum = HashMap::from([(Series::Pad, padded[1])]);
        for (_, f) in &templates[TOP].calls {
            for l in &templates[*f].lines {
                let start = *before.entry((*f, l.id.0)).or_insert_with(|| sum.get(&l.id.0).copied().unwrap_or(0));
                sum.insert(l.id.0, start + l.id.1);
            }
        }
        // the name of a loop must not be that of a level
        let round = (1..).map(|k| if k == 1 { "l".to_string() } else { format!("l_{k}") }).find(|n| ir.plan.levels.ids().all(|l| ir.plan.levels[l].name.as_str() != n));
        let round = Name::new(&round.expect("there are more names than levels")).expect("letters and digits");
        let mut l = Linker { ir, templates, leaf, known, calls, loads, pads, before, sent: HashMap::new(), result: None, loops: HashMap::new(), round, one_by_one: vec![] };
        if loops {
            l.find_loops();
        }
        l.result = l.origin(l.templates[TOP].returned);
        for (k, s) in ir.bodies[TOP].sends.iter().enumerate() {
            let (name, _) = l.source(s);
            let id = InstrId { name: Series::Send.id(k + 1), layer: name.layer.clone() };
            let level = ir.plan.digits[ir.plan.hops(s.from, s.to)[0].0].level;
            let binary = BinaryName::new(ir.links.joint(level).link.kind.as_str()).expect("the kind of a link is a name");
            let mut to = name.clone();
            to.suffix.push(Name::new(&format!("to{}", s.to)).expect("letters and digits"));
            l.sent.insert((name, s.to), (to, InstrRef { section: None, binary, id }));
        }
        l
    }

    /// The line that makes a value of the function that is placed.
    fn origin(&self, mut s: Source) -> Option<(usize, usize, FunctionId, Which)> {
        loop {
            s = match s {
                Source::Input(_) => return None,
                Source::Line(l, k) => return Some((l, k, TOP, Which::Top)),
                Source::Last(f) => {
                    let call = &self.calls[&f];
                    // a layer can give back what it gets
                    let v = match self.templates[f].returned {
                        Source::Line(l, k) => return Some((l, k, f, Which::Layer(call.layers - 1))),
                        Source::Input(v) if v.index() == 0 => call.first,
                        Source::Input(v) => match call.others[v.index() - 1] {
                            Argument::Shared(v) => v,
                            Argument::Entry(_) => return None,
                        },
                        Source::Last(_) => unreachable!("there are no layers inside of layers"),
                    };
                    self.templates[TOP].from[&v]
                }
            }
        }
    }

    /// The name of what a line makes. The result of the program has one that does not say which layer made it.
    fn name(&self, line: usize, result: usize, f: FunctionId, copy: Which) -> ValueName {
        if self.result == Some((line, result, f, copy)) {
            return local(&self.ir.bodies[TOP].values[self.ir.bodies[TOP].returned].name);
        }
        ValueName { layer: self.layer(copy), ..self.templates[f].lines[line].makes[result].0.clone() }
    }

    /// All that is to be written, in the order of the text.
    pub(super) fn jobs(&self) -> Vec<Job> {
        let mut all = vec![Job::Loads, Job::Sends];
        let mut at = 0;
        for (line, f) in &self.templates[TOP].calls {
            all.push(Job::Lines(at, *line));
            match self.loops.get(f) {
                Some(runs) => all.extend((0..runs.len()).map(|k| Job::Loop(*f, k))),
                None => all.extend((0..self.calls[f].layers).map(|l| Job::Layer(*f, l))),
            }
            at = *line;
        }
        all.push(Job::Lines(at, self.templates[TOP].lines.len()));
        all
    }

    pub(super) fn copy(&self, job: Job) -> Vec<Placed> {
        match job {
            Job::Loads => self.load(),
            Job::Sends => self.ir.bodies[TOP].sends.iter().map(|s| self.send(s)).collect(),
            Job::Lines(a, b) => {
                let t = &self.templates[TOP];
                (a..b).map(|l| self.line(l, TOP, Which::Top, t.groups[l])).collect()
            }
            Job::Layer(f, layer) => (0..self.templates[f].lines.len()).map(|l| self.line(l, f, Which::Layer(layer), self.calls[&f].groups[layer])).collect(),
            Job::Loop(f, k) => vec![self.looped(f, self.loops[&f][k])],
        }
    }

    /// The value that is sent.
    fn source(&self, s: &Send) -> Made {
        let made = self.templates[TOP].from[&s.value];
        match (made, s.layer) {
            (Source::Last(f), Some(l)) => self.passed(f, l + 1),
            _ => self.outer(made),
        }
    }

    fn send(&self, s: &Send) -> Placed {
        let plan = &self.ir.plan;
        let (x, at) = self.source(s);
        let mut ty = match self.templates[TOP].from[&s.value] {
            Source::Input(v) => plan.shape_type(&self.ir.bodies[TOP].values[v].shape),
            Source::Line(l, k) => self.templates[TOP].lines[l].makes[k].1.clone(),
            Source::Last(f) => {
                let Source::Line(l, k) = self.templates[f].returned else { unreachable!("divide stops at layers that compute nothing") };
                self.templates[f].lines[l].makes[k].1.clone()
            }
        };
        ty.owner = plan.owner(Some(s.to));
        let hops = plan.hops(s.from, s.to).into_iter().map(|(d, from, to)| Hop { digit: plan.names(&[d]).remove(0), from, to }).collect();
        let op = Op::new("send", vec![Operand { value: x.clone(), axes: vec![] }], vec![Attr::Hops(hops)]).expect("send is always there");
        let (name, this) = self.sent[&(x, s.to)].clone();
        Placed { binary: this.binary, instr: Instr { id: this.id, op, out: Value { name, ty }, more: vec![], after: vec![at], bodies: vec![] } }
    }

    /// What a group reads: the value, or what it was sent.
    fn read(&self, made: Made, group: Option<usize>) -> Made {
        let Some(g) = group.filter(|_| !self.sent.is_empty()) else { return made };
        let key = (made.0, g);
        self.sent.get(&key).cloned().unwrap_or((key.0, made.1))
    }

    fn load(&self) -> Vec<Placed> {
        let mut all = vec![];
        for v in self.ir.plan.functions[TOP].values.ids() {
            if self.loops.keys().any(|f| self.entries(*f).contains(&v)) {
                continue; // every round loads its own
            }
            for copy in self.loads[&v].1.map_or(vec![Which::Top], |n| (0..n).map(Which::Layer).collect()) {
                let layer = if let Which::Layer(l) = copy { Some(l) } else { None };
                self.load_one(v, copy, self.place(v, layer), &mut all);
            }
        }
        all
    }

    /// The group that loads an input, or its entry for a layer, which is where the layer is.
    fn place(&self, v: ValueId, layer: Option<usize>) -> Option<usize> {
        let divided = self.stack(v).is_some_and(|axis| self.ir.plan.divides_layers(axis));
        layer.filter(|_| divided).map_or(self.ir.bodies[TOP].values[v].place.group, |l| self.ir.plan.group(l))
    }

    /// The axis of the layers, if each reads an entry of its own of this input.
    fn stack(&self, v: ValueId) -> Option<AxisId> {
        self.ir.bodies[TOP].steps.iter().find_map(|s| match s {
            Step::Repeat { axis, others, .. } if others.contains(&Argument::Entry(v)) => Some(*axis),
            _ => None,
        })
    }

    /// Loads an input and pads it.
    fn load_one(&self, v: ValueId, copy: Which, group: Option<usize>, all: &mut Vec<Placed>) {
        let mut shape = self.ir.bodies[TOP].values[v].shape.clone();
        if let Some(axis) = self.stack(v) {
            shape.axes.retain(|x| x.axis != axis);
        }
        let whole = shape.unpadded();
        let ty = self.ir.plan.shape_type(&whole);
        let owner = self.ir.plan.owner(group);
        let (name, mut at) = self.loaded(v, copy);
        let op = Op::new("load", vec![Operand { value: name.clone(), axes: vec![] }], vec![Attr::Coords(vec![])]).expect("load is always there");
        all.push(Placed { binary: self.leaf.clone(), instr: Instr { id: at.id.clone(), op, out: Value { name: name.clone(), ty: Type { owner: owner.clone(), ..ty } }, more: vec![], after: vec![], bodies: vec![] } });
        let mut x = name.clone();
        for (k, p) in paddings(&self.ir.plan, &whole, &shape, PADDED).into_iter().enumerate() {
            let id = InstrId { name: Series::Pad.id(self.pads[&v].0 + k), layer: self.layer(copy) };
            let op = bare(self.known, "pad", x, p.attrs).expect("pad is always there");
            x = ValueName { suffix: named(&self.ir.bodies[TOP].values[v].name, Some(&p.suffix)).suffix, ..name.clone() };
            let after = vec![std::mem::replace(&mut at, InstrRef { section: None, binary: self.leaf.clone(), id: id.clone() })];
            all.push(Placed { binary: self.leaf.clone(), instr: Instr { id, op, out: Value { name: x.clone(), ty: Type { owner: owner.clone(), ..p.ty } }, more: vec![], after, bodies: vec![] } });
        }
    }

    /// The inputs of which every layer of `f` reads an entry of its own, once each and in the order of the inputs.
    fn entries(&self, f: FunctionId) -> Vec<ValueId> {
        let has = |v: &ValueId| self.calls[&f].others.contains(&Argument::Entry(*v));
        self.ir.plan.functions[TOP].values.ids().filter(has).collect()
    }

    /// Decides which layers become loops.
    fn find_loops(&mut self) {
        let mut number = 0;
        for f in self.templates[TOP].calls.iter().map(|(_, f)| *f).collect::<Vec<_>>() {
            let entries = self.entries(f);
            let groups = &self.calls[&f].groups;
            let shared = self.calls.keys().any(|g| *g != f && self.entries(*g).iter().any(|v| entries.contains(v)));
            let elsewhere = entries.iter().any(|v| groups.iter().enumerate().any(|(l, g)| self.place(*v, Some(l)) != *g));
            let why = match self.templates[f].returned {
                Source::Line(..) if shared => "another repeat reads the same stack of inputs",
                Source::Line(..) if elsewhere => "an input that has an entry for every layer is on other devices than the layers",
                Source::Line(..) => {
                    let mut runs: Vec<Run> = vec![];
                    for (l, group) in groups.iter().enumerate() {
                        match runs.last_mut().filter(|r| r.group == *group) {
                            Some(r) => r.count += 1,
                            None => {
                                number += 1;
                                runs.push(Run { first: l, count: 1, group: *group, number });
                            }
                        }
                    }
                    self.loops.insert(f, runs);
                    continue;
                }
                _ => "a layer gives back what it gets, so there is nothing to repeat",
            };
            self.one_by_one.push((f, why));
        }
    }

    /// Where a loop was asked for and there is none.
    pub(super) fn warnings(&self) -> Vec<Problem> {
        let one = |(f, why): &(FunctionId, &str)| {
            let message = format!("the layers of {} are written one by one and not as a loop: {why}", self.ir.plan.functions[*f].name);
            Problem { warning: true, ..Problem::error(Pos::NONE, message) }
        };
        self.one_by_one.iter().map(one).collect()
    }

    fn layer(&self, copy: Which) -> Option<Layer> {
        match copy {
            Which::Top => None,
            Which::Layer(l) => Some(Layer::Number(l)),
            Which::Round => Some(Layer::Loop(self.round.clone())),
        }
    }

    fn loop_id(&self, r: &Run) -> InstrRef {
        InstrRef { section: None, binary: self.leaf.clone(), id: InstrId { name: Series::Loop.id(r.number), layer: None } }
    }

    /// What a loop calls the value that goes from layer to layer: like the function does, unless something else in it has that name.
    fn carried(&self, f: FunctionId) -> ValueName {
        let v = ValueId::FIRST;
        let made = |n: &Name| self.templates[f].lines.iter().flat_map(|l| &l.makes).any(|(m, _)| m.base == *n);
        let loaded = |n: &Name| self.entries(f).into_iter().any(|v| self.ir.bodies[TOP].values[v].name == *n);
        let mut name = self.ir.bodies[f].values[v].name.clone();
        while made(&name) || loaded(&name) {
            name = Name::new(&format!("{name}_in")).expect("letters and digits");
        }
        ValueName { layer: self.layer(Which::Round), ..local(&name) }
    }

    /// Layers as one loop. Its result has the name that the result of its last layer has if the layers are written one by one.
    fn looped(&self, f: FunctionId, run: Run) -> Placed {
        let t = &self.templates[f];
        let Source::Line(line, result) = t.returned else { unreachable!("no other function becomes a loop") };
        let (first, at) = self.read(self.passed(f, run.first), run.group);
        let mut after = vec![at];
        let mut lines = vec![];
        self.entries(f).into_iter().for_each(|v| self.load_one(v, Which::Round, run.group, &mut lines));
        for (l, from) in t.lines.iter().enumerate() {
            for s in &from.reads {
                if let Some(made) = self.shared(*s, f) {
                    let (_, at) = self.read(made, run.group);
                    if !after.contains(&at) {
                        after.push(at);
                    }
                }
            }
            lines.push(self.line(l, f, Which::Round, run.group));
        }
        let ty = Type { owner: self.ir.plan.owner(run.group), ..t.lines[line].makes[result].1.clone() };
        let out = Value { name: self.name(line, result, f, Which::Layer(run.first + run.count - 1)), ty };
        let rounds = Rounds { name: self.round.clone(), first: run.first, count: run.count };
        let op = Op::new("loop", vec![], vec![Attr::Rounds(rounds), Attr::Carry(vec![Carry { name: self.carried(f), first }])]).expect("loop is always there");
        let bodies = vec![Body { lines, yields: vec![self.name(line, result, f, Which::Round)] }];
        let InstrRef { binary, id, .. } = self.loop_id(&run);
        Placed { binary, instr: Instr { id, op, out, more: vec![], after, bodies } }
    }

    /// What all layers of `f` read alike, if `s` is such a value.
    fn shared(&self, s: Source, f: FunctionId) -> Option<Made> {
        let Source::Input(v) = s else { return None };
        match self.calls[&f].others.get(v.index().checked_sub(1)?)? {
            Argument::Shared(v) => Some(self.outer(self.templates[TOP].from[v])),
            Argument::Entry(_) => None,
        }
    }

    /// An input of the function that is placed, as the model reads it.
    fn input(&self, v: ValueId, copy: Which) -> Made {
        let (name, at) = self.loaded(v, copy);
        let Some((first, n)) = self.pads.get(&v) else { return (name, at) };
        let suffix = named(&self.ir.bodies[TOP].values[v].name, Some(PADDED)).suffix;
        (ValueName { suffix, ..name }, InstrRef { id: InstrId { name: Series::Pad.id(first + n - 1), layer: self.layer(copy) }, ..at })
    }

    /// What `load` gives.
    fn loaded(&self, v: ValueId, copy: Which) -> Made {
        let id = InstrId { name: Series::Load.id(self.loads[&v].0), layer: self.layer(copy) };
        let name = ValueName { layer: self.layer(copy), ..local(&self.ir.bodies[TOP].values[v].name) };
        (name, InstrRef { section: None, binary: self.leaf.clone(), id })
    }

    fn line(&self, line: usize, f: FunctionId, copy: Which, group: Option<usize>) -> Placed {
        let l = &self.templates[f].lines[line];
        let mut op = l.op.clone();
        let mut after: Vec<InstrRef> = vec![];
        for (x, s) in op.operands_mut().iter_mut().zip(&l.reads) {
            // a loop waits for what comes from outside of it
            let (made, waits) = match (copy, s) {
                (Which::Top, _) => (self.outer(*s), true),
                (Which::Round, Source::Input(v)) if v.index() == 0 => {
                    x.value = self.carried(f);
                    continue;
                }
                _ => (self.inner(*s, f, copy), copy != Which::Round || self.shared(*s, f).is_none()),
            };
            let (name, at) = self.read(made, group);
            x.value = name;
            if waits && !after.contains(&at) {
                after.push(at);
            }
        }
        let owner = self.ir.plan.owner(group);
        let mut outs = l.makes.iter().enumerate().map(|(k, (_, ty))| Value { name: self.name(line, k, f, copy), ty: Type { owner: owner.clone(), ..ty.clone() } });
        let out = outs.next().expect("every instruction has a result");
        Placed { binary: l.binary.clone(), instr: Instr { id: self.id(l, f, copy), op, out, more: outs.collect(), after, bodies: vec![] } }
    }

    fn id(&self, l: &Line, f: FunctionId, copy: Which) -> InstrId {
        let before = self.before.get(&(f, l.id.0)).copied().unwrap_or(0);
        InstrId { name: l.id.0.id(before + l.id.1), layer: self.layer(copy) }
    }

    fn made(&self, line: usize, result: usize, f: FunctionId, copy: Which) -> Made {
        let l = &self.templates[f].lines[line];
        // what the last layer of a loop makes is the result of the loop, and nobody else reads what a single layer makes
        if let (Which::Layer(n), Some(runs)) = (copy, self.loops.get(&f)) {
            let run = runs.iter().find(|r| n < r.first + r.count).expect("every layer is in a loop");
            return (self.name(line, result, f, copy), self.loop_id(run));
        }
        (self.name(line, result, f, copy), InstrRef { section: None, binary: l.binary.clone(), id: self.id(l, f, copy) })
    }

    /// A value of the function that is placed.
    pub(super) fn outer(&self, s: Source) -> Made {
        match s {
            Source::Input(v) => self.input(v, Which::Top),
            Source::Line(l, k) => self.made(l, k, TOP, Which::Top),
            Source::Last(f) => self.passed(f, self.calls[&f].layers),
        }
    }

    /// A value that a layer of `f` reads.
    fn inner(&self, s: Source, f: FunctionId, copy: Which) -> Made {
        match s {
            Source::Line(l, k) => self.made(l, k, f, copy),
            Source::Input(v) if v.index() == 0 => match copy {
                Which::Layer(layer) => self.passed(f, layer),
                _ => unreachable!("a loop carries it"),
            },
            Source::Input(v) => match self.calls[&f].others[v.index() - 1] {
                Argument::Shared(v) => self.outer(self.templates[TOP].from[&v]),
                Argument::Entry(v) => self.input(v, copy),
            },
            Source::Last(_) => unreachable!("there are no layers inside of layers"),
        }
    }

    /// What the first `layers` layers pass on to the next one.
    fn passed(&self, f: FunctionId, layers: usize) -> Made {
        match self.templates[f].returned {
            // a function can also give back what it got
            Source::Input(v) if v.index() == 0 => self.outer(self.templates[TOP].from[&self.calls[&f].first]),
            _ if layers == 0 => self.outer(self.templates[TOP].from[&self.calls[&f].first]),
            s => self.inner(s, f, Which::Layer(layers - 1)),
        }
    }
}
