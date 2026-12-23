//! Puts templates together: copies them for every layer, and gives instructions and values the names that they have in the file.

use super::template::*;
use super::TOP;
use crate::passes::divided::*;
use crate::table::*;
use moonlet::ops::Instructions;
use moonlet::{Attr, BinaryName, Hop, Instr, InstrId, InstrRef, Layer, Name, Op, Operand, Placed, Type, Value, ValueName};
use std::collections::HashMap;

/// Something to write: a value and the instruction that makes it.
type Made = (ValueName, InstrRef);

/// Lines that can be written without waiting for others.
#[derive(Debug, Clone, Copy)]
pub(super) enum Job {
    Loads,
    Sends,
    /// Lines of the function that is placed.
    Lines(usize, usize),
    Layer(FunctionId, usize),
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
    result: Option<(usize, usize, FunctionId, Option<usize>)>,
}

impl<'a> Linker<'a> {
    pub(super) fn new(ir: &'a Divided, templates: Table<FunctionId, Template>, leaf: &'a BinaryName, known: &'a Instructions) -> Linker<'a> {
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
        let mut l = Linker { ir, templates, leaf, known, calls, loads, pads, before, sent: HashMap::new(), result: None };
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
    fn origin(&self, mut s: Source) -> Option<(usize, usize, FunctionId, Option<usize>)> {
        loop {
            s = match s {
                Source::Input(_) => return None,
                Source::Line(l, k) => return Some((l, k, TOP, None)),
                Source::Last(f) => {
                    let call = &self.calls[&f];
                    // a layer can give back what it gets
                    let v = match self.templates[f].returned {
                        Source::Line(l, k) => return Some((l, k, f, Some(call.layers - 1))),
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
    fn name(&self, line: usize, result: usize, f: FunctionId, layer: Option<usize>) -> ValueName {
        if self.result == Some((line, result, f, layer)) {
            return local(&self.ir.bodies[TOP].values[self.ir.bodies[TOP].returned].name);
        }
        ValueName { layer: layer.map(Layer::Number), ..self.templates[f].lines[line].makes[result].0.clone() }
    }

    /// All that is to be written, in the order of the text.
    pub(super) fn jobs(&self) -> Vec<Job> {
        let mut all = vec![Job::Loads, Job::Sends];
        let mut at = 0;
        for (line, f) in &self.templates[TOP].calls {
            all.push(Job::Lines(at, *line));
            all.extend((0..self.calls[f].layers).map(|l| Job::Layer(*f, l)));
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
                (a..b).map(|l| self.line(l, TOP, None, t.groups[l])).collect()
            }
            Job::Layer(f, layer) => (0..self.templates[f].lines.len()).map(|l| self.line(l, f, Some(layer), self.calls[&f].groups[layer])).collect(),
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
            let mut shape = self.ir.bodies[TOP].values[v].shape.clone();
            let layers = self.loads[&v].1;
            let mut divided = false;
            if let Some(Step::Repeat { axis, .. }) = self.ir.bodies[TOP].steps.iter().find(|s| matches!(s, Step::Repeat { others, .. } if others.contains(&Argument::Entry(v)))) {
                shape.axes.retain(|x| x.axis != *axis);
                divided = self.ir.plan.divides_layers(*axis);
            }
            let whole = shape.unpadded();
            let ty = self.ir.plan.shape_type(&whole);
            for layer in layers.map_or(vec![None], |n| (0..n).map(Some).collect()) {
                // the entry for a layer is where the layer is
                let group = layer.filter(|_| divided).map_or(self.ir.bodies[TOP].values[v].place.group, |l| self.ir.plan.group(l));
                let owner = self.ir.plan.owner(group);
                let (name, mut at) = self.loaded(v, layer);
                let op = Op::new("load", vec![Operand { value: name.clone(), axes: vec![] }], vec![Attr::Coords(vec![])]).expect("load is always there");
                all.push(Placed { binary: self.leaf.clone(), instr: Instr { id: at.id.clone(), op, out: Value { name: name.clone(), ty: Type { owner: owner.clone(), ..ty.clone() } }, more: vec![], after: vec![], bodies: vec![] } });
                let mut x = name.clone();
                for (k, p) in paddings(&self.ir.plan, &whole, &shape, PADDED).into_iter().enumerate() {
                    let id = InstrId { name: Series::Pad.id(self.pads[&v].0 + k), layer: layer.map(Layer::Number) };
                    let op = bare(self.known, "pad", x, p.attrs).expect("pad is always there");
                    x = ValueName { suffix: named(&self.ir.bodies[TOP].values[v].name, Some(&p.suffix)).suffix, ..name.clone() };
                    let after = vec![std::mem::replace(&mut at, InstrRef { section: None, binary: self.leaf.clone(), id: id.clone() })];
                    all.push(Placed { binary: self.leaf.clone(), instr: Instr { id, op, out: Value { name: x.clone(), ty: Type { owner: owner.clone(), ..p.ty } }, more: vec![], after, bodies: vec![] } });
                }
            }
        }
        all
    }

    /// An input of the function that is placed, as the model reads it.
    fn input(&self, v: ValueId, layer: Option<usize>) -> Made {
        let (name, at) = self.loaded(v, layer);
        let Some((first, n)) = self.pads.get(&v) else { return (name, at) };
        let suffix = named(&self.ir.bodies[TOP].values[v].name, Some(PADDED)).suffix;
        (ValueName { suffix, ..name }, InstrRef { id: InstrId { name: Series::Pad.id(first + n - 1), layer: layer.map(Layer::Number) }, ..at })
    }

    /// What `load` gives.
    fn loaded(&self, v: ValueId, layer: Option<usize>) -> Made {
        let id = InstrId { name: Series::Load.id(self.loads[&v].0), layer: layer.map(Layer::Number) };
        let name = ValueName { layer: layer.map(Layer::Number), ..local(&self.ir.bodies[TOP].values[v].name) };
        (name, InstrRef { section: None, binary: self.leaf.clone(), id })
    }

    fn line(&self, line: usize, f: FunctionId, layer: Option<usize>, group: Option<usize>) -> Placed {
        let l = &self.templates[f].lines[line];
        let mut op = l.op.clone();
        let mut after: Vec<InstrRef> = vec![];
        for (x, s) in op.operands_mut().iter_mut().zip(&l.reads) {
            let (name, at) = self.read(layer.map_or_else(|| self.outer(*s), |n| self.inner(*s, f, n)), group);
            x.value = name;
            if !after.contains(&at) {
                after.push(at);
            }
        }
        let owner = self.ir.plan.owner(group);
        let mut outs = l.makes.iter().enumerate().map(|(k, (_, ty))| Value { name: self.name(line, k, f, layer), ty: Type { owner: owner.clone(), ..ty.clone() } });
        let out = outs.next().expect("every instruction has a result");
        Placed { binary: l.binary.clone(), instr: Instr { id: self.id(l, f, layer), op, out, more: outs.collect(), after, bodies: vec![] } }
    }

    fn id(&self, l: &Line, f: FunctionId, layer: Option<usize>) -> InstrId {
        let before = self.before.get(&(f, l.id.0)).copied().unwrap_or(0);
        InstrId { name: l.id.0.id(before + l.id.1), layer: layer.map(Layer::Number) }
    }

    fn made(&self, line: usize, result: usize, f: FunctionId, layer: Option<usize>) -> Made {
        let l = &self.templates[f].lines[line];
        (self.name(line, result, f, layer), InstrRef { section: None, binary: l.binary.clone(), id: self.id(l, f, layer) })
    }

    /// A value of the function that is placed.
    pub(super) fn outer(&self, s: Source) -> Made {
        match s {
            Source::Input(v) => self.input(v, None),
            Source::Line(l, k) => self.made(l, k, TOP, None),
            Source::Last(f) => self.passed(f, self.calls[&f].layers),
        }
    }

    /// A value that a layer of `f` reads.
    fn inner(&self, s: Source, f: FunctionId, layer: usize) -> Made {
        match s {
            Source::Line(l, k) => self.made(l, k, f, Some(layer)),
            Source::Input(v) if v.index() == 0 => self.passed(f, layer),
            Source::Input(v) => match self.calls[&f].others[v.index() - 1] {
                Argument::Shared(v) => self.outer(self.templates[TOP].from[&v]),
                Argument::Entry(v) => self.input(v, Some(layer)),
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
            s => self.inner(s, f, layers - 1),
        }
    }
}
