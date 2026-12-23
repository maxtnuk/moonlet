//! Puts templates together: copies them for every layer, or once for a loop over the layers, and gives instructions and values the names that they have in the file.

mod inputs;
mod loops;
mod sends;

use super::names::Series;
use super::template::{Line, Source, Template};
use crate::divided::{Argument, Divided, Run, Step, TOP};
use crate::plan::table::{FunctionId, Id, Table, ValueId};
use moonlet::ops::Instructions;
use moonlet::{BinaryName, Instr, InstrId, InstrRef, Layer, Name, Placed, Type, Value, ValueName};
use std::collections::HashMap;

/// Something to write: a value and the instruction that makes it.
type Made = (ValueName, InstrRef);

/// A line, which of its results, the function and the layer.
type Origin = (usize, usize, FunctionId, Which);

/// Which copy of a function a line belongs to.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Which {
    /// The function that is placed has only one.
    Top,
    Layer(usize),
    /// The lines inside of a loop, which stand for several layers.
    Round,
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
    /// Empty if the layers are written one by one.
    loops: &'a [Run],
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
    /// What makes each returned value: the line, which of its results, the function and the layer. `None` if it is an input.
    results: Vec<Option<Origin>>,
    /// What stands for the layer in the names inside of a loop.
    round: Name,
}

impl<'a> Linker<'a> {
    pub(super) fn new(ir: &'a Divided, templates: Table<FunctionId, Template>, leaf: &'a BinaryName, known: &'a Instructions) -> Linker<'a> {
        let calls = calls(ir);
        let (loads, pads, padded) = inputs::numbers(ir, &calls);
        let before = before(&templates, padded);
        let mut l = Linker { ir, templates, leaf, known, calls, loads, pads, before, sent: HashMap::new(), results: vec![], round: round(ir) };
        l.results = l.templates[TOP].returned.iter().map(|s| l.origin(*s)).collect();
        l.find_sent();
        l
    }

    /// The line that makes a value of the function that is placed.
    fn origin(&self, mut s: Source) -> Option<Origin> {
        loop {
            s = match s {
                Source::Input(_) => return None,
                Source::Line(l, k) => return Some((l, k, TOP, Which::Top)),
                Source::Last(f) => {
                    let call = &self.calls[&f];
                    // a layer can give back what it gets
                    let v = match self.templates[f].passed_on() {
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

    /// The name of what a line makes. A result of the program has one that does not say which layer made it.
    fn name(&self, line: usize, result: usize, f: FunctionId, copy: Which) -> ValueName {
        if let Some(k) = self.results.iter().position(|r| *r == Some((line, result, f, copy))) {
            return self.ir.bodies[TOP].returned[k].name.clone();
        }
        ValueName { layer: self.layer(copy), ..self.templates[f].lines[line].makes[result].0.clone() }
    }

    /// All that is to be written, in the order of the text.
    pub(super) fn jobs(&self) -> Vec<Job> {
        let mut all = vec![Job::Loads, Job::Sends];
        let mut at = 0;
        for (line, f) in &self.templates[TOP].calls {
            all.push(Job::Lines(at, *line));
            match self.calls[f].loops {
                [] => all.extend((0..self.calls[f].layers).map(|l| Job::Layer(*f, l))),
                runs => all.extend((0..runs.len()).map(|k| Job::Loop(*f, k))),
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
            Job::Loop(f, k) => vec![self.looped(f, self.calls[&f].loops[k])],
        }
    }

    /// What a group reads: the value, or what it was sent.
    fn read(&self, made: Made, group: Option<usize>) -> Made {
        let Some(g) = group.filter(|_| !self.sent.is_empty()) else { return made };
        let key = (made.0, g);
        self.sent.get(&key).cloned().unwrap_or((key.0, made.1))
    }

    fn layer(&self, copy: Which) -> Option<Layer> {
        match copy {
            Which::Top => None,
            Which::Layer(l) => Some(Layer::Number(l)),
            Which::Round => Some(Layer::Loop(self.round.clone())),
        }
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
        if let Which::Layer(n) = copy && let Some(run) = self.calls[&f].loops.iter().find(|r| n < r.first + r.count) {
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
        match self.templates[f].passed_on() {
            // a function can also give back what it got
            Source::Input(v) if v.index() == 0 => self.outer(self.templates[TOP].from[&self.calls[&f].first]),
            _ if layers == 0 => self.outer(self.templates[TOP].from[&self.calls[&f].first]),
            s => self.inner(s, f, Which::Layer(layers - 1)),
        }
    }
}

fn calls<'a>(ir: &'a Divided) -> HashMap<FunctionId, Call<'a>> {
    let one = |s: &'a Step| {
        let Step::Repeat { function, layers, first, others, loops, .. } = s else { return None };
        Some((*function, Call { first: *first, others, layers: *layers, groups: ir.groups(s), loops }))
    };
    ir.bodies[TOP].steps.iter().filter_map(one).collect()
}

/// How many instructions of each series come before those of a function: names are counted through the program, but by themselves for
/// those with and without a layer. `padded` is the number of `pad` instructions for inputs without and with a layer.
fn before(templates: &Table<FunctionId, Template>, padded: [usize; 2]) -> HashMap<(FunctionId, Series), usize> {
    let mut before = HashMap::from([((TOP, Series::Pad), padded[0])]);
    let mut sum = HashMap::from([(Series::Pad, padded[1])]);
    for (_, f) in &templates[TOP].calls {
        for l in &templates[*f].lines {
            let start = *before.entry((*f, l.id.0)).or_insert_with(|| sum.get(&l.id.0).copied().unwrap_or(0));
            sum.insert(l.id.0, start + l.id.1);
        }
    }
    before
}

/// `l`, unless a level has this name.
fn round(ir: &Divided) -> Name {
    let free = |n: &String| ir.plan.levels.iter().all(|l| l.name.as_str() != n);
    let name = (1..).map(|k| if k == 1 { "l".to_string() } else { format!("l_{k}") }).find(free);
    Name::new(&name.expect("there are more names than levels")).expect("letters and digits")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, looped};
    use crate::plan::shape::local;
    use moonlet::{Attr, Op, Operand, Topology};

    fn line(id: (Series, usize)) -> Line {
        let op = Op::new("load", vec![Operand { value: local(&Name::new("x").unwrap()), axes: vec![] }], vec![Attr::Coords(vec![])]).unwrap();
        Line { binary: BinaryName::new("chip").unwrap(), id, op, reads: vec![], makes: vec![] }
    }

    fn template(lines: Vec<Line>, calls: Vec<(usize, FunctionId)>) -> Template {
        Template { lines, calls, returned: vec![Source::Input(ValueId::FIRST)], groups: vec![], from: HashMap::new() }
    }

    /// The second repeated function counts on from the first, each series by itself.
    #[test]
    fn names_are_counted_through_the_program() {
        let (g, h) = (FunctionId::new(1), FunctionId::new(2));
        let mut all = Table::new();
        let _: FunctionId = all.add(template(vec![line((Series::Product, 1))], vec![(0, g), (0, h)]));
        let _: FunctionId = all.add(template(vec![line((Series::Product, 1)), line((Series::Product, 2)), line((Series::Pad, 1))], vec![]));
        let _: FunctionId = all.add(template(vec![line((Series::Product, 1)), line((Series::Pad, 1)), line((Series::Other, 1))], vec![]));
        let b = before(&all, [3, 5]);
        assert_eq!((b[&(g, Series::Product)], b[&(h, Series::Product)], b[&(h, Series::Other)]), (0, 2, 0));
        // after the padding of the inputs: those without a layer, and those with one
        assert_eq!((b[&(TOP, Series::Pad)], b[&(g, Series::Pad)], b[&(h, Series::Pad)]), (3, 5, 6));
        // lines of the function that is placed have names without a layer, so they do not count here
        assert_eq!(b.get(&(TOP, Series::Product)), None);
    }

    #[test]
    fn the_name_for_the_round() {
        let of = |level: &str| {
            let mut cx = context(1, 2, "");
            cx.topology = Topology::parse("g", &format!("level {level} device\nlevel node = {level} × 2  nvswitch bw=900\n")).unwrap();
            round(&looped(&cx, "f(x : {t:8}):\n  return silu(x)\n")).to_string()
        };
        assert_eq!((of("chip"), of("l")), ("l".to_string(), "l_2".to_string()));
    }
}
