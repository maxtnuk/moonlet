//! The pass `lower`: writes the instructions.
//!
//! Every function is translated by itself and once, into a [`Template`]. The layers of a repeated function are copies of its
//! template with their own names. Templates and copies are independent jobs; what they give is put together in the order of
//! the text, so the result does not depend on the number of threads.

use crate::divided::*;
use crate::jobs::in_order;
use crate::pass::{Context, Pass};
use crate::table::*;
use moonlet::ops::{Instructions, Kind};
use moonlet::verify::Levels;
use moonlet::{Attr, BinaryName, Instr, InstrId, InstrRef, Name, Op, Operand, OpDef, Placed, Program, ReduceGroup, ReduceOp, System, Type, Value, ValueName};
use moonlet_logical::{Pos, Problem};
use std::collections::HashMap;
use std::sync::Arc;

/// See [`System`].
pub(crate) struct Lower;

impl Pass for Lower {
    type From = Divided;
    type To = System;

    fn name(&self) -> &str {
        "lower"
    }

    fn run(&self, cx: &Context, ir: Divided) -> Result<(System, Vec<Problem>), Vec<Problem>> {
        let wrong = |e: String| vec![Problem::error(Pos::NONE, e)];
        let levels = cx.topology.levels().map_err(wrong)?;
        let maker = Maker { cx, ir: &ir, levels: &levels };
        let ids: Vec<FunctionId> = ir.bodies.ids().collect();
        let mut templates = Table::new();
        let mut problems = vec![];
        for t in in_order(cx.threads, ids, |f| maker.template(f)) {
            match t {
                Ok(t) => {
                    let _: FunctionId = templates.add(t);
                }
                Err(e) => problems.push(Problem::error(Pos::NONE, e)),
            }
        }
        if !problems.is_empty() {
            return Err(problems);
        }
        let l = Linker::new(&ir, templates, &levels.leaf);
        let instrs = in_order(cx.threads, l.jobs(), |j| l.copy(j)).concat();
        let returns = l.outer(l.templates[TOP].returned).0;
        let mut system = System::new(cx.topology.clone(), Program { splits: ir.plan.splits(), instrs }, returns);
        system.ops = definitions(&system, &cx.instructions).map_err(wrong)?;
        Ok((system, vec![]))
    }
}

/// The function that is placed.
const TOP: FunctionId = FunctionId::FIRST;

/// Those that a file has to bring, because not every program knows them.
fn definitions(s: &System, known: &Instructions) -> Result<Vec<Arc<OpDef>>, String> {
    let standard = Instructions::standard();
    let mut all: Vec<Arc<OpDef>> = vec![];
    for p in &s.program.instrs {
        let def = p.instr.op.def();
        if standard.find(def.name()).is_some() || all.iter().any(|d| d.name() == def.name()) {
            continue;
        }
        if let Some(d) = def.definition() {
            known.declare(&mut all, d.clone())?;
        }
    }
    all.sort_by_key(|d| d.name());
    Ok(all)
}

/// Where a value of a function comes from.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Source {
    Input(ValueId),
    /// A line of the template, and which of its results.
    Line(usize, usize),
    /// The last layer of a repeated function.
    Last(FunctionId),
}

/// What an instruction is called: `m1` is the first product.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Series {
    Load,
    Product,
    Other,
    Reduce,
    Gather,
}

impl Series {
    fn id(self, number: usize) -> Name {
        let s = match self {
            Series::Load => "ld",
            Series::Product => "m",
            Series::Other => "e",
            Series::Reduce => "ar",
            Series::Gather => "ag",
        };
        Name::new(&format!("{s}{number}")).expect("letters and digits")
    }
}

/// An instruction with names that are good for one layer.
#[derive(Debug)]
struct Line {
    binary: BinaryName,
    /// Counted from 1 in each series of the function.
    id: (Series, usize),
    op: Op,
    reads: Vec<Source>,
    makes: Vec<(ValueName, Type)>,
}

/// A function as instructions.
#[derive(Debug)]
struct Template {
    lines: Vec<Line>,
    /// Repeated functions, and the number of lines before each.
    calls: Vec<(usize, FunctionId)>,
    returned: Source,
    /// Where every value comes from, for those that call this function.
    from: HashMap<ValueId, Source>,
}

struct Maker<'a> {
    cx: &'a Context,
    ir: &'a Divided,
    levels: &'a Levels,
}

impl Maker<'_> {
    fn template(&self, f: FunctionId) -> Result<Template, String> {
        let (b, plan) = (&self.ir.bodies[f], &self.ir.plan);
        let mut t = Template { lines: vec![], calls: vec![], returned: Source::Input(b.returned), from: HashMap::new() };
        let mut from: HashMap<ValueId, Source> = plan.functions[f].values.ids().map(|v| (v, Source::Input(v))).collect();
        let mut counts: HashMap<Series, usize> = HashMap::new();
        let mut count = |s: Series| {
            let n = counts.entry(s).or_default();
            *n += 1;
            (s, *n)
        };
        for s in &b.steps {
            let (op, reads, makes) = match s {
                Step::Compute { op, reads, makes } => (op, reads, makes),
                Step::Repeat { function, makes, .. } => {
                    t.calls.push((t.lines.len(), *function));
                    from.insert(*makes, Source::Last(*function));
                    continue;
                }
            };
            let gathered = |v: ValueId| v == b.returned && !b.gathered.is_empty();
            let series = if op.mnemonic() == "matmul" { Series::Product } else { Series::Other };
            let line = t.lines.len();
            let named = makes.iter().map(|(v, partial)| {
                let value = &b.values[*v];
                let suffix = if !partial.is_empty() { Some("p") } else if gathered(*v) { Some("s") } else { None };
                (named(&value.name, suffix), plan.shape_type(&Shape { partial: partial.clone(), ..value.shape.clone() }))
            });
            t.lines.push(Line { binary: self.levels.leaf.clone(), id: count(series), op: op.clone(), reads: reads.iter().map(|v| from[v]).collect(), makes: named.collect() });
            for (k, (v, partial)) in makes.iter().enumerate() {
                from.insert(*v, Source::Line(line, k));
                let Some(digit) = partial.first() else { continue };
                // the topology has one level, so all digits belong to it
                let level = plan.levels[plan.digits[*digit].level].name.clone();
                let x = t.lines[line].makes[k].0.clone();
                let value = &b.values[*v];
                let makes = (named_as(&value.name, gathered(*v)), plan.shape_type(&value.shape));
                let l = self.exchange("all_reduce", x, from[v], vec![Attr::Group(ReduceGroup::Level(level)), Attr::ReduceOp(ReduceOp::Sum)], count(Series::Reduce), makes)?;
                from.insert(*v, Source::Line(t.lines.len(), 0));
                t.lines.push(l);
            }
        }
        // the value that is returned has to be whole
        let value = &b.values[b.returned];
        let mut shape = value.shape.clone();
        for (k, a) in b.gathered.iter().enumerate() {
            let digits = shape.axes.iter_mut().find(|(x, _)| x == a).map(|(_, d)| std::mem::take(d)).unwrap_or_default();
            let level = plan.levels[plan.digits[*digits.first().ok_or("nothing to gather")?].level].name.clone();
            let devices = digits.iter().map(|d| plan.digits[*d].count).product();
            let x = match from[&b.returned] {
                Source::Line(l, k) => t.lines[l].makes[k].0.clone(),
                // the linker gives the name
                Source::Input(_) | Source::Last(_) => local(&value.name),
            };
            let id = count(Series::Gather);
            let name = if k + 1 == b.gathered.len() { local(&value.name) } else { named(&value.name, Some(&format!("g{}", id.1))) };
            let attrs = vec![Attr::Group(ReduceGroup::Level(level)), Attr::Axis(plan.axes[*a].name.clone()), Attr::Order((0..devices).collect())];
            let l = self.exchange("all_gather", x, from[&b.returned], attrs, id, (name, plan.shape_type(&shape)))?;
            from.insert(b.returned, Source::Line(t.lines.len(), 0));
            t.lines.push(l);
        }
        t.returned = from[&b.returned];
        t.from = from;
        Ok(t)
    }

    /// A line for communication. The instruction says which link executes it.
    fn exchange(&self, name: &str, x: ValueName, from: Source, attrs: Vec<Attr>, id: (Series, usize), makes: (ValueName, Type)) -> Result<Line, String> {
        let def = self.cx.instructions.find(name).ok_or_else(|| format!("there is no instruction {name}"))?;
        let op = Op::of(def, vec![Operand { value: x, axes: vec![] }], attrs)?;
        let binary = match op.kind() {
            Kind::Collective(c) => c.binaries(&op, self.levels).first().map(|b| (*b).clone()),
            _ => None,
        };
        let binary = binary.ok_or_else(|| format!("no link of the topology can execute {op}"))?;
        Ok(Line { binary, id, op, reads: vec![from], makes: vec![makes] })
    }
}

fn named(name: &Name, suffix: Option<&str>) -> ValueName {
    let suffix = suffix.map(|s| Name::new(s).expect("letters and digits"));
    ValueName { suffix: suffix.into_iter().collect(), ..local(name) }
}

/// `y.s` is a value that is gathered later.
fn named_as(name: &Name, gathered: bool) -> ValueName {
    named(name, gathered.then_some("s"))
}

/// Something to write: a value and the instruction that makes it.
type Made = (ValueName, InstrRef);

/// Lines that can be written without waiting for others.
#[derive(Debug, Clone, Copy)]
enum Job {
    Loads,
    /// Lines of the function that is placed.
    Lines(usize, usize),
    Layer(FunctionId, usize),
}

/// How a repeated function is called.
struct Call<'a> {
    first: ValueId,
    others: &'a [Argument],
    layers: usize,
}

/// Puts templates together.
struct Linker<'a> {
    ir: &'a Divided,
    templates: Table<FunctionId, Template>,
    leaf: &'a BinaryName,
    calls: HashMap<FunctionId, Call<'a>>,
    /// For every input that is loaded: its number, and how many layers have an entry of their own.
    loads: HashMap<ValueId, (usize, Option<usize>)>,
    /// How many instructions of a series other repeated functions before this one have.
    before: HashMap<(FunctionId, Series), usize>,
}

impl<'a> Linker<'a> {
    fn new(ir: &'a Divided, templates: Table<FunctionId, Template>, leaf: &'a BinaryName) -> Linker<'a> {
        let mut calls = HashMap::new();
        let mut entries: HashMap<ValueId, usize> = HashMap::new();
        for s in &ir.bodies[TOP].steps {
            let Step::Repeat { function, layers, first, others, .. } = s else { continue };
            calls.insert(*function, Call { first: *first, others, layers: *layers });
            others.iter().for_each(|a| if let Argument::Entry(v) = a { entries.insert(*v, *layers); });
        }
        // values with and without a layer are counted by themselves
        let mut numbers = [0, 0];
        let loads = ir.plan.functions[TOP].values.ids().map(|v| {
            let layers = entries.get(&v).copied();
            let n = &mut numbers[layers.is_some() as usize];
            *n += 1;
            (v, (*n, layers))
        });
        let loads = loads.collect();
        let (mut before, mut sum) = (HashMap::new(), HashMap::<Series, usize>::new());
        for (_, f) in &templates[TOP].calls {
            for l in &templates[*f].lines {
                let start = *before.entry((*f, l.id.0)).or_insert_with(|| sum.get(&l.id.0).copied().unwrap_or(0));
                sum.insert(l.id.0, start + l.id.1);
            }
        }
        Linker { ir, templates, leaf, calls, loads, before }
    }

    /// All that is to be written, in the order of the text.
    fn jobs(&self) -> Vec<Job> {
        let mut all = vec![Job::Loads];
        let mut at = 0;
        for (line, f) in &self.templates[TOP].calls {
            all.push(Job::Lines(at, *line));
            all.extend((0..self.calls[f].layers).map(|l| Job::Layer(*f, l)));
            at = *line;
        }
        all.push(Job::Lines(at, self.templates[TOP].lines.len()));
        all
    }

    fn copy(&self, job: Job) -> Vec<Placed> {
        match job {
            Job::Loads => self.load(),
            Job::Lines(a, b) => self.templates[TOP].lines[a..b].iter().map(|l| self.line(l, TOP, None)).collect(),
            Job::Layer(f, layer) => self.templates[f].lines.iter().map(|l| self.line(l, f, Some(layer))).collect(),
        }
    }

    fn load(&self) -> Vec<Placed> {
        let mut all = vec![];
        for v in self.ir.plan.functions[TOP].values.ids() {
            let mut shape = self.ir.bodies[TOP].values[v].shape.clone();
            let layers = self.loads[&v].1;
            if let Some(Step::Repeat { axis, .. }) = self.ir.bodies[TOP].steps.iter().find(|s| matches!(s, Step::Repeat { others, .. } if others.contains(&Argument::Entry(v)))) {
                shape.axes.retain(|(a, _)| a != axis);
            }
            let ty = self.ir.plan.shape_type(&shape);
            for layer in layers.map_or(vec![None], |n| (0..n).map(Some).collect()) {
                let (name, at) = self.input(v, layer);
                let op = Op::new("load", vec![Operand { value: name.clone(), axes: vec![] }], vec![Attr::Coords(vec![])]).expect("load is always there");
                all.push(Placed { binary: self.leaf.clone(), instr: Instr { id: at.id, op, out: Value { name, ty: ty.clone() }, more: vec![], after: vec![] } });
            }
        }
        all
    }

    /// An input of the function that is placed.
    fn input(&self, v: ValueId, layer: Option<usize>) -> Made {
        let id = InstrId { name: Series::Load.id(self.loads[&v].0), layer };
        let name = ValueName { layer, ..local(&self.ir.bodies[TOP].values[v].name) };
        (name, InstrRef { section: None, binary: self.leaf.clone(), id })
    }

    fn line(&self, l: &Line, f: FunctionId, layer: Option<usize>) -> Placed {
        let mut op = l.op.clone();
        let mut after: Vec<InstrRef> = vec![];
        for (x, s) in op.operands_mut().iter_mut().zip(&l.reads) {
            let (name, at) = layer.map_or_else(|| self.outer(*s), |n| self.inner(*s, f, n));
            x.value = name;
            if !after.contains(&at) {
                after.push(at);
            }
        }
        let mut outs = l.makes.iter().map(|(n, ty)| Value { name: ValueName { layer, ..n.clone() }, ty: ty.clone() });
        let out = outs.next().expect("every instruction has a result");
        Placed { binary: l.binary.clone(), instr: Instr { id: self.id(l, f, layer), op, out, more: outs.collect(), after } }
    }

    fn id(&self, l: &Line, f: FunctionId, layer: Option<usize>) -> InstrId {
        let before = self.before.get(&(f, l.id.0)).copied().unwrap_or(0);
        InstrId { name: l.id.0.id(before + l.id.1), layer }
    }

    fn made(&self, line: usize, result: usize, f: FunctionId, layer: Option<usize>) -> Made {
        let l = &self.templates[f].lines[line];
        let name = ValueName { layer, ..l.makes[result].0.clone() };
        (name, InstrRef { section: None, binary: l.binary.clone(), id: self.id(l, f, layer) })
    }

    /// A value of the function that is placed.
    fn outer(&self, s: Source) -> Made {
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
