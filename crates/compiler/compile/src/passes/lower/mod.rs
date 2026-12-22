//! The pass `lower`: writes the instructions.
//!
//! Every function is translated by itself and once, into a [`Template`]. The layers of a repeated function are copies of its
//! template with their own names. Templates and copies are independent jobs; what they give is put together in the order of
//! the text, so the result does not depend on the number of threads.

mod linker;

use crate::passes::divided::*;
use crate::passes::jobs::in_order;
use crate::pass::{Context, Pass};
use crate::placement::plan::Plan;
use crate::table::*;
use linker::Linker;
use moonlet::ops::{Instructions, Kind};
use moonlet::verify::Levels;
use moonlet::{Attr, BinaryName, Name, Op, Operand, OpDef, Program, ReduceGroup, ReduceOp, Size, System, Type, ValueName};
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
        let l = Linker::new(&ir, templates, &levels.leaf, &cx.instructions);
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
    Pad,
    Trim,
    Send,
}

impl Series {
    fn id(self, number: usize) -> Name {
        let s = match self {
            Series::Load => "ld",
            Series::Product => "m",
            Series::Other => "e",
            Series::Reduce => "ar",
            Series::Gather => "ag",
            Series::Pad => "pd",
            Series::Trim => "tr",
            Series::Send => "sd",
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
    /// The group of devices for each line. Only of the function that is placed.
    groups: Vec<Option<usize>>,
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
        let mut t = Template { lines: vec![], groups: vec![], calls: vec![], returned: Source::Input(b.returned), from: HashMap::new() };
        let mut from: HashMap<ValueId, Source> = plan.functions[f].values.ids().map(|v| (v, Source::Input(v))).collect();
        let mut counts: HashMap<Series, usize> = HashMap::new();
        let mut count = |s: Series| {
            let n = counts.entry(s).or_default();
            *n += 1;
            (s, *n)
        };
        let mut group = None;
        for s in &b.steps {
            let made = match s {
                Step::Compute { makes, .. } => makes[0].0,
                Step::Pad { makes, .. } | Step::Repeat { makes, .. } => *makes,
            };
            // the lines of the step before
            t.groups.resize(t.lines.len(), group);
            group = b.values[made].place.group;
            let (op, reads, makes) = match s {
                Step::Compute { op, reads, makes, .. } => (op, reads, makes),
                Step::Pad { from: v, makes } => {
                    let suffix = b.values[*makes].suffix.as_ref().map_or(String::new(), |s| s.to_string());
                    let mut x = from[v];
                    for p in paddings(plan, &b.values[*v].shape, &b.values[*makes].shape, &suffix) {
                        let makes = (named(&b.values[*v].name, Some(&p.suffix)), p.ty);
                        // the linker gives the name of the operand
                        let line = self.alone("pad", local(&b.values[*v].name), x, p.attrs, count(Series::Pad), makes)?;
                        x = Source::Line(t.lines.len(), 0);
                        t.lines.push(line);
                    }
                    from.insert(*makes, x);
                    continue;
                }
                Step::Repeat { function, makes, .. } => {
                    t.calls.push((t.lines.len(), *function));
                    from.insert(*makes, Source::Last(*function));
                    continue;
                }
            };
            let gathered = |v: ValueId| v == b.returned && !(b.gathered.is_empty() && b.trimmed.is_empty());
            let series = if op.mnemonic() == "matmul" { Series::Product } else { Series::Other };
            let line = t.lines.len();
            let made = makes.iter().map(|(v, partial)| {
                let value = &b.values[*v];
                let suffix = if !partial.is_empty() { Some("p") } else if gathered(*v) { Some("s") } else { None };
                (named_as(value, suffix), plan.shape_type(&Shape { partial: partial.clone(), ..value.shape.clone() }))
            });
            t.lines.push(Line { binary: self.levels.leaf.clone(), id: count(series), op: op.clone(), reads: reads.iter().map(|v| from[v]).collect(), makes: made.collect() });
            for (k, (v, partial)) in makes.iter().enumerate() {
                from.insert(*v, Source::Line(line, k));
                let value = &b.values[*v];
                let mut shape = Shape { partial: partial.clone(), ..value.shape.clone() };
                let order = self.ir.links.reduction(plan, partial)?;
                let mut between = 0;
                for (i, (l, stages)) in order.iter().enumerate() {
                    let level = plan.levels[*l].name.clone();
                    let mut groups: Vec<(Option<&Name>, ReduceGroup)> = stages.iter().map(|s| (Some(&s.link), ReduceGroup::Stage { level: level.clone(), sets: s.groups.clone() })).collect();
                    if groups.is_empty() {
                        groups.push((None, ReduceGroup::Level(level)));
                    }
                    let steps = groups.len();
                    let mut first = 0;
                    for (n, (link, group)) in groups.into_iter().enumerate() {
                        let id = count(Series::Reduce);
                        if n == 0 {
                            first = id.1;
                        }
                        let name = if n + 1 < steps {
                            between += 1;
                            named_as(value, Some(&format!("p{between}")))
                        } else {
                            shape.partial.retain(|d| plan.digits[*d].level != *l);
                            named_as(value, if i + 1 < order.len() { Some(format!("c{first}")) } else { gathered(*v).then(|| "s".to_string()) }.as_deref())
                        };
                        let Source::Line(at, k) = from[v] else { unreachable!("a line has just made it") };
                        let x = t.lines[at].makes[k].0.clone();
                        let l = self.exchange("all_reduce", x, from[v], vec![Attr::Group(group), Attr::ReduceOp(ReduceOp::Sum)], link, id, (name, plan.shape_type(&shape)))?;
                        from.insert(*v, Source::Line(t.lines.len(), 0));
                        t.lines.push(l);
                    }
                }
            }
        }
        t.groups.resize(t.lines.len(), group);
        // whoever reads the returned value too does not wait until it is whole
        t.from = from.clone();
        // the value that is returned has to be whole
        let value = &b.values[b.returned];
        let mut shape = value.shape.clone();
        // the linker gives the name of what is not made here
        let made = |t: &Template, s: Source| if let Source::Line(l, k) = s { t.lines[l].makes[k].0.clone() } else { local(&value.name) };
        for (k, (level, a)) in b.gathered.iter().enumerate() {
            let mut devices = 1;
            for x in shape.axes.iter_mut().filter(|x| x.axis == *a) {
                let here = |d: &DigitId| plan.digits[*d].level == *level;
                devices = x.digits.iter().filter(|d| here(d)).map(|d| plan.digits[*d].count).product();
                x.digits.retain(|d| !here(d));
            }
            let level = plan.levels[*level].name.clone();
            let x = made(&t, from[&b.returned]);
            let id = count(Series::Gather);
            let name = if k + 1 == b.gathered.len() && b.trimmed.is_empty() { local(&value.name) } else { named(&value.name, Some(&format!("g{}", id.1))) };
            let attrs = vec![Attr::Group(ReduceGroup::Level(level)), Attr::Axis(plan.axes[*a].name.clone()), Attr::Order((0..devices).collect())];
            let l = self.exchange("all_gather", x, from[&b.returned], attrs, None, id, (name, plan.shape_type(&shape)))?;
            from.insert(b.returned, Source::Line(t.lines.len(), 0));
            t.lines.push(l);
        }
        for (k, a) in b.trimmed.iter().enumerate() {
            shape.axes.iter_mut().filter(|x| x.axis == *a).for_each(|x| x.padded = None);
            let name = if k + 1 == b.trimmed.len() { local(&value.name) } else { named(&value.name, Some(&format!("t{}", k + 1))) };
            let x = made(&t, from[&b.returned]);
            let l = self.alone("trim", x, from[&b.returned], vec![Attr::Axis(plan.axes[*a].name.clone())], count(Series::Trim), (name, plan.shape_type(&shape)))?;
            from.insert(b.returned, Source::Line(t.lines.len(), 0));
            t.lines.push(l);
        }
        t.groups.resize(t.lines.len(), b.values[b.returned].place.group);
        t.returned = from[&b.returned];
        Ok(t)
    }

    /// A line that every device does alone, and that names its operand without axes.
    fn alone(&self, name: &str, x: ValueName, from: Source, attrs: Vec<Attr>, id: (Series, usize), makes: (ValueName, Type)) -> Result<Line, String> {
        let op = bare(&self.cx.instructions, name, x, attrs)?;
        Ok(Line { binary: self.levels.leaf.clone(), id, op, reads: vec![from], makes: vec![makes] })
    }

    /// A line for communication. The instruction says which links can execute it; `link` is one of them, if there is a choice.
    #[allow(clippy::too_many_arguments)]
    fn exchange(&self, name: &str, x: ValueName, from: Source, attrs: Vec<Attr>, link: Option<&Name>, id: (Series, usize), makes: (ValueName, Type)) -> Result<Line, String> {
        let op = bare(&self.cx.instructions, name, x, attrs)?;
        let binary = match op.kind() {
            Kind::Collective(c) => c.binaries(&op, self.levels).into_iter().find(|b| link.is_none_or(|l| l.as_str() == b.as_str())).cloned(),
            _ => None,
        };
        let binary = binary.ok_or_else(|| format!("no link of the topology can execute {op}"))?;
        Ok(Line { binary, id, op, reads: vec![from], makes: vec![makes] })
    }
}

fn bare(known: &Instructions, name: &str, x: ValueName, attrs: Vec<Attr>) -> Result<Op, String> {
    let def = known.find(name).ok_or_else(|| format!("there is no instruction {name}"))?;
    Op::of(def, vec![Operand { value: x, axes: vec![] }], attrs)
}

/// One axis that gets padding.
struct Padding {
    attrs: Vec<Attr>,
    /// Of the name of the result.
    suffix: String,
    ty: Type,
}

/// What leads from a value to its padded copy, which has the name `<value>.<suffix>`: one instruction for each axis.
fn paddings(plan: &Plan, from: &Shape, to: &Shape, suffix: &str) -> Vec<Padding> {
    let steps = from.paddings(to);
    let last = steps.len();
    let one = |(k, (a, shape)): (usize, (AxisId, Shape))| {
        let ty = plan.shape_type(&shape);
        let sizes = ty.axes.iter().find(|x| x.name == plan.axes[a].name).map(|x| x.size);
        let Some(Size::Padded { actual, to, value }) = sizes else { unreachable!("the axis is padded now") };
        let attrs = vec![Attr::Axis(plan.axes[a].name.clone()), Attr::Resize { from: actual, to }, Attr::Number(value)];
        let between = if suffix == PADDED { format!("{suffix}{}", k + 1) } else { format!("{suffix}_{}", k + 1) };
        Padding { attrs, suffix: if k + 1 == last { suffix.to_string() } else { between }, ty }
    };
    steps.into_iter().enumerate().map(one).collect()
}

/// `W.pd` is the input W with the padding that the placement needs.
const PADDED: &str = "pd";

fn named(name: &Name, suffix: Option<&str>) -> ValueName {
    let suffix = suffix.map(|s| Name::new(s).expect("letters and digits"));
    ValueName { suffix: suffix.into_iter().collect(), ..local(name) }
}

/// A value on its way: `y.p` is a partial sum, `y.s` is gathered later, and `y.ss.p` is a partial sum of what `y` is computed from.
fn named_as(value: &crate::passes::divided::Value, suffix: Option<&str>) -> ValueName {
    let mut name = named(&value.name, suffix);
    name.suffix.splice(0..0, value.suffix.clone());
    name
}
