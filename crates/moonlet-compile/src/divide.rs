//! The pass `divide`: from what every device has of the inputs to what it has of every value.
//!
//! The placement says how the inputs are divided. From there on only the instructions are asked, through
//! [`moonlet::verify::transfer`], the function that the verifier uses. No instruction is known here by what it computes, only
//! which one stands for a symbol of the logical file.

use crate::divided::*;
use crate::pass::{Context, Pass};
use crate::plan::*;
use crate::table::*;
use moonlet::verify::{transfer, Expected};
use moonlet::{Attr, Name, Op, Type};
use moonlet_logical::flat::{self, Compute, Flat, FlatFunction};
use moonlet_logical::{Pos, Problem, MAX_PROBLEMS};
use std::collections::{HashMap, HashSet};

/// See [`Divided`].
pub(crate) struct Divide;

impl Pass for Divide {
    type From = Flat;
    type To = Divided;

    fn name(&self) -> &str {
        "divide"
    }

    fn run(&self, cx: &Context, ir: Flat) -> Result<(Divided, Vec<Problem>), Vec<Problem>> {
        let (mut plan, warnings) = crate::bind(&cx.placement, &ir, &cx.topology)?;
        computed_axes(&mut plan, &ir).map_err(|p| vec![p])?;
        limits(&plan, cx).map_err(|p| vec![p])?;
        let mut d = Divider { cx, plan: &plan, flat: &ir, bodies: vec![], problems: vec![] };
        d.function(FunctionId::FIRST, None);
        if !d.problems.is_empty() {
            d.problems.truncate(MAX_PROBLEMS);
            return Err(d.problems);
        }
        // functions are looked at where they are called, which can be another order than that of the plan
        d.bodies.sort_by_key(|(f, _)| *f);
        let mut bodies = Table::new();
        d.bodies.into_iter().for_each(|(_, b)| {
            let _: FunctionId = bodies.add(b);
        });
        Ok((Divided { plan, bodies }, warnings))
    }
}

fn problem(message: String) -> Problem {
    Problem::error(Pos::NONE, message)
}

/// Adds the axes that no input has, but a computed value does. A placement cannot name them.
fn computed_axes(plan: &mut Plan, flat: &Flat) -> Result<(), Problem> {
    let sizes: HashMap<&str, usize> = flat.sizes.iter().map(|(a, n)| (a.as_str(), *n)).collect();
    let mut known: HashSet<Name> = plan.axes.iter().map(|a| a.name.clone()).collect();
    let reached = |f: &&FlatFunction| plan.functions.iter().any(|g| g.name == f.name);
    let outputs = flat.functions.iter().filter(reached).flat_map(|f| &f.steps).flat_map(|s| &s.outputs);
    for (a, size) in outputs.flat_map(|o| &o.axes) {
        let name = Name::new(a).ok_or_else(|| problem(format!("{a} cannot be the name of an axis in the IR")))?;
        if known.insert(name.clone()) {
            let _: AxisId = plan.axes.add(AxisInfo { name, size: size.or(sizes.get(a.as_str()).copied()), division: None });
        }
    }
    Ok(())
}

/// What the compiler cannot do yet.
fn limits(plan: &Plan, cx: &Context) -> Result<(), Problem> {
    let no = |what: String| Err(problem(format!("not supported yet: {what}")));
    if plan.levels.iter().len() != 1 {
        let all: Vec<String> = plan.levels.iter().map(|l| l.name.to_string()).collect();
        return no(format!("a topology with several levels ({}). Which level is reduced first is the next step of the compiler", all.join(", ")));
    }
    if !cx.topology.edges.is_empty() {
        return no("a topology with edge lines. A reduction may need several stages there, which is the next step of the compiler".to_string());
    }
    if let Some(l) = &plan.layers {
        return no(format!("dividing the layers of {}. It needs send between the devices", plan.axes[l.axis].name));
    }
    let own = plan.functions.iter().flat_map(|f| f.values.iter()).flat_map(|v| v.own.iter().map(|(a, d)| (*a, d)));
    let all = plan.axes.ids().filter_map(|a| Some((a, plan.axes[a].division.as_ref()?))).chain(own);
    if let Some((a, to)) = all.into_iter().find_map(|(a, d)| Some((a, d.padded?))) {
        let a = &plan.axes[a];
        return no(format!("padding. {} has {} entries, which would have to become {to}", a.name, a.size.unwrap_or_default()));
    }
    Ok(())
}

/// The value was made by a step with a mistake. Whatever depends on it is not looked at.
struct Reported;

type Res<T> = Result<T, Reported>;

struct Divider<'a> {
    cx: &'a Context,
    plan: &'a Plan,
    flat: &'a Flat,
    /// In the order in which they are done.
    bodies: Vec<(FunctionId, Body)>,
    problems: Vec<Problem>,
}

/// A function while its steps are looked at.
struct Work<'a> {
    function: &'a FlatFunction,
    body: Body,
    /// The names of the logical IR. `None` for values with a mistake.
    known: HashMap<&'a str, Option<ValueId>>,
    /// Results of a repeat with all layers.
    stacks: HashMap<&'a str, (ValueId, usize)>,
    /// How inputs are used: with all their entries, and one entry for each layer.
    whole: Vec<ValueId>,
    entries: Vec<ValueId>,
}

impl<'a> Divider<'a> {
    fn fail<T>(&mut self, message: String, help: &str) -> Res<T> {
        let p = problem(message);
        self.problems.push(if help.is_empty() { p } else { p.help(help) });
        Err(Reported)
    }

    /// Looks at a function, and gives what a device has of its result. `given` is what it has of the inputs, if the function
    /// is repeated.
    fn function(&mut self, id: FunctionId, given: Option<Vec<Shape>>) -> Option<Shape> {
        let info = &self.plan.functions[id];
        let f = self.flat.functions.iter().find(|f| f.name == info.name).expect("the plan has functions of this program");
        let body = Body { values: Table::new(), steps: vec![], returned: ValueId::new(0), gathered: vec![] };
        let mut w = Work { function: f, body, known: HashMap::new(), stacks: HashMap::new(), whole: vec![], entries: vec![] };
        for (k, (v, i)) in info.values.iter().zip(&f.inputs).enumerate() {
            let shape = given.as_ref().map_or_else(|| self.plan.input(v), |g| g[k].clone());
            let _ = self.add(&mut w, &i.value.name, shape);
        }
        for s in &f.steps {
            if self.problems.len() >= MAX_PROBLEMS {
                return None;
            }
            if self.step(&mut w, s, given.is_some()).is_err() {
                w.known.extend(s.outputs.iter().map(|o| (o.name.as_str(), None)));
            }
        }
        let shape = self.returned(&mut w, given.is_some()).ok()?;
        if let Some(v) = w.entries.iter().find(|v| w.whole.contains(v)) {
            let name = w.body.values[*v].name.clone();
            return self.fail(format!("not supported yet: {}: {name} is read by the layers one by one, and also as a whole", f.name), "").ok();
        }
        self.bodies.push((id, w.body));
        Some(shape)
    }

    fn add(&mut self, w: &mut Work<'a>, name: &'a str, shape: Shape) -> Res<ValueId> {
        let Some(n) = Name::new(name) else { return self.fail(format!("{name} cannot be the name of a value in the IR"), "") };
        let id = w.body.values.add(Value { name: n, shape });
        w.known.insert(name, Some(id));
        Ok(id)
    }

    /// A value that is read as a whole.
    fn read(&mut self, w: &mut Work<'a>, name: &str) -> Res<ValueId> {
        if w.stacks.contains_key(name) {
            return self.fail(format!("not supported yet: {}: the results of all layers of {name}. Only the last one can be read", w.function.name), "");
        }
        let id = w.known.get(name).copied().flatten().ok_or(Reported)?;
        w.whole.push(id);
        Ok(id)
    }

    fn returned(&mut self, w: &mut Work<'a>, repeated: bool) -> Res<Shape> {
        let f = w.function;
        let [name] = &f.returns[..] else {
            return self.fail(format!("not supported yet: {} returns {} values. The IR has one result", f.name, f.returns.len()), "");
        };
        let id = self.read(w, name)?;
        w.body.returned = id;
        let shape = w.body.values[id].shape.clone();
        if repeated {
            return Ok(shape);
        }
        let mut axes: Vec<AxisId> = shape.axes.iter().filter(|(_, d)| !d.is_empty()).map(|(a, _)| *a).collect();
        if !axes.is_empty() && id.index() < f.inputs.len() {
            return self.fail(format!("not supported yet: {} returns its input {name}, which is divided. The gathered value would need another name", f.name), "");
        }
        // any order gives the same values
        axes.sort_by(|a, b| self.plan.axes[*a].name.as_str().cmp(self.plan.axes[*b].name.as_str()));
        w.body.gathered = axes;
        Ok(shape)
    }

    fn step(&mut self, w: &mut Work<'a>, s: &'a flat::Step, repeated: bool) -> Res<()> {
        let no = |what: &str| format!("not supported yet: {}: {what}, in '{s}'", w.function.name);
        let axis = |a: &str| Attr::Axis(Name::new(a).expect("axes of the plan have good names"));
        let (name, reads, attrs): (&str, Vec<&str>, Vec<Attr>) = match &s.compute {
            Compute::Contract { left, right, over } => ("matmul", vec![left, right], vec![Attr::Axes(over.iter().filter_map(|a| Name::new(a)).collect())]),
            Compute::Mul(a, b) => ("mul", vec![a, b], vec![]),
            Compute::Add(a, b) => ("add", vec![a, b], vec![]),
            Compute::Lookup { table, axis: a, ids } => ("lookup", vec![table, ids], vec![axis(a)]),
            Compute::Rename { until: Some(_), .. } | Compute::Rename { same: Some(_), .. } => {
                return self.fail(no("a rename with a condition. The IR has no rule for what a device needs of it"), "");
            }
            Compute::Rename { input, from, to, .. } => {
                let (Some(from), Some(to)) = (Name::new(from), Name::new(to)) else { return self.fail(no("the name of an axis"), "") };
                ("rename", vec![input], vec![Attr::Renaming { from, to, range: None }])
            }
            Compute::Op { name, input, axis: a, new_axis } => {
                let new = new_axis.iter().filter_map(|(n, size)| Some(Attr::NewAxis { name: Name::new(n)?, size: *size }));
                (name, vec![input], a.iter().map(|a| axis(a)).chain(new).collect())
            }
            Compute::Update { .. } => return self.fail(no("writing entries of a table. The IR has no instruction for it"), ""),
            Compute::Entry { input, axis, index } => return self.entry(w, s, input, axis, *index),
            Compute::Repeat { .. } if repeated => return self.fail(no("layers inside of layers"), ""),
            Compute::Repeat { function, axis, first, args } => return self.repeat(w, s, function, axis, first, args),
        };
        let reads: Vec<Res<ValueId>> = reads.into_iter().map(|n| self.read(w, n)).collect();
        let reads: Vec<ValueId> = reads.into_iter().collect::<Res<_>>()?;
        self.compute(w, s, name, reads, attrs)
    }

    fn compute(&mut self, w: &mut Work<'a>, s: &'a flat::Step, name: &str, reads: Vec<ValueId>, attrs: Vec<Attr>) -> Res<()> {
        let at = |what: String| format!("{}: {what}, in '{s}'", w.function.name);
        let Some(def) = self.cx.instructions.find(name) else {
            return self.fail(at(format!("there is no instruction {name}")), "add its definition to the instructions of the compiler");
        };
        let shapes = cut(reads.iter().map(|v| w.body.values[*v].shape.clone()).collect());
        let operands = reads.iter().zip(&shapes).map(|(v, s)| self.plan.operand(&w.body.values[*v].name, s)).collect();
        let op = match Op::of(def, operands, attrs) {
            Ok(op) => op,
            Err(e) => return self.fail(at(e), ""),
        };
        let types: Vec<Type> = reads.iter().map(|v| self.plan.shape_type(&w.body.values[*v].shape)).collect();
        let mut done = transfer(&op, &types.iter().collect::<Vec<_>>());
        if !done.broken.is_empty() {
            let needs = done.broken.iter().map(|r| r.detail.as_str()).collect::<Vec<_>>().join("; ");
            let whole = op.named_attrs().any(|(k, _)| op.axes(k).is_ok_and(|all| all.iter().any(|a| types.iter().any(|t| t.axes.iter().any(|x| x.name == *a && !x.split.is_empty())))));
            let help = if whole { "divide another axis. The compiler does not gather in the middle of a program, because the placement does not ask for it" } else { "" };
            return self.fail(at(format!("the placement does not fit {name}: {needs}")), help);
        }
        let results = match done.expected.take() {
            Some(Expected::Exact(first)) => [first].into_iter().chain(done.more),
            Some(Expected::Outside(what)) => return self.fail(at(format!("not supported yet: {what}, for which the IR has no rule")), ""),
            _ => return self.fail(at(format!("not supported yet: {name} does not say what its result is")), ""),
        };
        let results: Vec<_> = results.map(|s| self.plan.shape_of(&s)).collect();
        if results.len() != s.outputs.len() {
            return self.fail(at(format!("{name} has {} results", results.len())), "");
        }
        let mut makes = vec![];
        for (o, shape) in s.outputs.iter().zip(results) {
            let names = |s: &Shape| s.axes.iter().map(|(a, _)| self.plan.axes[*a].name.to_string()).collect::<Vec<_>>();
            let shape = shape.filter(|s| names(s).iter().eq(o.axes.iter().map(|(a, _)| a)));
            let Some(mut shape) = shape else {
                return self.fail(at(format!("{name} gives another shape than {o}")), "");
            };
            // a partial sum is added up where it is made
            let partial = std::mem::take(&mut shape.partial);
            makes.push((self.add(w, &o.name, shape)?, partial));
        }
        w.body.steps.push(Step::Compute { op, reads, makes });
        Ok(())
    }

    /// One entry: only of the results of layers, and only the last one.
    fn entry(&mut self, w: &mut Work<'a>, s: &'a flat::Step, input: &str, axis: &str, index: usize) -> Res<()> {
        match w.stacks.get(input) {
            Some((v, layers)) if index + 1 == *layers => {
                w.known.insert(&s.outputs[0].name, Some(*v));
                // the value has one name in the IR: the one that is read
                w.body.values[*v].name = Name::new(&s.outputs[0].name).ok_or(Reported)?;
                Ok(())
            }
            None if w.known.get(input) == Some(&None) => Err(Reported),
            _ => self.fail(format!("not supported yet: {}: one entry of {axis}, in '{s}'", w.function.name), "the last layer of a repeat is possible"),
        }
    }

    fn repeat(&mut self, w: &mut Work<'a>, s: &'a flat::Step, function: &str, axis: &str, first: &str, args: &[String]) -> Res<()> {
        let id = self.plan.functions.ids().find(|f| self.plan.functions[*f].name == function).expect("the plan has every repeated function");
        let layer = self.plan.axes.ids().find(|a| self.plan.axes[*a].name.as_str() == axis);
        let Some((layer, layers)) = layer.and_then(|a| Some((a, self.plan.axes[a].size?))) else {
            return self.fail(format!("{}: the number of layers of {axis} is not known, in '{s}'", w.function.name), "");
        };
        let first = self.read(w, first)?;
        let mut given = vec![w.body.values[first].shape.clone()];
        let mut others = vec![];
        for a in args {
            let known = w.known.get(a.as_str()).copied().flatten().ok_or(Reported)?;
            let mut shape = w.body.values[known].shape.clone();
            if shape.axes.iter().any(|(x, _)| *x == layer) {
                if known.index() >= w.function.inputs.len() {
                    return self.fail(format!("not supported yet: {}: the layers read entries of {a}, which is computed, in '{s}'", w.function.name), "");
                }
                shape.axes.retain(|(x, _)| *x != layer);
                w.entries.push(known);
                others.push(Argument::Entry(known));
            } else {
                others.push(Argument::Shared(self.read(w, a)?));
            }
            given.push(shape);
        }
        let before = given[0].clone();
        let after = self.function(id, Some(given)).ok_or(Reported)?;
        if after != before {
            let (x, y) = (self.plan.shape_type(&before), self.plan.shape_type(&after));
            let message = format!("the layers of {function} have to give what they get, because each reads the result of the one before. They get {x} and give {y}");
            return self.fail(message, "");
        }
        let makes = self.add(w, &s.outputs[0].name, after)?;
        w.stacks.insert(&s.outputs[0].name, (makes, layers));
        w.body.steps.push(Step::Repeat { function: id, axis: layer, layers, first, others, makes });
        Ok(())
    }
}

/// If one operand has a piece of an axis and another one all of it, only the same piece of the other one is read.
fn cut(mut all: Vec<Shape>) -> Vec<Shape> {
    let divided: Vec<(AxisId, Vec<DigitId>)> = all.iter().flat_map(|s| &s.axes).filter(|(_, d)| !d.is_empty()).cloned().collect();
    for (a, d) in all.iter_mut().flat_map(|s| &mut s.axes).filter(|(_, d)| d.is_empty()) {
        if let Some((_, how)) = divided.iter().find(|(x, _)| x == a) {
            *d = how.clone();
        }
    }
    all
}

impl Plan {
    /// What the placement says about an input.
    fn input(&self, v: &ValueInfo) -> Shape {
        let axes = v.axes.iter().map(|a| (*a, self.division(v, *a)).to_owned()).map(|(a, d)| (a, d.map_or(vec![], |d| d.digits.clone())));
        Shape { axes: axes.collect(), partial: vec![] }
    }
}

