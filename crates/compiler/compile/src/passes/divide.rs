//! The pass `divide`: from what every device has of the inputs to what it has of every value.
//!
//! The placement says how the inputs are divided. From there on only the instructions are asked, through
//! [`moonlet::verify::transfer`], the function that the verifier uses. No instruction is known here by what it computes, only
//! which one stands for a symbol of the logical file.

use crate::passes::divided::*;
use crate::passes::groups::{settle, Origin};
use crate::passes::links::Links;
use crate::mistake::Mistake;
use crate::pass::{Context, Pass};
use crate::placement::plan::*;
use crate::table::*;
use moonlet::ops::{Fate, InParts, Kind};
use moonlet::verify::{transfer, Expected, Remark, Transfer};
use moonlet::{Attr, Decimal, Name, Op, Placement, Size, Type};
use moonlet_logical::flat::{self, Compute, Flat, FlatFunction, Site};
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

    fn run(&self, cx: &Context, ir: Flat) -> Result<(Divided, Vec<Problem>), Vec<Mistake>> {
        crate::check_sizes(&cx.placement, &ir)?;
        let (mut plan, warnings) = crate::bind(&cx.placement, &ir, &cx.topology).map_err(|all| all.into_iter().map(Mistake::from).collect::<Vec<_>>())?;
        computed_axes(&mut plan, &ir)?;
        limits(&plan, cx)?;
        let links = Links::of(&cx.topology, &plan).map_err(|e| vec![problem(e.to_string())])?;
        let mut d = Divider { cx, plan: &plan, links: &links, flat: &ir, bodies: vec![], problems: vec![] };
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
        Ok((Divided { plan, links, bodies }, warnings))
    }
}

/// One that no line is the reason of.
fn problem(message: String) -> Mistake {
    Problem::error(Pos::NONE, message).into()
}

/// What the rules say if one device has all of every operand.
fn undivided(op: &Op, types: &[Type]) -> Transfer {
    let (mut op, mut types) = (op.clone(), types.to_vec());
    op.operands_mut().iter_mut().flat_map(|x| &mut x.axes).for_each(|a| a.split.clear());
    for t in &mut types {
        (t.placement, t.owner) = (Placement::Full, vec![]);
        for a in &mut t.axes {
            a.split.clear();
            a.size = match a.size {
                Size::Padded { actual, .. } => Size::Exact(actual),
                Size::PaddedUpTo { max, .. } => Size::UpTo(max),
                other => other,
            };
        }
    }
    transfer(&op, &types.iter().collect::<Vec<_>>())
}

/// Adds the axes that no input has, but a computed value does. A placement cannot name them.
fn computed_axes(plan: &mut Plan, flat: &Flat) -> Result<(), Vec<Mistake>> {
    let sizes: HashMap<&str, usize> = flat.sizes.iter().map(|(a, n)| (a.as_str(), *n)).collect();
    let mut known: HashSet<Name> = plan.axes.iter().map(|a| a.name.clone()).collect();
    let reached = |f: &&FlatFunction| plan.functions.iter().any(|g| g.name == f.name);
    let outputs = flat.functions.iter().filter(reached).flat_map(|f| &f.steps).flat_map(|s| s.outputs.iter().map(move |o| (o, &s.site)));
    for ((a, size), site) in outputs.flat_map(|(o, site)| o.axes.iter().map(move |a| (a, site))) {
        let name = Name::new(a).ok_or_else(|| vec![Mistake::at(site, format!("{a} cannot be the name of an axis in the IR"))])?;
        if known.insert(name.clone()) {
            let bound = flat.bounds.iter().find(|(x, _)| x == a).map(|(_, n)| *n);
            let _: AxisId = plan.axes.add(AxisInfo { name, size: size.or(sizes.get(a.as_str()).copied()).or(bound), bounded: bound.is_some(), division: None });
        }
    }
    Ok(())
}

/// What the compiler cannot do yet.
fn limits(plan: &Plan, cx: &Context) -> Result<(), Vec<Mistake>> {
    let no = |what: String| Err(vec![problem(format!("not supported yet: {what}"))]);
    // the pieces are counted with the same number of devices in every group, also if this level divides nothing
    let differs = |o: &&moonlet::topology::OverrideLine| plan.levels.iter().any(|l| l.name == o.sub && l.count != o.count);
    if let Some(o) = cx.topology.overrides.iter().find(differs) {
        return no(format!("a topology where not every {} has the same number of {}. {}[{}] has {}", o.name, o.sub, o.name, o.index, o.count));
    }
    Ok(())
}

/// The lines of the placement that divide these axes.
pub(crate) fn lines(placement: &crate::Placement, plan: &Plan, axes: &[Extent]) -> Vec<Pos> {
    let name = |a: AxisId| plan.axes[a].name.as_str();
    let of = |x: &Extent| {
        let own = placement.divides(name(x.axis));
        // a computed value can have an axis that inputs have too, but divided as the axis that it was made from
        let values = || plan.functions[FunctionId::FIRST].values.iter();
        let same = |d: &Division| d.digits == x.digits;
        let as_said = plan.axes[x.axis].division.as_ref().is_some_and(same) || values().any(|v| v.own.iter().any(|(a, d)| *a == x.axis && same(d)));
        let made = plan.axes[x.axis].division.is_some() || values().any(|v| v.own.iter().any(|(a, _)| *a == x.axis));
        if !own.is_empty() && (as_said || !made) {
            return own;
        }
        // a rename gave it another name, but it is still divided over the same devices
        let all = plan.axes.ids().filter_map(|a| Some((a, plan.axes[a].division.as_ref()?)));
        let some = plan.functions[FunctionId::FIRST].values.iter().flat_map(|v| v.own.iter().map(|(a, d)| (*a, d)));
        let all: Vec<_> = all.chain(some).collect();
        let by = |fits: &dyn Fn(&Division) -> bool| -> Vec<Pos> { all.iter().filter(|(_, d)| fits(d)).flat_map(|(a, _)| placement.divides(name(*a))).collect() };
        let same = by(&|d| d.digits == x.digits);
        // it is a part of an axis that was taken apart, or several were put together
        if same.is_empty() { by(&|d| d.digits.iter().any(|d| x.digits.contains(d))) } else { same }
    };
    axes.iter().flat_map(of).collect()
}

/// The divided axes that are taken apart or put together.
fn regrouped(plan: &Plan, attrs: &[Attr], made: &[Shape]) -> Vec<Extent> {
    let old = match attrs {
        [Attr::Unflatten { from, .. }] => std::slice::from_ref(from),
        [Attr::Flatten { from, .. }] => from,
        _ => return vec![],
    };
    made.iter().flat_map(|s| &s.axes).filter(|x| !x.digits.is_empty() && old.contains(&plan.axes[x.axis].name)).cloned().collect()
}

impl Layers {
    /// Their axis, as one of a value.
    pub(crate) fn extent(&self) -> Extent {
        Extent { axis: self.axis, digits: self.digits.clone(), padded: None }
    }
}

/// The value was made by a step with a mistake. Whatever depends on it is not looked at.
struct Reported;

type Res<T> = Result<T, Reported>;

struct Divider<'a> {
    cx: &'a Context,
    plan: &'a Plan,
    links: &'a Links,
    flat: &'a Flat,
    /// In the order in which they are done.
    bodies: Vec<(FunctionId, Body)>,
    problems: Vec<Mistake>,
}

/// A function while its steps are looked at.
struct Work<'a> {
    function: &'a FlatFunction,
    /// Of the step that is looked at, or of the `return`.
    site: &'a Site,
    body: Body,
    /// The names of the logical IR. `None` for values with a mistake.
    known: HashMap<&'a str, Option<ValueId>>,
    /// Results of a repeat with all layers.
    stacks: HashMap<&'a str, (ValueId, usize)>,
    /// How inputs are used: with all their entries, and one entry for each layer.
    whole: Vec<(ValueId, &'a Site)>,
    entries: Vec<ValueId>,
    /// Values that have another name in the IR than in the flat program. See [`result_names`].
    renamed: HashMap<&'a str, Name>,
    /// Copies with padding that were made already.
    copies: Vec<(ValueId, ValueId)>,
    /// For every step of the body.
    origins: Vec<Origin<'a>>,
}

impl Work<'_> {
    /// The name in the IR of a value of the flat program.
    fn name(&self, name: &str) -> Option<Name> {
        self.renamed.get(name).cloned().or_else(|| Name::new(name))
    }
}

/// What is known of the cells that padding adds, from what the logical language says that a computation does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Meaning {
    /// 0 if one of the factors is 0.
    Product,
    /// 0 if both are 0.
    Sum,
    /// The cells of the first operand, in another place.
    Moved,
    /// An instruction can write anything there.
    Any,
}

impl<'a> Divider<'a> {
    fn fail<T>(&mut self, site: &Site, message: String, help: &str) -> Res<T> {
        self.fail_divided(site, message, help, &[])
    }

    /// `axes`: it would be possible if these were not divided, or in another way.
    fn fail_divided<T>(&mut self, site: &Site, message: String, help: &str, axes: &[Extent]) -> Res<T> {
        let m = Mistake::at(site, message);
        let m = if help.is_empty() { m } else { m.help(help) };
        self.problems.push(Mistake { divided: lines(&self.cx.placement, self.plan, axes), ..m });
        Err(Reported)
    }

    /// Looks at a function, and gives what a device has of its result. `given` is what it has of the inputs, if the function
    /// is repeated.
    fn function(&mut self, id: FunctionId, given: Option<Vec<Shape>>) -> Option<Shape> {
        let info = &self.plan.functions[id];
        let f = self.flat.functions.iter().find(|f| f.name == info.name).expect("the plan has functions of this program");
        let body = Body { values: Table::new(), steps: vec![], sites: vec![], end: f.site.clone(), returned: ValueId::new(0), gathered: vec![], trimmed: vec![], sends: vec![] };
        let mut w = Work { function: f, site: &f.site, body, known: HashMap::new(), stacks: HashMap::new(), whole: vec![], entries: vec![], renamed: if given.is_none() { result_names(f) } else { HashMap::new() }, copies: vec![], origins: vec![] };
        for (k, (v, i)) in info.values.iter().zip(&f.inputs).enumerate() {
            let shape = given.as_ref().map_or_else(|| self.plan.input(v), |g| g[k].clone());
            let _ = self.add(&mut w, &i.value.name, shape);
        }
        if given.is_none() {
            let _ = self.whole_groups(&w, 0);
        }
        for s in &f.steps {
            if self.problems.len() >= MAX_PROBLEMS {
                return None;
            }
            w.site = &s.site;
            let made = w.body.values.ids().count();
            let done = self.step(&mut w, s, given.is_some()).and_then(|()| self.whole_groups(&w, made));
            if done.is_err() {
                w.known.extend(s.outputs.iter().map(|o| (o.name.as_str(), None)));
            }
            // padding that a step needs comes before it, and others can read it too
            let layer = self.layer(s);
            while w.origins.len() < w.body.steps.len() {
                let own = !matches!(w.body.steps[w.origins.len()], Step::Pad { .. });
                w.body.sites.push(s.site.clone());
                w.origins.push(Origin { step: s, layer: layer.filter(|_| own) });
            }
        }
        w.site = &f.site;
        let shape = self.returned(&mut w, given.is_some()).ok()?;
        if let Some((v, site)) = w.whole.iter().find(|(v, _)| w.entries.contains(v)) {
            let name = w.body.values[*v].name.clone();
            return self.fail(site, format!("not supported yet: {}: {name} is read by the layers one by one, and also as a whole", f.name), "").ok();
        }
        // a step with a mistake is missing, so nothing can be said about who reads what
        if given.is_none() && self.problems.is_empty() {
            self.problems.extend(settle(&self.cx.placement, self.plan, self.links, info, &mut w.body, &w.origins));
        }
        self.bodies.push((id, w.body));
        Some(shape)
    }

    /// Cells that share a scale have to stay together on one device. Looks at the values from number `from` on.
    fn whole_groups(&mut self, w: &Work<'a>, from: usize) -> Res<()> {
        for v in w.body.values.iter().skip(from) {
            let Some(along) = &v.shape.elem.along else { continue };
            let Some(x) = v.shape.axes.iter().find(|x| self.plan.axes[x.axis].name == *along) else { continue };
            let pieces: usize = x.digits.iter().map(|d| self.plan.digits[*d].count).product();
            let (block, name) = (v.shape.elem.dtype.block(), v.shape.elem.dtype.name());
            let Some(size) = x.padded.map(|p| p.to).or(self.plan.axes[x.axis].size) else { continue };
            if !(size / pieces).is_multiple_of(block) {
                let message = format!("{}: {block} neighbouring cells of {name} share a scale, but {pieces} pieces of {along} in {} have {} each", w.function.name, v.name, size / pieces);
                return self.fail_divided(w.site, message, &format!("divide {along} into fewer pieces, or divide another axis"), std::slice::from_ref(x));
            }
        }
        Ok(())
    }

    /// The layer that a step was written out for, if the layers of this axis are divided.
    fn layer(&self, s: &flat::Step) -> Option<usize> {
        let axis = &self.plan.axes[self.plan.layers.as_ref()?.axis].name;
        s.layers.iter().find(|(a, _)| a == axis.as_str()).map(|(_, l)| *l)
    }

    fn add(&mut self, w: &mut Work<'a>, name: &'a str, shape: Shape) -> Res<ValueId> {
        let Some(n) = w.name(name) else { return self.fail(w.site, format!("{name} cannot be the name of a value in the IR"), "") };
        let id = w.body.values.add(Value { name: n, suffix: None, shape, place: Place::default() });
        w.known.insert(name, Some(id));
        Ok(id)
    }

    /// A value that is read as a whole.
    fn read(&mut self, w: &mut Work<'a>, name: &str) -> Res<ValueId> {
        if w.stacks.contains_key(name) {
            return self.fail(w.site, format!("not supported yet: {}: the results of all layers of {name}. Only the last one can be read", w.function.name), "");
        }
        let id = w.known.get(name).copied().flatten().ok_or(Reported)?;
        if let Some(l) = self.plan.layers.as_ref().filter(|l| w.body.values[id].shape.axis(l.axis).is_some()) {
            let message = format!("not supported yet: {}: {name} is read as a whole, but the layers of {} are divided", w.function.name, self.plan.axes[l.axis].name);
            return self.fail_divided(w.site, message, "only a repeat can read it, one entry for each layer", &[l.extent()]);
        }
        w.whole.push((id, w.site));
        Ok(id)
    }

    fn returned(&mut self, w: &mut Work<'a>, repeated: bool) -> Res<Shape> {
        let f = w.function;
        let [name] = &f.returns[..] else {
            return self.fail(w.site, format!("not supported yet: {} returns {} values. The IR has one result", f.name, f.returns.len()), "");
        };
        let id = self.read(w, name)?;
        w.body.returned = id;
        let shape = w.body.values[id].shape.clone();
        if repeated {
            return Ok(shape);
        }
        let axes: Vec<(AxisId, Vec<DigitId>)> = shape.axes.iter().filter(|x| !x.digits.is_empty()).map(|x| (x.axis, x.digits.clone())).collect();
        let source = self.source(w, id);
        if !axes.is_empty() && source.index() < f.inputs.len() {
            let name = &w.body.values[source].name;
            return self.fail(w.site, format!("not supported yet: {} returns its input {name}, which is divided. The gathered value would need another name", f.name), "");
        }
        w.body.gathered = match self.links.gathering(self.plan, &axes) {
            Ok(all) => all,
            Err(why) => return self.fail(w.site, why.to_string(), ""),
        };
        let mut padded: Vec<AxisId> = shape.axes.iter().filter(|x| x.padded.is_some()).map(|x| x.axis).collect();
        // any order gives the same values
        padded.sort_by(|a, b| self.plan.axes[*a].name.as_str().cmp(self.plan.axes[*b].name.as_str()));
        w.body.trimmed = padded;
        Ok(shape)
    }

    /// The value that this one is: layers can give back what they get.
    fn source(&self, w: &Work<'a>, mut v: ValueId) -> ValueId {
        while let Some((function, first, others)) = w.body.steps.iter().find_map(|s| match s {
            Step::Repeat { function, first, others, makes, .. } if *makes == v => Some((function, first, others)),
            _ => None,
        }) {
            let body = &self.bodies.iter().find(|(f, _)| f == function).expect("a repeat looks at its function first").1;
            v = match body.returned.index() {
                0 => *first,
                k if k <= others.len() => match others[k - 1] {
                    Argument::Shared(v) | Argument::Entry(v) => v,
                },
                _ => return v,
            };
        }
        v
    }

    fn step(&mut self, w: &mut Work<'a>, s: &'a flat::Step, repeated: bool) -> Res<()> {
        let no = |what: &str| format!("not supported yet: {}: {what}, in '{s}'", w.function.name);
        if repeated && self.layer(s).is_some() {
            return self.fail(w.site, no("divided layers inside of other layers"), "");
        }
        let axis_of = |a: &str| Attr::Axis(Name::new(a).expect("axes of the plan have good names"));
        let meaning = match &s.compute {
            Compute::Contract { .. } | Compute::Mul(..) => Meaning::Product,
            Compute::Add(..) => Meaning::Sum,
            Compute::Convert { .. } | Compute::Rename { .. } | Compute::Unflatten { .. } | Compute::Flatten { .. } | Compute::Lookup { .. } => Meaning::Moved,
            _ => Meaning::Any,
        };
        let (name, reads, attrs): (&str, Vec<&str>, Vec<Attr>) = match &s.compute {
            Compute::Contract { left, right, over } => ("matmul", vec![left, right], vec![Attr::Axes(over.iter().filter_map(|a| Name::new(a)).collect())]),
            Compute::Mul(a, b) => ("mul", vec![a, b], vec![]),
            Compute::Add(a, b) => ("add", vec![a, b], vec![]),
            Compute::Lookup { table, axis: a, ids } => ("lookup", vec![table, ids], vec![axis_of(a)]),
            Compute::Rename { until: Some(_), .. } | Compute::Rename { same: Some(_), .. } => {
                return self.fail(w.site, no("a rename with a condition. The IR has no rule for what a device needs of it"), "");
            }
            Compute::Convert { input, .. } => ("convert", vec![input], vec![]),
            Compute::Rename { input, from, to, .. } => {
                let (Some(from), Some(to)) = (Name::new(from), Name::new(to)) else { return self.fail(w.site, no("the name of an axis"), "") };
                ("rename", vec![input], vec![Attr::Renaming { from, to, range: None }])
            }
            Compute::Unflatten { input, from, to } => {
                let sizes: Option<Vec<_>> = to.iter().map(|(a, n)| Some((Name::new(a)?, (*n)?))).collect();
                let (Some(from), Some(to)) = (Name::new(from), sizes) else { return self.fail(w.site, no("an axis whose size is not a number is taken apart"), "") };
                ("unflatten", vec![input], vec![Attr::Unflatten { from, to }])
            }
            Compute::Flatten { input, from, to } => {
                let all: Option<Vec<_>> = from.iter().map(|a| Name::new(a)).collect();
                let (Some(from), Some(to)) = (all, Name::new(to)) else { return self.fail(w.site, no("the name of an axis"), "") };
                ("flatten", vec![input], vec![Attr::Flatten { from, to }])
            }
            Compute::Op { name, input, axis: a, new_axis, decimal } => {
                let new = new_axis.iter().filter_map(|(n, size)| Some(Attr::NewAxis { name: Name::new(n)?, size: *size }));
                let decimal = decimal.iter().map(|(_, n)| Attr::Decimal(Decimal::new(n.get()).expect("both crates take the same numbers")));
                (name, vec![input], a.iter().map(|a| axis_of(a)).chain(new).chain(decimal).collect())
            }
            Compute::Update { .. } => return self.fail(w.site, no("writing entries of a table. The IR has no instruction for it"), ""),
            Compute::Entry { input, axis, index } => {
                if w.stacks.contains_key(input.as_str()) || w.known.get(input.as_str()) == Some(&None) {
                    return self.entry(w, s, input, axis, *index);
                }
                ("select", vec![input], vec![axis_of(axis), Attr::Number(*index as u64)])
            }
            Compute::Repeat { .. } if repeated => return self.fail(w.site, no("layers inside of layers"), ""),
            Compute::Repeat { function, axis, first, args } => return self.repeat(w, s, function, axis, first, args),
        };
        let reads: Vec<Res<ValueId>> = reads.into_iter().map(|n| self.read(w, n)).collect();
        let reads: Vec<ValueId> = reads.into_iter().collect::<Res<_>>()?;
        if let Compute::Convert { to, .. } = &s.compute && to.dtype.whole_scale() {
            let axes: Vec<Extent> = w.body.values[reads[0]].shape.axes.iter().filter(|x| !x.digits.is_empty()).cloned().collect();
            if !axes.is_empty() {
                let message = format!("{}: all cells of {to} share a scale, but every device has only a piece of the value and would choose its own, in '{s}'", w.function.name);
                return self.fail_divided(w.site, message, "divide another axis, or convert to another element type", &axes);
            }
        }
        self.compute(w, s, name, reads, attrs, meaning, None).map(|_| ())
    }

    /// Gives the first result. `sum`: it is not the result of the step, but a sum that this is computed from, with such a suffix.
    #[allow(clippy::too_many_arguments)]
    fn compute(&mut self, w: &mut Work<'a>, s: &'a flat::Step, name: &str, mut reads: Vec<ValueId>, attrs: Vec<Attr>, meaning: Meaning, sum: Option<(&str, &InParts)>) -> Res<ValueId> {
        let at = |what: String| format!("{}: {what}, in '{s}'", w.function.name);
        let Some(def) = self.cx.instructions.find(name) else {
            return self.fail(w.site, at(format!("there is no instruction {name}")), "add its definition to the instructions of the compiler");
        };
        let made: Vec<Shape> = pad(reads.iter().map(|v| w.body.values[*v].shape.clone()).collect());
        let operands = reads.iter().zip(cut(made.clone())).map(|(v, s)| {
            let value = &w.body.values[*v];
            // the linker gives the names; this one is for those who read the program at this point
            let sum = value.suffix.clone().filter(|_| !w.copies.iter().any(|(_, copy)| copy == v));
            let mut x = self.plan.operand(&value.name, &s);
            x.value.suffix.extend(sum);
            x
        }).collect();
        let parts = def.in_parts();
        let op = match Op::of(def, operands, attrs.clone()) {
            Ok(op) => op,
            Err(e) => return self.fail(w.site, at(e.to_string()), ""),
        };
        let types: Vec<Type> = made.iter().map(|s| self.plan.shape_type(s)).collect();
        let mut done = transfer(&op, &types.iter().collect::<Vec<_>>());
        if !done.broken.is_empty() {
            let divided = |a: &Name| types.iter().any(|t| t.axes.iter().any(|x| x.name == *a && !x.split.is_empty()));
            if let (Some(parts), [Attr::Axis(a), more @ ..], None) = (parts, &attrs[..], sum) && divided(a) {
                return self.in_parts(w, s, name, parts, reads, a.clone(), more);
            }
            let says = |all: &[Remark]| all.iter().map(|r| r.detail.as_str()).collect::<Vec<_>>().join("; ");
            let undivided = undivided(&op, &types).broken;
            if sum.is_none() && !undivided.is_empty() {
                return self.fail(w.site, at(format!("{name} is not possible, however it is divided: {}", says(&undivided))), "");
            }
            let needs = says(&done.broken);
            let attrs: Vec<&Name> = op.named_attrs().filter_map(|(k, _)| op.axes(k).ok()).flatten().collect();
            let any: Vec<Extent> = made.iter().flat_map(|s| &s.axes).filter(|x| !x.digits.is_empty()).cloned().collect();
            let whole: Vec<Extent> = any.iter().filter(|x| attrs.contains(&&self.plan.axes[x.axis].name)).cloned().collect();
            let moved = regrouped(self.plan, op.attrs(), &made);
            if !moved.is_empty() {
                let help = match op.attrs() {
                    [Attr::Unflatten { to, .. }] => {
                        let (first, n) = to.iter().find(|(_, n)| *n > 1).unwrap_or(&to[0]);
                        format!("use a number of parts that divides the {n} cells of {first}, or divide another axis")
                    }
                    [Attr::Flatten { from, .. }] => format!("divide {} instead, or use a number of parts that needs no padding", from[0]),
                    _ => String::new(),
                };
                return self.fail_divided(w.site, at(format!("the placement does not fit {name}: {needs}")), &help, &moved);
            }
            let help = if !whole.is_empty() { "divide another axis. The compiler does not gather in the middle of a program, because the placement does not ask for it" } else { "" };
            // without such an axis, the operands do not fit each other
            let axes = if whole.is_empty() { any } else { whole };
            return self.fail_divided(w.site, at(format!("the placement does not fit {name}: {needs}")), help, &axes);
        }
        let results = match done.expected.take() {
            Some(Expected::Exact(first)) => [first].into_iter().chain(done.more),
            Some(Expected::Regrouped { state, read, made: new }) => match state.regrouped(&read, &new, &|d| self.plan.count(d)) {
                Ok(first) => [first].into_iter().chain(done.more),
                Err(e) => {
                    let axes = regrouped(self.plan, &attrs, &made);
                    return self.fail_divided(w.site, at(format!("the placement does not fit {name}: {e}")), &e.help(), &axes);
                }
            },
            Some(Expected::Outside(what)) => return self.fail(w.site, at(format!("not supported yet: {what}, for which the IR has no rule")), ""),
            _ => return self.fail(w.site, at(format!("not supported yet: {name} does not say what its result is")), ""),
        };
        let said = |k: usize| &s.outputs.get(k).unwrap_or(&s.outputs[0]).elem;
        let results: Vec<_> = results.enumerate().map(|(k, x)| self.plan.shape_of(&x, said(k))).collect();
        if sum.is_none() && results.len() != s.outputs.len() {
            return self.fail(w.site, at(format!("{name} has {} results", results.len())), "");
        }
        if let Some((a, k)) = self.not_zero(&op, &made, meaning) {
            let axes: Vec<Extent> = made[k].axis(a).cloned().into_iter().collect();
            let (a, from) = (self.plan.axes[a].name.clone(), w.body.values[reads[k]].name.clone());
            let message = format!("{name} would add up the cells that padding adds to {a}, and nothing says that they are still 0 in {from}");
            return self.fail_divided(w.site, at(message), &self.without_padding(&a), &axes);
        }
        for (v, to) in reads.iter().zip(&made) {
            if let Some((x, least)) = self.too_long(&w.body.values[*v].shape, to) {
                let (a, padded) = (&self.plan.axes[x.axis].name, x.padded.map_or(0, |p| p.to));
                let message = format!("{name} needs {a} of {} with {padded} cells, as flatten made it of padded axes, but the IR pads only to {least}", w.body.values[*v].name);
                return self.fail_divided(w.site, at(message), &self.without_padding(a), &[x]);
            }
        }
        for (v, to) in reads.iter_mut().zip(&made) {
            *v = self.padded(w, *v, to);
        }
        if let Some((whole, parts)) = sum {
            let (Some(Some(mut shape)), Some(base)) = (results.into_iter().next(), w.name(&s.outputs[0].name)) else {
                return self.fail(w.site, at(format!("{name} does not give a sum that can be used")), "");
            };
            let partial = std::mem::take(&mut shape.partial);
            if let Err(why) = self.links.reduction(self.plan, &partial) {
                return self.fail(w.site, at(why.to_string()), "");
            }
            shape.axes.iter_mut().flat_map(|x| &mut x.padded).for_each(|p| p.zero = false);
            let made = w.body.values.add(Value { name: base, suffix: Name::new(parts.suffix), shape, place: Place::default() });
            w.body.steps.push(Step::Compute { op, reads, makes: vec![(made, partial)], part_of: Name::new(whole) });
            return Ok(made);
        }
        let mut makes = vec![];
        for (o, shape) in s.outputs.iter().zip(results) {
            let names = |s: &Shape| s.axes.iter().map(|x| self.plan.axes[x.axis].name.to_string()).collect::<Vec<_>>();
            let shape = shape.filter(|s| names(s).iter().eq(o.axes.iter().map(|(a, _)| a)) && s.elem == o.elem);
            let Some(mut shape) = shape else {
                return self.fail(w.site, at(format!("{name} gives another shape than {o}")), "");
            };
            for x in &mut shape.axes {
                let zero = self.zero(&op, &made, meaning, x.axis);
                x.padded.iter_mut().for_each(|p| p.zero = zero);
            }
            // a partial sum is added up where it is made
            let partial = std::mem::take(&mut shape.partial);
            if let Err(why) = self.links.reduction(self.plan, &partial) {
                return self.fail(w.site, at(why.to_string()), "");
            }
            makes.push((self.add(w, &o.name, shape)?, partial));
        }
        let first = makes[0].0;
        w.body.steps.push(Step::Compute { op, reads, makes, part_of: None });
        Ok(first)
    }

    /// How to divide without padding this axis.
    fn without_padding(&self, axis: &Name) -> String {
        if self.plan.axes.iter().any(|a| a.name == *axis && a.bounded) {
            return format!("divide another axis, or write a number in the dim line of {axis}: with an upper bound, a divided axis is always padded");
        }
        format!("divide {axis} into pieces of equal size, or divide another axis")
    }

    /// An instruction that needs all of `axis`, of which each device has a piece. The instruction says itself how that is done.
    /// `more` are its attributes after the axis.
    #[allow(clippy::too_many_arguments)]
    fn in_parts(&mut self, w: &mut Work<'a>, s: &'a flat::Step, name: &str, parts: InParts, reads: Vec<ValueId>, axis: Name, more: &[Attr]) -> Res<ValueId> {
        let info = self.plan.axes.iter().find(|a| a.name == axis).expect("an axis that is divided is in the plan");
        if info.bounded {
            let message = format!("not supported yet: {}: {name} in parts over {axis}, whose size is known only when the program starts, in '{s}'", w.function.name);
            let divided: Vec<Extent> = reads.iter().flat_map(|v| &w.body.values[*v].shape.axes).filter(|x| self.plan.axes[x.axis].name == axis).cloned().collect();
            return self.fail_divided(w.site, message, &format!("divide another axis, or write a number in the dim line of {axis}"), &divided);
        }
        let size = info.size.expect("only axes of known size are divided") as u64;
        let padded: Vec<Extent> = reads.iter().flat_map(|v| &w.body.values[*v].shape.axes).filter(|x| x.padded.is_some() && self.plan.axes[x.axis].name == axis).cloned().collect();
        if !padded.is_empty() && !parts.zeros {
            let message = format!("{}: {name} cannot be done in parts with the padding that {axis} gets, in '{s}'", w.function.name);
            return self.fail_divided(w.site, message, &self.without_padding(&axis), &padded);
        }
        let sum = self.compute(w, s, parts.sum, reads.clone(), vec![Attr::Axis(axis.clone())], Meaning::Any, Some((name, &parts)))?;
        let meaning = if parts.zeros { Meaning::Moved } else { Meaning::Any };
        let all = reads.into_iter().chain([sum]).collect();
        self.compute(w, s, parts.apply, all, [&[Attr::Axis(axis), Attr::Number(size)], more].concat(), meaning, None)
    }

    /// What becomes of an axis of an operand.
    fn fate(&self, op: &Op, operand: usize, axis: AxisId) -> Option<Fate> {
        if let Kind::Compute(c) = op.kind() { Some(c.fate(op, operand, &self.plan.axes[axis].name)) } else { None }
    }

    /// A padded axis that is summed away although its added cells may not be 0, and an operand in which that is so.
    fn not_zero(&self, op: &Op, made: &[Shape], meaning: Meaning) -> Option<(AxisId, usize)> {
        let summed = |k: usize, a: AxisId| self.fate(op, k, a) == Some(Fate::Summed);
        let padded = |k: usize| made[k].axes.iter().filter_map(move |x| Some((x.axis, k, x.padded?.zero)));
        let all: Vec<(AxisId, usize, bool)> = (0..made.len()).flat_map(padded).filter(|(a, k, _)| summed(*k, *a)).collect();
        let saved = |a: AxisId| meaning == Meaning::Product && all.iter().any(|(b, _, zero)| a == *b && *zero);
        all.iter().find(|(a, _, zero)| !zero && !saved(*a)).map(|(a, k, _)| (*a, *k))
    }

    /// Whether the cells that padding adds to an axis of the result are known to be 0.
    fn zero(&self, op: &Op, made: &[Shape], meaning: Meaning, axis: AxisId) -> bool {
        let name = &self.plan.axes[axis].name;
        let of = |k: usize| {
            // several axes can become one, and only one of them has padding
            let stays = made[k].axes.iter().filter(|x| matches!(self.fate(op, k, x.axis), Some(Fate::Stays(to)) if to == *name));
            let x = stays.max_by_key(|x| x.padded.is_some())?;
            Some(x.padded.is_some_and(|p| p.zero))
        };
        match meaning {
            Meaning::Product => (0..made.len()).any(|k| of(k) == Some(true)),
            Meaning::Sum => (0..made.len()).all(|k| of(k) == Some(true)),
            Meaning::Moved => of(0) == Some(true),
            Meaning::Any => false,
        }
    }

    /// An axis that would be padded from `now` to `to`, but to more cells than the smallest number that can be divided (L3), and that number.
    /// `flatten` can make such an axis: 4 heads of 2 cells over 3 devices are 6 heads with padding, so 12 cells and not 9.
    fn too_long(&self, now: &Shape, to: &Shape) -> Option<(Extent, usize)> {
        now.paddings(to).iter().find_map(|(a, _)| {
            let x = to.axis(*a)?;
            let pieces: usize = x.digits.iter().map(|d| self.plan.digits[*d].count).product();
            let least = self.plan.axes[*a].size?.next_multiple_of(pieces);
            (x.padded?.to != least).then(|| (x.clone(), least))
        })
    }

    /// The value with the padding of `to`: itself if it has that already.
    fn padded(&mut self, w: &mut Work<'a>, v: ValueId, to: &Shape) -> ValueId {
        if w.body.values[v].shape == *to {
            return v;
        }
        let copies: Vec<ValueId> = w.copies.iter().filter(|(x, _)| *x == v).map(|(_, y)| *y).collect();
        if let Some(y) = copies.iter().find(|y| w.body.values[**y].shape == *to) {
            return *y;
        }
        let suffix = Name::new(&format!("pad{}", copies.len() + 1));
        let makes = w.body.values.add(Value { name: w.body.values[v].name.clone(), suffix, shape: to.clone(), place: Place::default() });
        w.copies.push((v, makes));
        w.body.steps.push(Step::Pad { from: v, makes });
        makes
    }

    /// One entry of the results of layers: only the last one.
    fn entry(&mut self, w: &mut Work<'a>, s: &'a flat::Step, input: &str, axis: &str, index: usize) -> Res<()> {
        match w.stacks.get(input) {
            Some((v, layers)) if index + 1 == *layers => {
                let name = s.outputs[0].name.as_str();
                w.known.insert(name, Some(*v));
                // the value has one name in the IR: the one that is read, and that of the result before all others
                let result = w.function.returns.first().and_then(|r| w.renamed.get(r.as_str()));
                if result != Some(&w.body.values[*v].name) {
                    w.body.values[*v].name = w.name(name).ok_or(Reported)?;
                }
                Ok(())
            }
            None if w.known.get(input) == Some(&None) => Err(Reported),
            _ => self.fail(w.site, format!("not supported yet: {}: one entry of {axis}, in '{s}'", w.function.name), "the last layer of a repeat is possible"),
        }
    }

    fn repeat(&mut self, w: &mut Work<'a>, s: &'a flat::Step, function: &str, axis: &str, first: &str, args: &[String]) -> Res<()> {
        let id = self.plan.functions.ids().find(|f| self.plan.functions[*f].name == function).expect("the plan has every repeated function");
        let layer = self.plan.axes.ids().find(|a| self.plan.axes[*a].name.as_str() == axis);
        let Some((layer, layers)) = layer.and_then(|a| Some((a, self.plan.axes[a].size?))) else {
            return self.fail(w.site, format!("{}: the number of layers of {axis} is not known, in '{s}'", w.function.name), "");
        };
        let first = self.read(w, first)?;
        let mut given = vec![w.body.values[first].shape.clone()];
        let mut others = vec![];
        for a in args {
            let known = w.known.get(a.as_str()).copied().flatten().ok_or(Reported)?;
            let mut shape = w.body.values[known].shape.clone();
            if shape.axis(layer).is_some() {
                if known.index() >= w.function.inputs.len() {
                    return self.fail(w.site, format!("not supported yet: {}: the layers read entries of {a}, which is computed, in '{s}'", w.function.name), "");
                }
                shape.axes.retain(|x| x.axis != layer);
                w.entries.push(known);
                others.push(Argument::Entry(known));
            } else {
                others.push(Argument::Shared(self.read(w, a)?));
            }
            given.push(shape);
        }
        let done = self.bodies.len();
        let after = loop {
            let after = self.function(id, Some(given.clone())).ok_or(Reported)?;
            match after.common(&given[0]) {
                Some(both) if both == given[0] => break both,
                // less is known of the padding after a layer than before it, so the next one has to do with less
                Some(both) => {
                    given[0] = both;
                    self.bodies.truncate(done);
                }
                None => break after,
            }
        };
        let before = given[0].clone();
        if after != before {
            let (x, y) = (self.plan.shape_type(&before), self.plan.shape_type(&after));
            let message = format!("the layers of {function} have to give what they get, because each reads the result of the one before. They get {x} and give {y}");
            let axes: Vec<Extent> = before.axes.iter().chain(&after.axes).filter(|x| !x.digits.is_empty()).cloned().collect();
            return self.fail_divided(w.site, message, "", &axes);
        }
        let body = &self.bodies.iter().find(|(f, _)| *f == id).expect("it was looked at above").1;
        let uses = body.uses(args.len() + 1);
        if let Some(l) = self.plan.layers.as_ref().filter(|_| body.returned.index() <= args.len()) {
            return self.fail_divided(w.site, format!("not supported yet: the layers of {function} give back one of their inputs, so no layer computes the result"), "", &[l.extent()]);
        }
        let makes = self.add(w, &s.outputs[0].name, after)?;
        w.stacks.insert(&s.outputs[0].name, (makes, layers));
        w.body.steps.push(Step::Repeat { function: id, axis: layer, layers, first, others, uses, makes });
        Ok(())
    }
}

/// The result of the function that is placed has the name of the function, whatever the model calls it, so that it does
/// not depend on the placement. The names of inputs come from outside, so they stay: an input that is returned keeps its
/// own, and next to an input with the name of the function the result is `f_2`. Another value with that name takes the one
/// that the result had.
fn result_names(f: &FlatFunction) -> HashMap<&str, Name> {
    let input = |n: &str| f.inputs.iter().any(|i| i.value.name == n);
    let [returned] = &f.returns[..] else { return HashMap::new() };
    if input(returned) {
        return HashMap::new();
    }
    let mut result = f.name.clone();
    let mut k = 1;
    while input(&result) {
        k += 1;
        result = format!("{}_{k}", f.name);
    }
    let other = f.steps.iter().flat_map(|s| &s.outputs).find(|v| v.name == result && v.name != *returned);
    let mut names = HashMap::new();
    names.extend(other.and_then(|v| Some((v.name.as_str(), Name::new(returned)?))));
    names.extend(Name::new(&result).map(|n| (returned.as_str(), n)));
    names
}

/// If one operand has a piece of an axis and another one all of it, only the same piece of the other one is read.
fn cut(mut all: Vec<Shape>) -> Vec<Shape> {
    let divided: Vec<Extent> = all.iter().flat_map(|s| &s.axes).filter(|x| !x.digits.is_empty()).cloned().collect();
    for x in all.iter_mut().flat_map(|s| &mut s.axes).filter(|x| x.digits.is_empty()) {
        if let Some(how) = divided.iter().find(|y| y.axis == x.axis) {
            x.digits = how.digits.clone();
        }
    }
    all
}

/// If the pieces have padding, the one that has all of the axis needs the same padding first.
fn pad(mut all: Vec<Shape>) -> Vec<Shape> {
    let padded: Vec<Extent> = all.iter().flat_map(|s| &s.axes).filter(|x| x.padded.is_some()).cloned().collect();
    for x in all.iter_mut().flat_map(|s| &mut s.axes).filter(|x| x.digits.is_empty() && x.padded.is_none()) {
        if let Some(how) = padded.iter().find(|y| y.axis == x.axis) {
            *x = Extent { padded: how.padded.map(|p| Padded { zero: true, ..p }), ..how.clone() };
        }
    }
    all
}

impl Plan {
    /// What the placement says about an input.
    fn input(&self, v: &ValueInfo) -> Shape {
        let axis = |a: &AxisId| match self.division(v, *a) {
            Some(d) => Extent { axis: *a, digits: d.digits.clone(), padded: d.padded.map(|to| Padded { to, zero: true }) },
            None => Extent { axis: *a, digits: vec![], padded: None },
        };
        Shape { axes: v.axes.iter().map(axis).collect(), partial: vec![], elem: v.elem.clone() }
    }
}

