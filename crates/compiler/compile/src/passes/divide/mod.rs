//! The pass `divide`: from what every device has of the inputs to what it has of every value.
//!
//! The placement says how the inputs are divided. From there on only the instructions are asked, through
//! [`moonlet::verify::transfer`], the function that the verifier uses. No instruction is known here by what it computes, only
//! which one stands for a symbol of the logical file.

pub(super) mod blame;
mod compute;
mod layers;
mod padding;
mod result;
mod step;

use crate::mistake::Mistake;
use crate::pass::{Context, Pass};
use crate::passes::divided::{Body, Divided, Extent, Padded, Place, Shape, Step, Value};
use crate::passes::links::Links;
use crate::passes::settle::{settle, Origin};
use crate::placement::plan::{AxisInfo, Plan, ValueInfo};
use crate::table::{AxisId, FunctionId, Id, Table, ValueId};
use blame::lines;
use moonlet::Name;
use moonlet_logical::flat::{self, Flat, FlatFunction, Site};
use moonlet_logical::{Pos, Problem, MAX_PROBLEMS};
use result::result_names;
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
