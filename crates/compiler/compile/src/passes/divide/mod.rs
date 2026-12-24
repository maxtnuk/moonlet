//! The pass `divide`, logical IR → divided IR: from what every device has of the inputs to what it has of every value.
//!
//! # Example
//!
//! `chip: ffn` divides the weights of the program `mlp` (see [`crate::passes`]). Before:
//!
//! ```text
//! # mlp after flatten
//!   h = x ·[hidden] up
//!   mlp = h ·[ffn] down
//! ```
//!
//! After:
//!
//! ```text
//! # mlp after divide
//!   up : {hidden:6, ffn:16/chip} f32
//!       input: the placement divides ffn over chip
//! …
//!   h : {tok:8, ffn:16/chip} f32
//!       matmul x[tok, hidden], up[hidden, ffn/chip] contract=hidden
//!       ffn stays divided over chip, as in up
//!   mlp : {tok:8, hidden:6} f32 ^
//!       matmul h[tok, ffn/chip], down[ffn/chip, hidden] contract=ffn
//!       ffn is summed away but divided, so each device has a part of the sum (+chip): all_reduce over chip
//! ```
//!
//! # What is decided here
//!
//! - Which instruction a computation of the model is (`step`).
//! - What a device has of its results (`compute`). Only the rules of the instruction are asked, through [`moonlet::Op::transfer`],
//!   the method that the verifier uses. No instruction is known here by what it computes.
//! - Which operands need padding first (`padding`), and which have to be gathered (`gather`).
//! - What happens where a line of the placement changes a value (`change`).
//! - What is true of every layer of a repeat (`layers`).
//! - How the returned values become whole, and their names (`result`).
//! - The reason that is told if something is not possible (`refuse`), and a line that divides an axis that no input has (`hint`).
//!
//! # What is not decided here
//!
//! - How the inputs are divided, and what is computed from nothing (`position`): the placement says it, and [`crate::Placement::bind`] reads that.
//!   Only the numbers of cells that are moved follow these (`moved`).
//! - Which devices have a value of a layer: `locate`.
//! - The instructions for communication and padding, and the names in the file: `lower`.

mod change;
mod compute;
mod gather;
mod hint;
mod layers;
mod moved;
mod padding;
mod refuse;
mod result;
mod step;

use crate::divided::{Body, Divided, Place, Value, TOP};
use crate::error::{Mistake, Reported, Res};
use crate::pass::{Context, Outcome};
use crate::plan::links::Links;
use crate::plan::results::result_names;
use crate::plan::shape::{Extent, Shape};
use crate::plan::table::{AxisId, FunctionId, Table, ValueId};
use crate::plan::{AxisInfo, Plan, ValueInfo};
use moonlet::Name;
use moonlet_logical::flat::{Flat, FlatFunction, Site};
use moonlet_logical::{Pos, Problem, MAX_PROBLEMS};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// See [`Divided`].
pub(crate) fn run(cx: &Context, ir: Flat) -> Outcome<Divided> {
    cx.placement.check_sizes(&ir)?;
    match cx.placement.bind(&ir, &cx.topology) {
        Ok(bound) => divided(cx, ir, bound),
        Err(problems) => Err(hint::with_lines(cx, &ir, problems).into_iter().map(Mistake::from).collect()),
    }
}

/// With what the placement means for this model, and the warnings about that.
fn divided(cx: &Context, ir: Flat, (mut plan, mut warnings): (Plan, Vec<Problem>)) -> Outcome<Divided> {
    plan.add_computed(&ir)?;
    plan.limits(cx)?;
    let links = Links::of(&cx.topology, &plan).map_err(|e| vec![problem(e.to_string())])?;
    let mut d = Divider { cx, plan: &plan, links: &links, flat: &ir, bodies: vec![], problems: vec![], done: BTreeSet::new() };
    d.function(TOP, None);
    if !d.problems.is_empty() {
        d.problems.truncate(MAX_PROBLEMS);
        return Err(d.problems);
    }
    warnings.extend(d.useless());
    warnings.sort_by_key(|p| p.pos.byte());
    // functions are looked at where they are called, which can be another order than that of the plan
    d.bodies.sort_by_key(|(f, _)| *f);
    let mut bodies = Table::new();
    d.bodies.into_iter().for_each(|(_, b)| {
        let _: FunctionId = bodies.add(b);
    });
    Ok((Divided { model: ir, plan, links, bodies }, warnings))
}

/// One that no line is the reason of.
fn problem(message: String) -> Mistake {
    Problem::error(Pos::NONE, message).into()
}

struct Divider<'a> {
    cx: &'a Context,
    plan: &'a Plan,
    links: &'a Links,
    flat: &'a Flat,
    /// In the order in which they are done.
    bodies: Vec<(FunctionId, Body)>,
    problems: Vec<Mistake>,
    /// The changes of the plan that change something.
    done: BTreeSet<usize>,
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
    /// Values that were gathered already, and what came of them.
    wholes: Vec<(ValueId, ValueId)>,
    /// What the placement changes of values of the flat program, see [`Plan::changes`].
    changes: BTreeMap<String, usize>,
    /// Values that a device has more of than those who read them are to use, and what these see.
    pieces: HashMap<ValueId, Shape>,
}

impl<'a> Work<'a> {
    fn new(function: &'a FlatFunction, renamed: HashMap<&'a str, Name>) -> Work<'a> {
        let body = Body { values: Table::new(), steps: vec![], origins: vec![], returned: vec![], sends: vec![] };
        Work { function, site: &function.site, body, known: HashMap::new(), stacks: HashMap::new(), whole: vec![], entries: vec![], renamed, copies: vec![], wholes: vec![], changes: BTreeMap::new(), pieces: HashMap::new() }
    }

    /// The name in the IR of a value of the flat program.
    fn name(&self, name: &str) -> Option<Name> {
        self.renamed.get(name).cloned().or_else(|| Name::new(name))
    }

    /// Whether anything reads a value of the flat program.
    fn reads(&self, name: &str) -> bool {
        self.function.returns.iter().any(|r| r == name) || self.function.steps.iter().any(|s| s.compute.reads().contains(&name))
    }
}

impl<'a> Divider<'a> {
    fn fail<T>(&mut self, site: &Site, message: String, help: &str) -> Res<T> {
        Err(self.mistake(site, message, help, &[]))
    }

    /// `axes`: it would be possible if these were not divided, or in another way.
    fn mistake(&mut self, site: &Site, message: String, help: &str, axes: &[Extent]) -> Reported {
        let m = Mistake::at(site, message);
        let m = if help.is_empty() { m } else { m.help(help) };
        self.problems.push(Mistake { divided: self.plan.lines(axes), ..m });
        Reported
    }

    /// Looks at a function, and gives what a device has of its results. `given` is what it has of the inputs, if the function
    /// is repeated.
    fn function(&mut self, id: FunctionId, given: Option<Vec<Shape>>) -> Option<Vec<Shape>> {
        let info = &self.plan.functions[id];
        let f = self.flat.functions.iter().find(|f| f.name == info.name).expect("the plan has functions of this program");
        let repeated = given.is_some();
        let mut w = Work::new(f, if repeated { HashMap::new() } else { result_names(f) });
        w.changes = info.changes.clone();
        let inputs = given.unwrap_or_else(|| info.values.iter().map(|v| self.plan.input(v)).collect());
        for (i, shape) in f.inputs.iter().zip(inputs) {
            let _ = self.add(&mut w, &i.value.name, shape);
        }
        if !repeated {
            let _ = self.whole_groups(&w, 0);
        }
        // without a step nothing reads them but the end, where they are gathered
        for i in f.inputs.iter().filter(|_| !f.steps.is_empty()) {
            let _ = self.change(&mut w, &i.value.name);
        }
        w.body.origins.resize(w.body.steps.len(), 0);
        for (k, s) in f.steps.iter().enumerate() {
            if self.problems.len() >= MAX_PROBLEMS {
                return None;
            }
            w.site = &s.site;
            let made = w.body.values.ids().count();
            let done = self.step(&mut w, s, repeated).and_then(|()| s.outputs.iter().try_for_each(|o| self.change(&mut w, &o.name)));
            let done = done.and_then(|()| self.whole_groups(&w, made));
            if done.is_err() {
                w.known.extend(s.outputs.iter().map(|o| (o.name.as_str(), None)));
            }
            w.body.origins.resize(w.body.steps.len(), k);
        }
        w.site = &f.site;
        let shapes = self.returned(&mut w, repeated).ok()?;
        if let Some((v, site)) = w.whole.iter().find(|(v, _)| w.entries.contains(v)) {
            let name = w.body.values[*v].name.clone();
            return self.fail(site, format!("not supported yet: {}: {name} is read by the layers one by one, and also as a whole", f.name), "").ok();
        }
        self.bodies.push((id, w.body));
        Some(shapes)
    }

    /// Cells that share a scale have to stay together on one device. Looks at the values from number `from` on.
    fn whole_groups(&mut self, w: &Work<'a>, from: usize) -> Res<()> {
        for v in w.body.values.iter().skip(from) {
            let Some(along) = &v.shape.elem.along else { continue };
            let Some(x) = v.shape.axes.iter().find(|x| self.plan.axes[x.axis].name == *along) else { continue };
            let pieces: usize = self.plan.pieces(&x.digits);
            let (block, name) = (v.shape.elem.dtype.block(), v.shape.elem.dtype.name());
            let Some(size) = x.padded.or(self.plan.axes[x.axis].size) else { continue };
            if !(size / pieces).is_multiple_of(block) {
                let message = format!("{}: {block} neighbouring cells of {name} share a scale, but {pieces} pieces of {along} in {} have {} each", w.function.name, v.name, size / pieces);
                return Err(self.mistake(w.site, message, &format!("divide {along} into fewer pieces, or divide another axis"), std::slice::from_ref(x)));
            }
        }
        Ok(())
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
            let help = format!("only a repeat can read it, one entry for each layer. Each layer of {} waits for the one before, so to save time divide another axis", self.plan.axes[l.axis].name);
            return Err(self.mistake(w.site, message, &help, &[l.extent()]));
        }
        w.whole.push((id, w.site));
        Ok(id)
    }
}

impl Plan {
    /// Adds the axes that no input has, but a computed value does. A placement cannot name them.
    fn add_computed(&mut self, flat: &Flat) -> Result<(), Vec<Mistake>> {
        let sizes: HashMap<&str, usize> = flat.sizes.iter().map(|(a, n)| (a.as_str(), *n)).collect();
        let mut known: HashSet<Name> = self.axes.iter().map(|a| a.name.clone()).collect();
        let reached = |f: &&FlatFunction| self.functions.iter().any(|g| g.name == f.name);
        let outputs = flat.functions.iter().filter(reached).flat_map(|f| &f.steps).flat_map(|s| s.outputs.iter().map(move |o| (o, &s.site)));
        for ((a, size), site) in outputs.flat_map(|(o, site)| o.axes.iter().map(move |a| (a, site))) {
            let name = Name::new(a).ok_or_else(|| vec![Mistake::at(site, format!("{a} cannot be the name of an axis in the IR"))])?;
            if known.insert(name.clone()) {
                let bound = flat.bounds.iter().find(|(x, _)| x == a).map(|(_, n)| *n);
                let _: AxisId = self.axes.add(AxisInfo { name, size: size.or(sizes.get(a.as_str()).copied()).or(bound), bounded: bound.is_some(), division: None });
            }
        }
        Ok(())
    }

    /// What the compiler cannot do yet.
    fn limits(&self, cx: &Context) -> Result<(), Vec<Mistake>> {
        let no = |what: String| Err(vec![problem(format!("not supported yet: {what}"))]);
        // the pieces are counted with the same number of devices in every group, also if this level divides nothing
        let differs = |o: &&moonlet::topology::OverrideLine| self.levels.iter().any(|l| l.name == o.sub && l.count != o.count);
        if let Some(o) = cx.topology.overrides.iter().find(differs) {
            return no(format!("a topology where not every {} has the same number of {}. {}[{}] has {}", o.name, o.sub, o.name, o.index, o.count));
        }
        Ok(())
    }

    /// What the placement says about an input.
    fn input(&self, v: &ValueInfo) -> Shape {
        Shape { axes: v.axes.iter().map(|a| Extent::of(*a, self.division(v, *a))).collect(), partial: vec![], elem: v.elem.clone() }
    }

    /// What it says about an axis of a value that is computed from nothing: the same as for the inputs that have no line of their own.
    fn alone(&self, axis: &Name) -> Option<Extent> {
        let a = self.axes.ids().find(|a| self.axes[*a].name == *axis)?;
        Some(Extent::of(a, self.axes[a].division.as_ref()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, extent, flat, plan, shape};

    #[test]
    fn what_a_device_has_of_an_input() {
        let p = plan(&context(2, 4, "  chip: h\n  node: w.t"), "f(x : {t:8, h:7}, w : {t, h}):\n  return x + w\n");
        let of = |k: usize| p.input(p.functions[FunctionId::FIRST].values.iter().nth(k).unwrap());
        let h = extent(&p, "h", &[1], Some(8));
        assert_eq!(of(0), shape(vec![extent(&p, "t", &[], None), h.clone()]));
        // and only w is divided over the nodes
        assert_eq!(of(1), shape(vec![extent(&p, "t", &[0], None), h]));
    }

    /// As the inputs without a line of their own are divided, and with the same padding.
    #[test]
    fn what_a_device_has_of_a_value_made_from_nothing() {
        let p = plan(&context(2, 4, "  chip: h\n  node: w.t"), "f(x : {t:8, h:7}, w : {t, h}):\n  return x + w\n");
        let of = |a: &str| p.alone(&Name::new(a).unwrap());
        assert_eq!(of("h"), Some(extent(&p, "h", &[1], Some(8))));
        // only in w, and nowhere else
        assert_eq!(of("t"), Some(extent(&p, "t", &[], None)));
        assert_eq!(of("k"), None);
    }

    #[test]
    fn axes_of_computed_values() {
        let model = "dim t: ..8\nf(x : {t, h:4}):\n  y = rename(x, t -> u)\n  z = unflatten(y, h -> a:2, b)\n  return z\n";
        let mut p = plan(&context(1, 4, "  chip: h"), model);
        assert_eq!(p.axes.ids().count(), 2);
        p.add_computed(&flat(model)).unwrap();
        let axis = |n: &str| p.axes.iter().find(|a| a.name.as_str() == n).map(|a| (a.size, a.bounded, a.division.is_some()));
        assert_eq!((axis("a"), axis("b")), (Some((Some(2), false, false)), Some((Some(2), false, false))));
        // the upper bound of t is also that of its new name
        assert_eq!(axis("u"), Some((Some(8), true, false)));
        // and nothing is added twice
        let before = p.clone();
        p.add_computed(&flat(model)).unwrap();
        assert_eq!(p, before);
    }

    #[test]
    fn nodes_of_different_sizes() {
        let mut cx = context(2, 4, "  node: t");
        let p = plan(&cx, "f(x : {t:8}):\n  return x\n");
        assert!(p.limits(&cx).is_ok());
        cx.topology = moonlet::Topology::parse("g", "level chip device\nlevel node = chip × 4  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\nlevel node[1] = chip × 2  nvswitch bw=900\n").unwrap();
        let all = p.limits(&cx).unwrap_err();
        assert!(all[0].problem.message.ends_with("node[1] has 2"), "{all:?}");
    }
}
