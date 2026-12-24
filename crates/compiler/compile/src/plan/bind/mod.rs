//! Fits a placement to a program and a topology.
//!
//! `names` finds what the lines name. With that, `divide` and `change` read the lines of the two kinds. When all are read, `digits` cuts the
//! levels, and says in which order the pieces are numbered and what clashes.

mod change;
mod digits;
mod divide;
mod names;

use crate::error::{Reported, Res};
use crate::placement::Placement;
use crate::plan::table::{AxisId, LevelId, Table, ValueId};
use crate::plan::{AxisInfo, FunctionInfo, LevelInfo, Plan, ValueInfo};
use moonlet::{Name, Topology};
use moonlet_logical::flat::{FlatFunction, Value};
use moonlet_logical::{near, Flat, Pos, Problem, MAX_PROBLEMS};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

impl Placement {
    /// Checks a placement and says how every axis is divided. The second part of the result are warnings.
    ///
    /// Nothing is chosen here: what the placement does not name is not divided, and what does not fit is an error. All mistakes
    /// that can be found are reported, at most [`MAX_PROBLEMS`]. Positions are in the text of the placement.
    pub fn bind(&self, flat: &Flat, topology: &Topology) -> Result<(Plan, Vec<Problem>), Vec<Problem>> {
        let mut b = Binder::new(self, flat, topology).map_err(|p| vec![p])?;
        b.divide_all();
        b.change_all();
        if b.errors.is_empty() {
            b.make_digits();
            // without digits, nothing is divided yet and there is nothing to order
            if b.errors.is_empty() {
                b.order_all();
                b.changes_over();
                b.clashes();
            }
        }
        if !b.errors.is_empty() {
            b.errors.sort_by_key(|p| p.pos.byte());
            b.errors.truncate(MAX_PROBLEMS);
            return Err(b.errors);
        }
        b.warnings.sort_by_key(|p| p.pos.byte());
        b.warnings.truncate(MAX_PROBLEMS);
        if let Err(what) = b.plan.check() {
            unreachable!("the plan is wrong: {what}");
        }
        Ok((b.plan, b.warnings))
    }
}

/// What a line divides, before the digits are known.
///
/// A piece is that of some of the devices of some levels. The levels together number the devices they distinguish from 0, and the inner
/// level counts least. The piece is `number / step % pieces`.
#[derive(Clone)]
struct Pieces {
    axis: AxisId,
    /// Only in this input of the first function.
    input: Option<ValueId>,
    levels: Vec<LevelId>,
    step: usize,
    pieces: usize,
    padded: Option<usize>,
    /// The sizes of the blocks if it is the axis of the layers.
    blocks: Option<Vec<usize>>,
    pos: Pos,
    /// Where the line begins.
    line: Pos,
}

/// An axis that gets a part of the devices of a line.
struct Share {
    axis: AxisId,
    size: usize,
    pieces: Option<usize>,
    pos: Pos,
}

struct Binder<'a> {
    placement: &'a Placement,
    /// The function that is placed, and those that it repeats.
    reached: Vec<&'a FlatFunction>,
    topology: &'a Topology,
    plan: Plan,
    axis_ids: HashMap<&'a str, AxisId>,
    /// Of the axes whose size is known only when the program starts.
    bounds: HashMap<&'a str, usize>,
    /// Axes that a function is repeated over, or was before the layers were written out.
    layer_axes: BTreeSet<AxisId>,
    divided: Vec<Pieces>,
    /// Where a level is cut: the number of its devices inside of the cut, and the line that says so.
    cuts: Vec<(LevelId, usize, Pos)>,
    errors: Vec<Problem>,
    warnings: Vec<Problem>,
    /// The new pieces of each of the plan's changes, before the digits are known.
    changed: Vec<Option<Pieces>>,
}

impl<'a> Binder<'a> {
    fn new(placement: &'a Placement, flat: &'a Flat, topology: &'a Topology) -> Result<Binder<'a>, Problem> {
        let wanted = placement.function.as_str();
        let find = |name: &str| flat.functions.iter().find(|f| f.name == name);
        let Some(first) = find(wanted) else {
            let all: Vec<&str> = flat.functions.iter().map(|f| f.name.as_str()).collect();
            let mut p = Problem::error(placement.function.pos, format!("there is no function {wanted} to place. There is {}", all.join(", ")));
            if let Some(n) = near(wanted, all.into_iter()) {
                p = p.help(format!("did you mean {n}?"));
            }
            return Err(p.help("a function that is only called by others is a part of them, and cannot be placed alone. To place such a one, write the element types of its inputs"));
        };
        let mut reached = vec![first];
        let mut at = 0;
        while let Some(f) = reached.get(at).copied() {
            at += 1;
            for s in &f.steps {
                let Some((function, _)) = s.compute.repeats() else { continue };
                let g = find(function).ok_or_else(|| Problem::error(Pos::NONE, format!("{} repeats {function}, which does not exist", f.name)))?;
                if reached.iter().all(|r| r.name != g.name) {
                    reached.push(g);
                }
            }
        }
        let graph = topology.graph().map_err(|e| Problem::error(Pos::NONE, format!("the topology cannot be used: {e}")))?;
        let mut levels = Table::new();
        for l in &graph.levels {
            let _: LevelId = levels.add(LevelInfo { name: l.sub.clone(), count: l.count });
        }
        let plan = Plan { levels, digits: Table::new(), axes: Table::new(), functions: Table::new(), layers: None, changes: vec![], kept: vec![] };
        let mut b = Binder { placement, reached, topology, plan, axis_ids: HashMap::new(), bounds: flat.bounds.iter().map(|(a, n)| (a.as_str(), *n)).collect(), layer_axes: BTreeSet::new(), divided: vec![], cuts: vec![], errors: vec![], warnings: vec![], changed: vec![] };
        b.program(flat)?;
        Ok(b)
    }

    /// Fills the tables of axes and functions.
    fn program(&mut self, flat: &'a Flat) -> Result<(), Problem> {
        let sizes: HashMap<&str, usize> = flat.sizes.iter().map(|(a, n)| (a.as_str(), *n)).collect();
        for f in self.reached.clone() {
            let mut values = Table::new();
            // what a repeat reads, and along which axis
            let repeats = f.steps.iter().filter_map(|s| Some((s.compute.reads(), s.compute.repeats()?.1)));
            let repeated: HashSet<(&str, &str)> = repeats.flat_map(|(reads, axis)| reads.into_iter().map(move |r| (r, axis.as_str()))).collect();
            for i in &f.inputs {
                let mut axes = |v: &'a Value| v.axes.iter().map(|(a, n)| self.axis(a, n.or(sizes.get(a.as_str()).copied()))).collect::<Result<_, _>>();
                let whole = i.whole.as_ref().map(|w| Ok::<_, Problem>((w.name.clone(), axes(w)?))).transpose()?;
                let axes = axes(&i.value)?;
                let entry = match &i.entry {
                    Some((a, n)) => Some((self.axis(a, sizes.get(a.as_str()).copied())?, *n)),
                    None => None,
                };
                let own_file = match (&i.whole, &i.entry) {
                    (Some(w), Some((_, n))) if !i.is_direct() && !i.value.axes.iter().any(|(a, _)| repeated.contains(&(i.value.name.as_str(), a.as_str()))) => Some((w.name.clone(), *n)),
                    _ => None,
                };
                let elem = i.value.elem.clone();
                let _: ValueId = values.add(ValueInfo { name: i.value.name.clone(), path: i.path.clone(), direct: i.is_direct(), entry, own_file, whole, axes, elem, own: vec![] });
            }
            for s in &f.steps {
                let repeated = s.compute.repeats().map(|(_, axis)| axis);
                for a in repeated.into_iter().chain(s.layers.iter().map(|(a, _)| a)) {
                    let a = self.axis(a, sizes.get(a.as_str()).copied())?;
                    self.layer_axes.insert(a);
                }
            }
            self.plan.functions.add(FunctionInfo { name: f.name.clone(), values, changes: BTreeMap::new() });
        }
        Ok(())
    }

    fn axis(&mut self, name: &'a str, size: Option<usize>) -> Result<AxisId, Problem> {
        if let Some(&a) = self.axis_ids.get(name) {
            let known = &mut self.plan.axes[a].size;
            *known = known.or(size);
            return Ok(a);
        }
        let n = Name::new(name).ok_or_else(|| Problem::error(Pos::NONE, format!("{name} cannot be the name of an axis in the IR")))?;
        let bound = self.bounds.get(name).copied();
        let a = self.plan.axes.add(AxisInfo { name: n, size: size.or(bound), bounded: bound.is_some(), division: None });
        self.axis_ids.insert(name, a);
        Ok(a)
    }

    fn fail<T>(&mut self, pos: Pos, message: impl Into<String>, help: &str) -> Res<T> {
        let p = Problem::error(pos, message);
        self.errors.push(if help.is_empty() { p } else { p.help(help) });
        Err(Reported)
    }

    fn warn(&mut self, pos: Pos, message: String) {
        self.warnings.push(Problem { warning: true, ..Problem::error(pos, message) });
    }
}
