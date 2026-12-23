//! Fits a placement to a program and a topology.

use crate::passes::divide::{called, new_names, result_names, NEW};
use crate::placement::plan::{AxisInfo, Change, DigitInfo, Division, FunctionInfo, Kept, Layers, LevelInfo, Plan, ValueInfo};
use crate::placement::{InputAxis, LevelRef, LineKind, Placement, Target, ValueRef, What};
use crate::table::{AxisId, DigitId, FunctionId, LevelId, Table, ValueId};
use moonlet::{Name, Topology};
use moonlet_logical::flat::{Compute, FlatFunction, LineName, Value};
use moonlet_logical::{near, Flat, Ident, Pos, Problem, MAX_PROBLEMS};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Checks a placement and says how every axis is divided. The second part of the result are warnings.
///
/// Nothing is chosen here: what the placement does not name is not divided, and what does not fit is an error. All mistakes
/// that can be found are reported, at most [`MAX_PROBLEMS`]. Positions are in the text of the placement.
pub fn bind(placement: &Placement, flat: &Flat, topology: &Topology) -> Result<(Plan, Vec<Problem>), Vec<Problem>> {
    let mut b = Binder::new(placement, flat, topology).map_err(|p| vec![p])?;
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

/// The mistake is already in the list.
struct Reported;

type Res<T> = Result<T, Reported>;

/// Some of the devices of some levels, as the piece of an axis sees them. The levels together number the devices they
/// distinguish from 0, and the inner level counts least. The piece is `number / step % pieces`.
#[derive(Clone)]
struct Range {
    levels: Vec<LevelId>,
    step: usize,
    pieces: usize,
}

/// What a line divides, before the digits are known.
#[derive(Clone)]
struct Divided {
    axis: AxisId,
    /// Only in this input of the first function.
    input: Option<ValueId>,
    range: Range,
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
    divided: Vec<Divided>,
    /// Where a level is cut: the number of its devices inside of the cut, and the line that says so.
    cuts: Vec<(LevelId, usize, Pos)>,
    errors: Vec<Problem>,
    warnings: Vec<Problem>,
    /// The new pieces of each of the plan's changes, before the digits are known.
    changed: Vec<Option<Divided>>,
}

/// A value that a line can change: the function of the flat program that has it, its name there, and its axes.
type Found<'a> = (FunctionId, &'a Value);

fn quoted(all: &[LevelRef]) -> String {
    all.iter().map(|l| l.name.as_str()).collect::<Vec<_>>().join(",")
}

fn times(all: &[usize]) -> String {
    all.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(" × ")
}

/// `n` layers in blocks that differ by at most one. The last block and the first ones are the small ones, because their
/// devices also have to do what comes before and after the layers.
fn even_blocks(n: usize, blocks: usize) -> Vec<usize> {
    let more = n % blocks;
    (0..blocks).map(|k| n / blocks + (k + 1 < blocks && k + 1 + more >= blocks) as usize).collect()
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
                let Compute::Repeat { function, .. } = &s.compute else { continue };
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
            for i in &f.inputs {
                let axes = i.value.axes.iter().map(|(a, n)| self.axis(a, n.or(sizes.get(a.as_str()).copied()))).collect::<Result<_, _>>()?;
                let entry = match &i.entry {
                    Some((a, n)) => Some((self.axis(a, sizes.get(a.as_str()).copied())?, *n)),
                    None => None,
                };
                let elem = i.value.elem.clone();
                let _: ValueId = values.add(ValueInfo { name: i.value.name.clone(), path: i.path.clone(), entry, axes, elem, own: vec![] });
            }
            for s in &f.steps {
                let repeated = if let Compute::Repeat { axis, .. } = &s.compute { Some(axis) } else { None };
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

    // ---------------- names ----------------

    fn find_axis(&mut self, a: &Ident) -> Res<AxisId> {
        if let Some(&id) = self.axis_ids.get(a.as_str()) {
            return Ok(id);
        }
        let function = self.placement.function.as_str();
        let made = self.reached.iter().flat_map(|f| &f.steps).flat_map(|s| &s.outputs).any(|v| v.axes.iter().any(|(x, _)| x == a.as_str()));
        if made {
            let of = self.reached.iter().flat_map(|f| &f.steps).find_map(|s| match &s.compute {
                Compute::Unflatten { from, to, .. } | Compute::Cut { from, to, .. } if to.iter().any(|(x, _)| x == a.as_str()) => Some(from.clone()),
                Compute::Flatten { from, to, .. } | Compute::Join { from, to, .. } if to == a.as_str() => Some(from.join(" or ")),
                _ => None,
            });
            let help = of.map_or("computed values are divided like the inputs they are made of".to_string(), |of| format!("{a} is made from {of}, so divide {of}"));
            return self.fail(a.pos, format!("no input of {function} has the axis {a}"), &help);
        }
        let help = near(a.as_str(), self.axis_ids.keys().copied()).map_or(String::new(), |n| format!("did you mean {n}?"));
        self.fail(a.pos, format!("there is no axis {a} in {function}"), &help)
    }

    fn find_size(&mut self, a: AxisId, pos: Pos) -> Res<usize> {
        match self.plan.axes[a].size {
            Some(0) => {
                let name = self.plan.axes[a].name.clone();
                self.fail(pos, format!("{name} has no entries"), "")
            }
            Some(n) => Ok(n),
            None => {
                let name = self.plan.axes[a].name.clone();
                self.fail(pos, format!("the size of {name} is not known, so it cannot be divided"), &format!("write dim {name}:<number> in the logical file"))
            }
        }
    }

    fn find_level(&mut self, l: &LevelRef) -> Res<LevelId> {
        let Some(id) = self.plan.levels.ids().find(|i| self.plan.levels[*i].name == l.name) else {
            let all: Vec<_> = self.plan.levels.iter().map(|l| format!("{} ({})", l.name, l.count)).collect();
            let whole = self.topology.levels.last().is_some_and(|x| x.name == l.name);
            let help = match near(l.name.as_str(), self.plan.levels.iter().map(|l| l.name.as_str())) {
                _ if whole => format!("there is only one {}: it is all of the devices", l.name),
                Some(n) => format!("did you mean {n}?"),
                None => String::new(),
            };
            return self.fail(l.pos, format!("the topology has no level {} to divide something over. It has {}", l.name, all.join(", ")), &help);
        };
        // `level node[1] = chip × 4` changes how many chips there are
        if let Some(o) = self.topology.overrides.iter().find(|o| o.sub == l.name && o.count != self.plan.levels[id].count) {
            let (name, index) = (o.name.clone(), o.index);
            return self.fail(l.pos, format!("not every {name} has the same number of {}: {name}[{index}] is different", l.name), "nothing can be divided over such a level yet");
        }
        Ok(id)
    }

    /// The levels of a line, and the number of devices that they distinguish.
    fn find_levels(&mut self, all: &[LevelRef]) -> Res<(Vec<LevelId>, usize)> {
        let found: Vec<Res<LevelId>> = all.iter().map(|l| self.find_level(l)).collect();
        let found: Vec<LevelId> = found.into_iter().collect::<Res<_>>()?;
        if let Some(k) = (1..found.len()).find(|k| found[k - 1] >= found[*k]) {
            let (a, b) = (&all[k - 1].name, &all[k].name);
            if a == b || found[..k].contains(&found[k]) {
                return self.fail(all[k].pos, format!("the level {b} is there twice"), "");
            }
            return self.fail(all[k].pos, format!("{b} is outside of {a}, so it has to come first"), "to number the pieces in another order, add a line such as kv → (chip·node)");
        }
        match found.iter().try_fold(1usize, |n, l| n.checked_mul(self.plan.levels[*l].count)) {
            Some(n) => Ok((found, n)),
            None => self.fail(all[0].pos, "there are too many devices", ""),
        }
    }

    // ---------------- dividing ----------------

    fn divide_all(&mut self) {
        for line in &self.placement.lines {
            if let (LineKind::Divide { levels, what }, true) = (&line.kind, self.errors.len() < MAX_PROBLEMS) {
                let _ = self.divide(levels, what);
            }
        }
    }

    fn divide(&mut self, levels: &[LevelRef], what: &What) -> Res<()> {
        let empty = levels.is_empty() || match what {
            What::Axis(_) => false,
            What::Axes(parts) => parts.is_empty() || parts.iter().any(|p| p.pieces == Some(0)),
            What::Blocks(_, sizes) => sizes.is_empty(),
            What::Inputs(all) => all.iter().any(|x| x.input.is_empty()),
        };
        if empty {
            return self.fail(Pos::NONE, format!("a line was built with an empty list or 0 pieces: {}: {what}", quoted(levels)), "");
        }
        let over = self.find_levels(levels);
        let shares = match what {
            What::Axis(a) => vec![self.share(a, None)],
            What::Axes(parts) => parts.iter().map(|p| self.share(&p.axis, p.pieces)).collect(),
            What::Blocks(a, sizes) => {
                let (share, (over, devices)) = (self.share(a, None)?, over?);
                if !self.layer_axes.contains(&share.axis) {
                    return self.fail(a.pos, format!("{a} is not an axis of layers, so its pieces have to be equal"), &format!("write {}: {a}", quoted(levels)));
                }
                let sum = sizes.iter().try_fold(0usize, |n, s| n.checked_add(*s));
                if sizes.len() != devices {
                    self.fail(a.pos, format!("there are {} sizes, but {devices} times {} to give layers to", sizes.len(), quoted(levels)), "").or(Ok(()))?;
                }
                if sum != Some(share.size) {
                    let sum = sum.map_or("too many".to_string(), |n| n.to_string());
                    self.fail(a.pos, format!("these are {sum} layers, but {a} has {}", share.size), "").or(Ok(()))?;
                }
                if sizes.len() != devices || sum != Some(share.size) {
                    return Err(Reported);
                }
                let range = Range { levels: over, step: 1, pieces: devices };
                return self.add(Divided { axis: share.axis, input: None, range, padded: None, blocks: Some(sizes.clone()), pos: a.pos, line: levels[0].pos }, levels);
            }
            What::Inputs(all) => {
                let (inputs, results): (Vec<&InputAxis>, Vec<&InputAxis>) = all.iter().partition(|x| self.result(x).is_none());
                let all: Vec<Res<(Share, Vec<ValueId>)>> = inputs.into_iter().map(|x| self.input_share(x)).collect();
                let (over, devices) = over?;
                for x in results {
                    let _ = self.keep(x, &over);
                }
                for (share, inputs) in all.into_iter().flatten() {
                    let Ok(made) = self.give(vec![share], &over, devices, levels) else { continue };
                    for d in made {
                        for v in &inputs {
                            let _ = self.add(Divided { input: Some(*v), ..d.clone() }, levels);
                        }
                    }
                }
                return Ok(());
            }
        };
        let shares: Vec<Share> = shares.into_iter().collect::<Res<_>>()?;
        let (over, devices) = over?;
        for d in self.give(shares, &over, devices, levels)? {
            let _ = self.add(d, levels);
        }
        Ok(())
    }

    fn share(&mut self, a: &Ident, pieces: Option<usize>) -> Res<Share> {
        let axis = self.find_axis(a)?;
        Ok(Share { axis, size: self.find_size(axis, a.pos)?, pieces, pos: a.pos })
    }

    /// The inputs that a line calls like this.
    fn inputs_called(&self, x: &InputAxis) -> (String, Vec<ValueId>) {
        let path = x.input.iter().map(|p| p.as_str()).collect::<Vec<_>>().join(".");
        let f = &self.plan.functions[FunctionId::FIRST];
        let found = f.values.ids().filter(|v| f.values[*v].path == path || f.values[*v].name == path).collect();
        (path, found)
    }

    /// The returned value that a line calls like this, if it is no input.
    fn result(&self, x: &InputAxis) -> Option<&'a Value> {
        let name = called(self.reached[0], &self.inputs_called(x).0)?;
        self.reached[0].steps.iter().flat_map(|s| &s.outputs).find(|v| v.name == name)
    }

    /// Notes that an axis of a result stays divided. Whether it is divided like this is known when the function is divided.
    fn keep(&mut self, x: &InputAxis, over: &[LevelId]) -> Res<()> {
        let value = self.result(x).expect("the caller looked for it");
        let (of, pos) = (self.inputs_called(x).0, x.input[0].pos);
        let Some((name, size)) = value.axes.iter().find(|(a, _)| a == x.axis.as_str()) else {
            let has: Vec<&str> = value.axes.iter().map(|(a, _)| a.as_str()).collect();
            return self.fail(x.axis.pos, format!("{of} has no axis {}. It has {}", x.axis, has.join(", ")), "");
        };
        let axis = self.axis(name, *size).or_else(|p| self.fail(x.axis.pos, p.message, ""))?;
        if self.plan.kept.iter().any(|k| k.value == value.name && k.axis == axis) {
            return self.fail(pos, format!("{of}.{} is there twice", x.axis), &format!("if several levels divide it, write them in one line: node,chip: {of}.{}", x.axis));
        }
        self.plan.kept.push(Kept { of, value: value.name.clone(), axis, levels: over.to_vec(), pos });
        Ok(())
    }

    /// The axis of single inputs. A weight whose layers were written out is several inputs.
    fn input_share(&mut self, x: &InputAxis) -> Res<(Share, Vec<ValueId>)> {
        let (path, found) = self.inputs_called(x);
        let pos = x.input[0].pos;
        let f = &self.plan.functions[FunctionId::FIRST];
        let Some(&first) = found.first() else {
            let function = self.placement.function.as_str();
            let known = near(&path, f.values.iter().map(|v| v.path.as_str())).map(|n| format!("did you mean {n}?"));
            let computed = self.reached.iter().any(|g| g.steps.iter().any(|s| s.outputs.iter().any(|v| v.name == path)));
            return if computed {
                self.fail(pos, format!("{path} is computed, and {function} does not return it. Such a line divides an input, or keeps a result divided"), &format!("computed values are divided like the inputs they are made of. To divide it again, write {path} → <level>: {}", x.axis))
            } else {
                self.fail(pos, format!("{function} has no input {path}"), &known.unwrap_or_default())
            };
        };
        let axis = self.find_axis(&x.axis)?;
        let f = &self.plan.functions[FunctionId::FIRST];
        if !f.values[first].axes.contains(&axis) {
            let has: Vec<&str> = f.values[first].axes.iter().map(|a| self.plan.axes[*a].name.as_str()).collect();
            let message = format!("{path} has no axis {}. It has {}", x.axis, has.join(", "));
            return self.fail(x.axis.pos, message, "");
        }
        if self.layer_axes.contains(&axis) {
            return self.fail(x.axis.pos, "layers cannot be divided for one input only", &format!("write a line that divides {} everywhere", x.axis));
        }
        Ok((Share { axis, size: self.find_size(axis, x.axis.pos)?, pieces: None, pos }, found))
    }

    /// Divides `devices` among the axes. The first one gets the outer part. Numbers that are written down are kept, and the
    /// others get as many pieces as they have entries or as there are devices left.
    fn give(&mut self, shares: Vec<Share>, over: &[LevelId], devices: usize, levels: &[LevelRef]) -> Res<Vec<Divided>> {
        let name = |b: &Self, s: &Share| b.plan.axes[s.axis].name.clone();
        let written: Vec<usize> = shares.iter().filter_map(|s| s.pieces).collect();
        let product = written.iter().try_fold(1usize, |n, p| n.checked_mul(*p));
        let open = written.len() < shares.len();
        let fits = product.is_some_and(|p| if open { devices.is_multiple_of(p) } else { devices == p });
        if !fits {
            let all = if written.len() > 1 { product.map_or(String::new(), |p| format!(" = {p}")) } else { String::new() };
            return self.fail(shares[0].pos, format!("{}{all} pieces do not fit the {devices} devices of {}", times(&written), quoted(levels)), "");
        }
        let mut left = devices / product.unwrap_or(1);
        let last = shares.iter().rposition(|s| s.pieces.is_none());
        let mut step = devices;
        let mut all = vec![];
        for (k, s) in shares.iter().enumerate() {
            let (n, axis) = (s.size, name(self, s));
            let layers = self.layer_axes.contains(&s.axis);
            let pieces = match s.pieces {
                Some(p) if p > n => return self.fail(s.pos, format!("{axis} has only {n} entries, which is less than {p}"), ""),
                Some(p) => p,
                None if left.is_multiple_of(n.min(left)) => n.min(left),
                // some devices get nothing but padding
                None if last == Some(k) && !layers => left,
                None => {
                    let help = if layers { "" } else { "write how many pieces every axis gets: (kv:4 · g:2)" };
                    return self.fail(s.pos, format!("{axis} has {n} entries, and {left} devices cannot be divided into {n} equal groups"), help);
                }
            };
            if s.pieces.is_none() {
                left /= pieces;
                if pieces == 1 && n > 1 {
                    self.warn(s.pos, format!("no devices are left for {axis}, so it is not divided"));
                }
                if last == Some(k) && left > 1 {
                    self.warn(s.pos, format!("{axis} has only {n} entries for the devices of {}. {left} devices each get the same ones", quoted(levels)));
                }
            }
            let piece = n.div_ceil(pieces);
            let padded = if self.plan.axes[s.axis].bounded {
                // any size up to the bound has to make equal pieces
                (pieces > 1).then_some(Some(pieces))
            } else if layers || n % pieces == 0 { None } else { Some(piece.checked_mul(pieces)) };
            if padded == Some(None) {
                return self.fail(s.pos, format!("{axis} is too large"), "");
            }
            let empty = pieces - n.div_ceil(piece);
            if !layers && empty > 0 {
                self.warn(s.pos, format!("{axis} has {n} entries. {empty} of the {pieces} pieces have only padding"));
            }
            let blocks = layers.then(|| even_blocks(n, pieces));
            step /= pieces;
            all.push(Divided { axis: s.axis, input: None, range: Range { levels: over.to_vec(), step, pieces }, padded: padded.flatten(), blocks, pos: s.pos, line: levels[0].pos });
        }
        Ok(all)
    }

    /// Adds a division, and cuts the levels where it needs it.
    fn add(&mut self, d: Divided, levels: &[LevelRef]) -> Res<()> {
        let axis = self.plan.axes[d.axis].name.clone();
        if self.divided.iter().any(|o| o.axis == d.axis && o.input == d.input) {
            let help = if d.input.is_none() { format!("to divide it over several levels, write them in one line: node,chip: {axis}") } else { String::new() };
            return self.fail(d.pos, format!("{axis} is divided twice"), &help);
        }
        if d.blocks.is_some() && self.divided.iter().any(|o| o.blocks.is_some()) {
            return self.fail(d.pos, "layers of two axes are divided. Only one is possible yet", "");
        }
        self.cut(&d, levels)?;
        self.divided.push(d);
        Ok(())
    }

    /// Cuts the levels where a division needs it.
    fn cut(&mut self, d: &Divided, levels: &[LevelRef]) -> Res<()> {
        let axis = self.plan.axes[d.axis].name.clone();
        let mut inside = 1;
        let mut cuts = vec![];
        for &l in d.range.levels.iter().rev() {
            let count = self.plan.levels[l].count;
            for at in [d.range.step, d.range.step * d.range.pieces] {
                if inside < at && at < inside * count {
                    if at % inside != 0 || !(inside * count).is_multiple_of(at) {
                        let name = &self.plan.levels[l].name;
                        let message = format!("{} pieces of {axis} do not fit {}: the {count} {name} would have to be cut where they cannot be", d.range.pieces, quoted(levels));
                        return self.fail(d.pos, message, "");
                    }
                    cuts.push((l, at / inside));
                }
            }
            inside *= count;
        }
        for (l, at) in cuts {
            let other = self.cuts.iter().find(|(o, x, _)| *o == l && x % at != 0 && at % *x != 0);
            if let Some(&(_, x, _)) = other {
                let LevelInfo { name, count } = self.plan.levels[l].clone();
                return self.fail(d.pos, format!("this divides {name} {count} as {} × {at}, but a line above as {} × {x}. These have no common parts", count / at, count / x), "");
            }
            if !self.cuts.iter().any(|(o, x, _)| (*o, *x) == (l, at)) {
                self.cuts.push((l, at, d.pos));
            }
        }
        Ok(())
    }

    // ---------------- single values ----------------

    fn change_all(&mut self) {
        for line in &self.placement.lines {
            if let (LineKind::Change { values, to }, true) = (&line.kind, self.errors.len() < MAX_PROBLEMS) {
                let _ = self.change(values, to);
            }
        }
    }

    fn change(&mut self, values: &[ValueRef], to: &Target) -> Res<()> {
        let empty = values.is_empty() || values.iter().any(|v| v.0.is_empty()) || matches!(to, Target::Over { levels, .. } if levels.is_empty());
        if empty {
            return self.fail(Pos::NONE, format!("a line was built with an empty list: → {to}"), "");
        }
        let found: Vec<Res<Vec<Found<'a>>>> = values.iter().map(|v| self.find_value(v)).collect();
        let over = match to {
            Target::Whole => None,
            Target::Over { levels, axis } => Some((self.find_levels(levels)?, levels, axis)),
        };
        // all values have the same new pieces, so what is to say about these is said once
        let mut pieces: Option<Divided> = None;
        for (v, found) in values.iter().zip(found) {
            let Ok(found) = found else { continue };
            let pos = v.0[0].pos;
            if let Some((_, x)) = found.iter().find(|(_, x)| matches!(over, Some((_, _, None))) && x.axes.iter().any(|(a, _)| a == "whole")) {
                return self.fail(pos, format!("{} has an axis with the name whole, so this can mean two things", x.name), "give the axis another name in the model");
            }
            if let Some(((over, devices), levels, Some(axis))) = &over {
                self.has_axis(v, &found, axis)?;
                if pieces.is_none() {
                    let size = found[0].1.axes.iter().find(|(a, _)| a == axis.as_str()).and_then(|(_, n)| *n);
                    let name = &found[0].1.axes.iter().find(|(a, _)| a == axis.as_str()).expect("it was looked for above").0;
                    let id = self.axis(name, size).or_else(|p| self.fail(axis.pos, p.message, ""))?;
                    if self.layer_axes.contains(&id) {
                        return self.fail(axis.pos, "layers cannot be divided for one value only", &format!("write a line that divides {axis} everywhere"));
                    }
                    let share = Share { axis: id, size: self.find_size(id, axis.pos)?, pieces: None, pos: axis.pos };
                    let d = self.give(vec![share], over, *devices, levels)?.remove(0);
                    self.cut(&d, levels)?;
                    pieces = Some(d);
                }
            }
            let k = self.plan.changes.len();
            let mut names = vec![];
            for (f, value) in found {
                let renamed = if f == FunctionId::FIRST { result_names(self.reached[0]).remove(value.name.as_str()) } else { None };
                names.push(renamed.map_or(value.name.clone(), |n| n.to_string()));
                if f == FunctionId::FIRST {
                    names.extend(new_names(self.reached[0]).get(value.name.as_str()).map(|n| format!("{n}.{NEW}")));
                }
                if self.plan.functions[f].changes.insert(value.name.clone(), k).is_some() {
                    return self.fail(pos, format!("{v} is changed twice"), "one line says all that becomes of a value");
                }
            }
            let levels = over.as_ref().map(|((l, _), ..)| l.clone());
            self.plan.changes.push(Change { of: v.to_string(), pos, names, line: values[0].0[0].pos, levels, to: None });
            self.changed.push(pieces.clone());
        }
        Ok(())
    }

    fn has_axis(&mut self, v: &ValueRef, found: &[Found], axis: &Ident) -> Res<()> {
        let Some((_, x)) = found.iter().find(|(_, x)| !x.axes.iter().any(|(a, _)| a == axis.as_str())) else { return Ok(()) };
        let has: Vec<&str> = x.axes.iter().map(|(a, _)| a.as_str()).collect();
        self.fail(axis.pos, format!("{v} has no axis {axis}. It has {}", has.join(", ")), "")
    }

    /// An input, or what a line of the model makes: in each of the calls, and in each layer that was written out.
    fn find_value(&mut self, v: &ValueRef) -> Res<Vec<Found<'a>>> {
        let (path, pos) = (v.to_string(), v.0[0].pos);
        let placed = self.placement.function.as_str();
        let (function, name) = match &v.0[..] {
            [name] => (placed, name.as_str()),
            [function, name] => (function.as_str(), name.as_str()),
            _ => ("", ""),
        };
        let inputs: Vec<Found> = self.reached[0].inputs.iter().filter(|i| i.path == path).map(|i| (FunctionId::FIRST, &i.value)).collect();
        if let Some((_, x)) = inputs.first() {
            if x.axes.iter().any(|(a, _)| self.axis_ids.get(a.as_str()).is_some_and(|a| self.layer_axes.contains(a))) {
                return self.fail(pos, format!("not supported yet: {path} has an entry for each layer, and each layer reads its own"), "");
            }
            self.one_line(pos, &path, LineName::lines(&self.reached, function, name) + 1)?;
            return Ok(inputs);
        }
        let mut found = vec![];
        let mut others: BTreeSet<String> = BTreeSet::new();
        for (f, g) in self.plan.functions.ids().zip(&self.reached) {
            for (value, written) in g.steps.iter().flat_map(|s| s.outputs.iter().zip(&s.written)) {
                if written.0.iter().any(|n| (n.function.as_str(), n.name.as_str()) == (function, name)) {
                    found.push((f, value));
                }
                others.extend(written.0.iter().map(|n| if n.function == placed { n.name.clone() } else { format!("{}.{}", n.function, n.name) }));
            }
        }
        if !found.is_empty() && (v.0.len() == 1 || function != placed) {
            self.one_line(pos, &path, LineName::lines(&self.reached, function, name))?;
            return Ok(found);
        }
        if self.axis_ids.contains_key(path.as_str()) {
            return self.fail(pos, format!("{path} is an axis, and → whole or → <level>: <axis> is about a value"), &format!("a line such as chip: {path} divides an axis in all values, and {path} → (chip·node) says how its pieces are numbered"));
        }
        let last = v.0.last().map_or("", |n| n.as_str());
        let same: Vec<&str> = others.iter().map(|o| o.as_str()).filter(|o| o.rsplit('.').next() == Some(last)).collect();
        let help = match near(&path, others.iter().map(|o| o.as_str()).chain(self.reached[0].inputs.iter().map(|i| i.path.as_str()))) {
            _ if !same.is_empty() => format!("did you mean {}?", same.join(" or ")),
            Some(n) => format!("did you mean {n}?"),
            None => format!("a line can name an input of {placed}, or what a line of the model makes: k, or attention.k in a function that is called"),
        };
        self.fail(pos, format!("{placed} has no value {path}"), &help)
    }

    /// A name that means different values cannot say which of them is changed.
    fn one_line(&mut self, pos: Pos, path: &str, values: usize) -> Res<()> {
        if values < 2 {
            return Ok(());
        }
        self.fail(pos, format!("{path} is the name of {values} values, one after the other, and this does not say which"), "give the value a name of its own in the model")
    }

    /// Fills in the digits of the changes.
    fn changes_over(&mut self) {
        for (k, d) in std::mem::take(&mut self.changed).into_iter().enumerate() {
            let Some(d) = d else { continue };
            let digits = self.digits_of(&d.range);
            if let Some(l) = self.plan.layers.as_ref().filter(|l| l.digits.iter().any(|x| digits.contains(x))) {
                let message = format!("{} is divided over the same devices as the layers of {}", self.plan.axes[d.axis].name, self.plan.axes[l.axis].name);
                let _: Res<()> = self.fail(d.pos, message, "every layer is only on some of these devices, so they cannot hold pieces of the same value");
            }
            self.plan.changes[k].to = Some((d.axis, digits));
        }
    }

    // ---------------- digits ----------------

    fn make_digits(&mut self) {
        for l in self.plan.levels.ids() {
            let count = self.plan.levels[l].count;
            let mut cuts: Vec<(usize, Pos)> = self.cuts.iter().filter(|c| c.0 == l).map(|c| (c.1, c.2)).collect();
            cuts.sort_by_key(|c| std::cmp::Reverse(c.0));
            let part = !cuts.is_empty();
            let last = cuts.iter().map(|c| c.1).max_by_key(|p| p.byte()).unwrap_or_default();
            let (mut outer, mut parts) = (count, vec![]);
            for step in cuts.iter().map(|c| c.0).chain([1]) {
                parts.push(outer / step);
                // a level with one element distinguishes nothing
                if outer / step > 1 {
                    self.plan.digits.add(DigitInfo { level: l, part, count: outer / step, step });
                }
                outer = step;
            }
            if let Some(n) = parts.iter().enumerate().find(|(k, n)| parts[..*k].contains(n)).map(|(_, n)| *n).filter(|_| part) {
                let name = self.plan.levels[l].name.clone();
                let _: Res<()> = self.fail(last, format!("{name} {count} is used as {}. The IR has the same name for two parts of size {n}, {name}⟨{n}⟩", times(&parts)), "");
            }
        }
        if !self.errors.is_empty() {
            return;
        }
        for d in std::mem::take(&mut self.divided) {
            let digits = self.digits_of(&d.range);
            match (&d.blocks, d.input) {
                (Some(blocks), _) => self.plan.layers = Some(Layers { axis: d.axis, digits, blocks: blocks.clone(), line: d.line }),
                (None, input) => {
                    let made = Division { digits, pieces: d.range.pieces, line: d.line, padded: d.padded };
                    match input {
                        Some(v) => self.plan.functions[FunctionId::FIRST].values[v].own.push((d.axis, made)),
                        None => self.plan.axes[d.axis].division = Some(made),
                    }
                }
            }
            self.divided.push(d);
        }
    }

    /// The digits that tell the pieces apart, outermost first.
    fn digits_of(&self, r: &Range) -> Vec<DigitId> {
        let mut inside = 1;
        let mut all = vec![];
        for &l in r.levels.iter().rev() {
            let of = |d: &DigitInfo| d.level == l && inside * d.step >= r.step && inside * d.step * d.count <= r.step * r.pieces;
            all.extend(self.plan.digits.ids().rev().filter(|d| of(&self.plan.digits[*d])));
            inside *= self.plan.levels[l].count;
        }
        all.reverse();
        all
    }

    fn order_all(&mut self) {
        let mut seen: BTreeSet<AxisId> = BTreeSet::new();
        for line in &self.placement.lines {
            let LineKind::Order { axis, levels } = &line.kind else { continue };
            let Ok(a) = self.find_axis(axis) else { continue };
            if !seen.insert(a) {
                let _: Res<()> = self.fail(axis.pos, format!("the order for {axis} is there twice"), "");
                continue;
            }
            let _ = self.order(axis, a, levels);
        }
    }

    fn order(&mut self, axis: &Ident, a: AxisId, levels: &[LevelRef]) -> Res<()> {
        let found: Vec<Res<LevelId>> = levels.iter().map(|l| self.find_level(l)).collect();
        let want: Vec<LevelId> = found.into_iter().collect::<Res<_>>()?;
        if self.layer_axes.contains(&a) {
            return self.fail(axis.pos, "blocks of layers are always numbered from the outer level to the inner one", "");
        }
        if let Some(k) = (1..want.len()).find(|k| want[..*k].contains(&want[*k])) {
            return self.fail(levels[k].pos, format!("the level {} is there twice", levels[k].name), "");
        }
        let level = |plan: &Plan, d: DigitId| plan.digits[d].level;
        let first = FunctionId::FIRST;
        let mut have: Vec<Vec<DigitId>> = self.plan.axes[a].division.iter().map(|d| d.digits.clone()).collect();
        have.extend(self.plan.functions[first].values.iter().flat_map(|v| &v.own).filter(|(x, _)| *x == a).map(|(_, d)| d.digits.clone()));
        let of = |plan: &Plan, digits: &[DigitId]| digits.iter().map(|d| level(plan, *d)).collect::<BTreeSet<LevelId>>();
        let fits = |plan: &Plan, digits: &[DigitId]| of(plan, digits) == want.iter().copied().collect();
        if have.is_empty() {
            return self.fail(axis.pos, format!("no line divides {axis}"), &{
                let mut outer_first: Vec<_> = want.iter().zip(levels).collect();
                outer_first.sort_by_key(|(id, _)| **id);
                format!("add a line such as {}: {axis}", outer_first.iter().map(|(_, l)| l.name.as_str()).collect::<Vec<_>>().join(","))
            });
        }
        if !have.iter().any(|d| fits(&self.plan, d)) {
            let is: Vec<&str> = of(&self.plan, &have[0]).into_iter().map(|l| self.plan.levels[l].name.as_str()).collect();
            let message = format!("{axis} is divided over {}, so the order has to name each of these once", if is.is_empty() { "nothing".to_string() } else { is.join(", ") });
            return self.fail(axis.pos, message, "");
        }
        // if an axis has several parts of a level, they stay together, the outer one first
        let turn = |plan: &Plan, digits: &[DigitId]| -> Vec<DigitId> { want.iter().flat_map(|l| digits.iter().copied().filter(|d| level(plan, *d) == *l)).collect() };
        if let Some(d) = self.plan.axes[a].division.clone().filter(|d| fits(&self.plan, &d.digits)) {
            self.plan.axes[a].division = Some(Division { digits: turn(&self.plan, &d.digits), ..d });
        }
        for v in self.plan.functions[first].values.ids() {
            let mut own = self.plan.functions[first].values[v].own.clone();
            for (_, d) in own.iter_mut().filter(|(x, d)| *x == a && fits(&self.plan, &d.digits)) {
                d.digits = turn(&self.plan, &d.digits);
            }
            self.plan.functions[first].values[v].own = own;
        }
        Ok(())
    }

    // ---------------- values ----------------

    /// Two axes of one value cannot be divided over the same devices, and nothing can be divided over what tells layers apart.
    fn clashes(&mut self) {
        let mut found: Vec<(Pos, String, String)> = vec![];
        let mut seen: BTreeSet<(AxisId, AxisId)> = BTreeSet::new();
        let shared = |a: &[DigitId], b: &[DigitId]| a.iter().any(|d| b.contains(d));
        let at = |axis: AxisId, input: Option<ValueId>| {
            let of = |i| self.divided.iter().find(|d| d.axis == axis && d.input == i).map(|d| d.pos);
            of(input).filter(|_| input.is_some()).or(of(None)).unwrap_or_default()
        };
        let name = |a: AxisId| self.plan.axes[a].name.as_str();
        if let Some(l) = &self.plan.layers {
            for d in self.divided.iter().filter(|d| d.axis != l.axis && shared(&self.digits_of(&d.range), &l.digits)) {
                let pos = if d.pos.byte() > at(l.axis, None).byte() { d.pos } else { at(l.axis, None) };
                let message = format!("{} is divided over the same devices as the layers of {}", name(d.axis), name(l.axis));
                found.push((pos, message, "every layer is only on some of these devices, so they cannot hold pieces of the same value".to_string()));
            }
        }
        let first = FunctionId::FIRST;
        for f in self.plan.functions.ids() {
            for id in self.plan.functions[f].values.ids() {
                let v = &self.plan.functions[f].values[id];
                for (k, &a) in v.axes.iter().enumerate() {
                    for &b in &v.axes[..k] {
                        let (Some(x), Some(y)) = (self.plan.division(v, a), self.plan.division(v, b)) else { continue };
                        if !shared(&x.digits, &y.digits) || !seen.insert((a.min(b), a.max(b))) {
                            continue;
                        }
                        let input = (f == first).then_some(id);
                        let (earlier, later) = if at(a, input).byte() > at(b, input).byte() { (b, a) } else { (a, b) };
                        let message = format!("{} has the axes {} and {}, and both are divided over the same devices", v.path, name(earlier), name(later));
                        found.push((at(later, input), message, format!("divide the devices among them, as in chip: ({} · {})", name(earlier), name(later))));
                    }
                }
            }
        }
        for (pos, message, help) in found {
            let _: Res<()> = self.fail(pos, message, &help);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn blocks() {
        for (n, k, want) in [(32, 5, vec![6, 6, 7, 7, 6]), (32, 3, vec![11, 11, 10]), (32, 2, vec![16, 16]), (6, 4, vec![1, 2, 2, 1]), (3, 1, vec![3])] {
            assert_eq!(super::even_blocks(n, k), want);
        }
    }
}
