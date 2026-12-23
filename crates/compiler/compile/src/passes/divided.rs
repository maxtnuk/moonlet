//! The IR between the model and the system: the steps of the model, what every device has of each value, and why.

use crate::error::IrError;
use crate::passes::links::{Links, Stage};
use crate::placement::plan::Plan;
use crate::table::*;
use moonlet::verify::{Expected, State, Stored};
use moonlet_logical::flat::Site;
use moonlet::{dtype::Elem, Axis, Mark, MarkKind, Name, Op, Operand, OperandAxis, Placement as Tail, Size, Type, ValueName};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Display, Formatter};

/// A model that is divided over the devices. The pass `divide` makes it.
///
/// [`Display`] writes for every value what a device has of it, and which rule says so. Other crates can read it with
/// [`Divided::values`]; to change a program, work on [`crate::Flat`] or [`moonlet::System`].
#[derive(Debug, Clone, PartialEq)]
pub struct Divided {
    pub(crate) plan: Plan,
    pub(crate) links: Links,
    /// The same functions as in the plan. The inputs are the first values of each.
    pub(crate) bodies: Table<FunctionId, Body>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Body {
    pub(crate) values: Table<ValueId, Value>,
    pub(crate) steps: Vec<Step>,
    /// Where the model has each step, and the `return`.
    pub(crate) sites: Vec<Site>,
    pub(crate) end: Site,
    pub(crate) returned: ValueId,
    /// The levels over which axes of the returned value are gathered at the end, in this order.
    pub(crate) gathered: Vec<(LevelId, AxisId)>,
    /// Axes of the returned value whose padding is removed after that.
    pub(crate) trimmed: Vec<AxisId>,
    /// What one group of devices gives to another one. Only in the function that is placed.
    pub(crate) sends: Vec<Send>,
}

/// A value, and two groups of devices that have different layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Send {
    pub(crate) value: ValueId,
    /// The value is a repeat, and this is the result of one of its layers. `None` for the last one.
    pub(crate) layer: Option<usize>,
    pub(crate) from: usize,
    pub(crate) to: usize,
}

/// The devices that have a value, if layers are divided. In a repeated function it says nothing: there they are those of the layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Place {
    /// Those with these layers. `None`: all devices.
    pub(crate) group: Option<usize>,
    pub(crate) why: Why,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Why {
    /// No layers are divided.
    #[default]
    Undivided,
    /// It is part of this layer.
    Layer(usize),
    /// It is computed from this value, which only they have.
    Reads(ValueId),
    /// Only they read it.
    Readers,
    /// Several groups read it, or all devices do.
    Several,
    Unread,
    /// It is returned, and does not depend on any layer.
    Returned,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Value {
    pub(crate) name: Name,
    /// `pad1` if it is a copy of the value `name`, with padding; `ss` if it is a sum that `name` is computed from.
    pub(crate) suffix: Option<Name>,
    /// After partial sums are added up. If the placement pads an input, this is what a device has after that.
    pub(crate) shape: Shape,
    pub(crate) place: Place,
}

/// What a device has of a value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Shape {
    pub(crate) axes: Vec<Extent>,
    /// Digits over which it is a partial sum.
    pub(crate) partial: Vec<DigitId>,
    pub(crate) elem: Elem,
}

/// An axis of a value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Extent {
    pub(crate) axis: AxisId,
    /// The digits that divide it, the one that counts most first.
    pub(crate) digits: Vec<DigitId>,
    pub(crate) padded: Option<Padded>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Padded {
    /// As in [`Division::padded`].
    pub(crate) to: usize,
    /// Whether the added cells are known to be 0. The type of the IR says `{0}` also after instructions that may write
    /// something else there.
    pub(crate) zero: bool,
}

impl Body {
    /// Which of the first `inputs` values are read, by their number, in the order in which that happens.
    pub(crate) fn uses(&self, inputs: usize) -> Vec<usize> {
        let mut all: Vec<usize> = vec![];
        let read = self.steps.iter().flat_map(|s| match s {
            Step::Pad { from, .. } => vec![*from],
            Step::Compute { reads, .. } => reads.clone(),
            Step::Repeat { .. } => vec![],
        });
        for v in read.chain([self.returned]).map(|v| v.index()) {
            if v < inputs && !all.contains(&v) {
                all.push(v);
            }
        }
        all
    }
}

impl Shape {
    pub(crate) fn axis(&self, a: AxisId) -> Option<&Extent> {
        self.axes.iter().find(|x| x.axis == a)
    }

    /// The same without padding. Axes that had some are whole.
    pub(crate) fn unpadded(&self) -> Shape {
        let axis = |x: &Extent| if x.padded.is_some() { Extent { axis: x.axis, digits: vec![], padded: None } } else { x.clone() };
        Shape { axes: self.axes.iter().map(axis).collect(), partial: self.partial.clone(), elem: self.elem.clone() }
    }

    /// The axes to pad, one after the other, to get from this to `to`; and what a device has after each. Only the last
    /// step takes the pieces.
    pub(crate) fn paddings(&self, to: &Shape) -> Vec<(AxisId, Shape)> {
        let mut now = self.clone();
        let mut all = vec![];
        for (k, x) in to.axes.iter().enumerate().filter(|(k, x)| x.padded.is_some() && self.axes[*k].padded.is_none()) {
            now.axes[k] = Extent { digits: vec![], ..x.clone() };
            all.push((x.axis, now.clone()));
        }
        all.last_mut().into_iter().for_each(|(_, s)| *s = to.clone());
        all
    }

    /// What is true of both. `None` if they differ in more than what is known about padding.
    pub(crate) fn common(&self, o: &Shape) -> Option<Shape> {
        let mut s = self.clone();
        for (x, y) in s.axes.iter_mut().zip(&o.axes) {
            if let (Some(p), Some(q)) = (&mut x.padded, y.padded) {
                p.zero &= q.zero;
            }
        }
        let size = |x: &Extent| x.padded.map(|p| p.to);
        let equal = |x: &Extent, y: &Extent| x.axis == y.axis && x.digits == y.digits && size(x) == size(y);
        let same = o.axes.len() == s.axes.len() && o.partial == s.partial && o.elem == s.elem && o.axes.iter().zip(&s.axes).all(|(x, y)| equal(x, y));
        same.then_some(s)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Step {
    /// Makes a copy with padding, of which a device takes its piece. It needs no communication.
    Pad { from: ValueId, makes: ValueId },
    Compute {
        /// The line of the system IR, with the names that the values have in this function.
        op: Op,
        /// The operands.
        reads: Vec<ValueId>,
        /// The results, and the digits over which each is a partial sum before it is reduced.
        makes: Vec<(ValueId, Vec<DigitId>)>,
        /// It is the first part of this instruction, which needs an axis whole that is divided.
        part_of: Option<Name>,
    },
    /// Every layer of `axis` calls the function with the result of the one before.
    Repeat { function: FunctionId, axis: AxisId, layers: usize, first: ValueId, others: Vec<Argument>,
        /// The inputs that a layer reads, by their number, in this order.
        uses: Vec<usize>, makes: ValueId },
}

/// What the layers read beyond the value that they pass on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Argument {
    /// All of them the same.
    Shared(ValueId),
    /// Each its own entry of an input.
    Entry(ValueId),
}

/// The axes that are divided, by name.
type Divisions = BTreeMap<String, String>;

impl Divided {
    /// The placement that it follows.
    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// The values of a function, inputs first, and what a device has of each. Names in it are those of the logical IR. If layers
    /// are divided, the types of the function that is placed say which devices have a value. An input with an entry for each layer is
    /// where they are, and the values of a repeated function are where the layer is; the types do not say that.
    pub fn values(&self, function: &str) -> Option<Vec<(&str, Type)>> {
        let f = self.plan.functions.ids().find(|f| self.plan.functions[*f].name == function)?;
        Some(self.bodies[f].values.iter().map(|v| (v.name.as_str(), self.type_of(v))).collect())
    }

    fn type_of(&self, v: &Value) -> Type {
        Type { owner: self.plan.owner(v.place.group), ..self.plan.shape_type(&v.shape) }
    }

    /// The axis of layers, if they are divided and `v` has an entry for each.
    fn divided_entry(&self, s: &Step, v: ValueId) -> Option<&Name> {
        let Step::Repeat { axis, others, .. } = s else { return None };
        (self.plan.divides_layers(*axis) && others.contains(&Argument::Entry(v))).then(|| &self.plan.axes[*axis].name)
    }

    /// Which devices have a value, and why.
    fn place(&self, b: &Body, v: ValueId, f: &mut Formatter) -> fmt::Result {
        let p = b.values[v].place;
        let on = p.group.map_or("on all devices".to_string(), |g| format!("on {}", self.plan.group_name(g)));
        let why = match p.why {
            Why::Undivided => return Ok(()),
            Why::Layer(l) => format!("where layer {l} is"),
            Why::Reads(x) => format!("where {} is", b.values[x].name),
            Why::Readers => "only these read it".to_string(),
            Why::Several => "it is read in several places".to_string(),
            Why::Unread => "nothing reads it".to_string(),
            Why::Returned => "it is returned and no layer is needed for it".to_string(),
        };
        writeln!(f, "      {on}: {why}")
    }

    /// Whether every number points to an entry, and all steps follow the rules.
    pub(crate) fn check(&self) -> Result<(), IrError> {
        self.plan.check()?;
        let good = |ok: bool, what: &str| if ok { Ok(()) } else { Err(IrError::Unfit(what.to_string())) };
        good(self.bodies.ids().eq(self.plan.functions.ids()), "the functions differ from those of the plan")?;
        for f in self.bodies.ids() {
            let (b, name) = (&self.bodies[f], &self.plan.functions[f].name);
            for v in b.values.iter() {
                let axes = v.shape.axes.iter().all(|x| self.plan.axes.has(x.axis) && x.digits.iter().all(|d| self.plan.digits.has(*d)));
                good(axes, &format!("{name}: an axis or digit of {}", v.name))?;
                good(v.shape.partial.is_empty(), &format!("{name}: {} stays a partial sum", v.name))?;
                good(v.place.group.is_none_or(|g| self.plan.layers.as_ref().is_some_and(|l| g < l.blocks.len())), &format!("{name}: the devices of {}", v.name))?;
            }
            good(b.values.has(b.returned) && b.gathered.iter().map(|(_, a)| a).chain(&b.trimmed).all(|a| b.values[b.returned].shape.axis(*a).is_some()), &format!("{name}: the returned value"))?;
            let groups = self.plan.layers.as_ref().map_or(0, |l| l.blocks.len());
            for s in &b.sends {
                good(f.index() == 0 && b.values.has(s.value) && s.from != s.to && s.from < groups && s.to < groups, &format!("{name}: what is sent"))?;
            }
            for s in &b.steps {
                match s {
                    Step::Pad { from, makes } => {
                        good(b.values.has(*from) && b.values.has(*makes), &format!("{name}: a value that is padded"))?;
                        let (x, y) = (&b.values[*from].shape, &b.values[*makes].shape);
                        let whole = x.axes.iter().zip(&y.axes).all(|(x, y)| x == y || x.axis == y.axis && x.digits.is_empty() && x.padded.is_none() && y.padded.is_some());
                        good(x.axes.len() == y.axes.len() && whole, &format!("{name}: the padding of {}", b.values[*from].name))?;
                    }
                    Step::Compute { op, reads, makes, .. } => {
                        let all = reads.iter().chain(makes.iter().map(|(v, _)| v)).all(|v| b.values.has(*v));
                        good(all && makes.iter().flat_map(|(_, p)| p).all(|d| self.plan.digits.has(*d)), &format!("{name}: a value or digit of {op}"))?;
                        let types: Vec<Type> = reads.iter().map(|v| self.plan.shape_type(&b.values[*v].shape)).collect();
                        let done = moonlet::verify::transfer(op, &types.iter().collect::<Vec<_>>());
                        if let Some(r) = done.broken.first() {
                            return Err(IrError::Unfit(format!("{name}: {op}: {}", r.detail)));
                        }
                        if let Some(Expected::Regrouped { state, read, made }) = done.expected {
                            state.regrouped(&read, &made, &|d| self.plan.count(d)).map_err(|e| IrError::Unfit(format!("{name}: {op}: {e}")))?;
                        }
                    }
                    Step::Repeat { function, axis, first, others, uses, makes, .. } => {
                        good(uses.iter().all(|k| *k <= others.len()), &format!("{name}: what a layer reads"))?;
                        let args = others.iter().map(|a| match a {
                            Argument::Shared(v) | Argument::Entry(v) => *v,
                        });
                        good([*first, *makes].into_iter().chain(args).all(|v| b.values.has(v)), &format!("{name}: a value of a repeat"))?;
                        good(self.bodies.has(*function) && self.plan.axes.has(*axis), &format!("{name}: what a repeat calls"))?;
                    }
                }
            }
        }
        Ok(())
    }
}

impl Plan {
    /// The type of the system IR.
    pub(crate) fn shape_type(&self, s: &Shape) -> Type {
        let axis = |x: &Extent| {
            let a = &self.axes[x.axis];
            Axis { name: a.name.clone(), size: a.size_with(x.padded.map(|p| p.to)), split: self.names(&x.digits) }
        };
        let split: Vec<DigitId> = s.axes.iter().flat_map(|x| x.digits.iter().copied()).collect();
        let placement = if split.is_empty() && s.partial.is_empty() {
            Tail::Full
        } else {
            let kind = |d: &DigitId| if s.partial.contains(d) { MarkKind::Partial } else { MarkKind::Replicated };
            let marks = self.digits.ids().filter(|d| !split.contains(d));
            Tail::Marks(marks.map(|d| Mark { kind: kind(&d), digit: self.names(&[d]).remove(0) }).collect())
        };
        Type { axes: s.axes.iter().map(axis).collect(), elem: s.elem.clone(), placement, owner: vec![] }
    }

    /// The other way round. `None` if it has an axis, a digit or a size that the plan does not know. A type does not say what is in
    /// padded cells, so they are not known to be 0. `said` is the element type in the model, for instructions that take it from there.
    pub(crate) fn shape_of(&self, s: &State, said: &Elem) -> Option<Shape> {
        let digit = |d: &moonlet::Digit| self.digits.ids().find(|i| self.names(&[*i])[0] == *d);
        let digits = |all: &[moonlet::Digit]| all.iter().map(digit).collect::<Option<Vec<_>>>();
        let axis = |a: &Axis| {
            let id = self.axes.ids().find(|i| self.axes[*i].name == a.name)?;
            let (size, padded) = match a.size {
                Size::Padded { actual, to, .. } => (Some(actual), Some(Padded { to, zero: false })),
                Size::Exact(n) => (Some(n), None),
                Size::UpTo(max) => (Some(max), None),
                Size::PaddedUpTo { max, parts, .. } => (Some(max), Some(Padded { to: parts, zero: false })),
                Size::Unknown => (None, None),
            };
            (size == self.axes[id].size && a.size.bound().is_some() == self.axes[id].bounded).then_some(Extent { axis: id, digits: digits(&a.split)?, padded })
        };
        let elem = if let Stored::As(elem) = &s.elem { elem.clone() } else { said.clone() };
        let mut partial = digits(&s.partial)?;
        partial.sort();
        s.owner.is_empty().then_some(Shape { axes: s.axes.iter().map(axis).collect::<Option<_>>()?, partial, elem })
    }

    /// An operand that is read as `s` says.
    pub(crate) fn operand(&self, name: &Name, s: &Shape) -> Operand {
        let axes = s.axes.iter().map(|x| OperandAxis { name: self.axes[x.axis].name.clone(), split: self.names(&x.digits) });
        Operand { value: local(name), axes: axes.collect() }
    }
}

/// The name of a value that belongs to no layer.
pub(crate) fn local(name: &Name) -> ValueName {
    ValueName { base: name.clone(), layer: None, suffix: vec![] }
}

fn digits(all: &[moonlet::Digit]) -> String {
    all.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("·")
}

/// The axes of a type that are divided, and over what.
fn divisions(ty: &Type) -> Divisions {
    ty.axes.iter().filter(|a| !a.split.is_empty()).map(|a| (a.name.to_string(), digits(&a.split))).collect()
}

/// `x[tok, hidden/chip]` says how an operand is read; here is the same as a table.
fn read_as(x: &Operand) -> Divisions {
    x.axes.iter().filter(|a| !a.split.is_empty()).map(|a| (a.name.to_string(), digits(&a.split))).collect()
}

impl Display for Divided {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        let mut rules: BTreeMap<String, String> = BTreeMap::new();
        let mut used: BTreeSet<LevelId> = BTreeSet::new();
        self.plan.head(f)?;
        for id in self.bodies.ids() {
            let (b, function) = (&self.bodies[id], &self.plan.functions[id]);
            writeln!(f, "\n{}", function.name)?;
            let ty = |v: ValueId| self.type_of(&b.values[v]);
            let name = |v: ValueId| b.values[v].suffix.as_ref().map_or(b.values[v].name.to_string(), |s| format!("{}.{s}", b.values[v].name));
            let repeated = id.index() > 0;
            let place = |v: ValueId, f: &mut Formatter| self.place(b, v, f);
            // each is told where it is first needed
            let sent = |v: ValueId, layer: Option<usize>| b.sends.iter().filter(move |s| (s.value, s.layer) == (v, layer));
            for v in function.values.ids() {
                let of = divisions(&ty(v));
                let said: Vec<String> = of.iter().map(|(a, d)| format!("{a} over {d}")).collect();
                let why = match (repeated, said.is_empty()) {
                    (true, _) => "input, as where it is called".to_string(),
                    (false, true) => "input: the placement divides none of its axes".to_string(),
                    (false, false) => format!("input: the placement divides {}", said.join(", ")),
                };
                writeln!(f, "  {} : {}\n      {why}", name(v), ty(v))?;
                match b.steps.iter().find_map(|s| self.divided_entry(s, v)) {
                    Some(axis) if !repeated => writeln!(f, "      each device loads the entries for its own layers of {axis}")?,
                    _ => place(v, f)?,
                }
                for a in ty(v).axes.iter().filter(|_| !repeated) {
                    if let Size::PaddedUpTo { parts, .. } = a.size {
                        writeln!(f, "      the size of {} is known when the program starts: every device loads all entries, adds zeros up to a multiple of {parts}, and keeps its piece", a.name)?;
                    }
                    let Size::Padded { actual, to, .. } = a.size else { continue };
                    let mine = b.values[v].shape.axes.iter().filter(|x| self.plan.axes[x.axis].name == a.name);
                    let pieces: usize = mine.flat_map(|x| &x.digits).map(|d| self.plan.digits[*d].count).product();
                    writeln!(f, "      {actual} entries of {} do not make {pieces} equal pieces: every device loads all of them, adds zeros up to {to}, and keeps its piece", a.name)?;
                }
            }
            for s in &b.steps {
                let (op, reads, makes, part_of) = match s {
                    Step::Compute { op, reads, makes, part_of } => (op, reads, makes, part_of),
                    Step::Pad { from, makes } => {
                        let steps = b.values[*from].shape.paddings(&b.values[*makes].shape);
                        let axes: Vec<&str> = steps.iter().map(|(a, _)| self.plan.axes[*a].name.as_str()).collect();
                        writeln!(f, "  {} : {}", name(*makes), ty(*makes))?;
                        writeln!(f, "      {} is whole on every device, but {} is divided with padding where it is used next:", name(*from), axes.join(", "))?;
                        writeln!(f, "      every device adds the same zeros and keeps its piece")?;
                        place(*makes, f)?;
                        continue;
                    }
                    Step::Repeat { function, axis, layers, first, makes, .. } => {
                        let (g, a) = (&self.plan.functions[*function].name, &self.plan.axes[*axis].name);
                        writeln!(f, "  {} : {}\n      {g}, {layers} times over {a}, from {}; every layer gives what it gets", name(*makes), ty(*makes), name(*first))?;
                        if self.plan.divides_layers(*axis) {
                            let mut start = 0;
                            for (k, n) in self.plan.layers.iter().flat_map(|l| l.blocks.iter().enumerate()).filter(|(_, n)| **n > 0) {
                                let which = if *n == 1 { format!("layer {start}") } else { format!("layers {start} to {}", start + n - 1) };
                                writeln!(f, "      {which}: on {}", self.plan.group_name(k))?;
                                start += n;
                            }
                            for l in 0..layers - 1 {
                                for s in sent(*makes, Some(l)) {
                                    writeln!(f, "      layer {} reads the result of layer {l}: send from {} to {}", l + 1, self.plan.group_name(s.from), self.plan.group_name(s.to))?;
                                }
                            }
                        }
                        place(*makes, f)?;
                        continue;
                    }
                };
                if let Some(d) = op.def().definition() {
                    rules.insert(op.mnemonic().to_string(), d.to_string());
                }
                let outs: Vec<String> = makes.iter().map(|(v, _)| format!("{} : {}", name(*v), ty(*v))).collect();
                writeln!(f, "  {}\n      {op}", outs.join(", "))?;
                if let Some(p) = part_of {
                    writeln!(f, "      {p} needs all of an axis that is divided. So it is done in parts, and this is the first: a sum over the piece of each device")?;
                }
                let from: Vec<(String, Divisions)> = reads.iter().zip(op.operands()).map(|(v, x)| (name(*v), read_as(x))).collect();
                for (v, (n, now)) in reads.iter().zip(&from) {
                    let had = divisions(&ty(*v));
                    for (a, d) in now.iter().filter(|(a, _)| !had.contains_key(*a)) {
                        writeln!(f, "      {n} is whole on every device; only the piece {a}/{d} is read")?;
                    }
                }
                let mut quiet = true;
                for (v, partial) in makes {
                    let to = divisions(&ty(*v));
                    for (a, d) in &to {
                        quiet = false;
                        let whose = from.iter().find(|(_, x)| x.get(a) == Some(d)).map(|(n, _)| format!("{a} stays divided over {d}, as in {n}"));
                        // rename gives an axis another name
                        let other = || from.iter().find_map(|(n, x)| Some(format!("{a} is divided over {d}, as {} in {n}", x.iter().find(|(_, y)| *y == d)?.0)));
                        writeln!(f, "      {}", whose.or_else(other).unwrap_or_else(|| format!("{a} is divided over {d}")))?;
                    }
                    if !partial.is_empty() {
                        quiet = false;
                        let over = self.plan.names(partial);
                        let gone: Vec<&str> = from.iter().flat_map(|(_, x)| x.keys()).filter(|a| !to.contains_key(*a)).map(|a| a.as_str()).collect::<BTreeSet<_>>().into_iter().collect();
                        let order = self.links.reduction(&self.plan, partial).map_err(|_| fmt::Error)?;
                        used.extend(order.iter().map(|(l, _)| *l));
                        let step = |(l, stages): &(LevelId, &[Stage])| match stages.len() {
                            0 => self.plan.levels[*l].name.to_string(),
                            n => format!("{} in {n} stages", self.plan.levels[*l].name),
                        };
                        let steps: Vec<String> = order.iter().map(step).collect();
                        let why = if steps.len() > 1 { " (the inner level first)" } else { "" };
                        writeln!(f, "      {} is summed away but divided, so each device has a part of the sum (+{}): all_reduce over {}{why}", gone.join(", "), digits(&over), steps.join(", then "))?;
                        let part = |l: &LevelId| self.links.joint(*l).staged() && self.plan.digits.ids().any(|d| self.plan.digits[d].level == *l && !partial.contains(&d));
                        for (l, _) in order.iter().filter(|(l, _)| part(l)) {
                            writeln!(f, "      only a part of {} is added up. The IR has stages only for all of it, so this is one step over the links of the level", self.plan.levels[*l].name)?;
                        }
                    }
                }
                if quiet {
                    writeln!(f, "      nothing that it reads is divided")?;
                }
                place(makes[0].0, f)?;
            }
            for s in b.sends.iter().filter(|s| s.layer.is_none()) {
                writeln!(f, "  {} is on {}, and {} reads it too: send", name(s.value), self.plan.group_name(s.from), self.plan.group_name(s.to))?;
            }
            used.extend(b.sends.iter().map(|s| self.plan.digits[self.plan.hops(s.from, s.to)[0].0].level));
            if !b.gathered.is_empty() {
                used.extend(b.gathered.iter().map(|(l, _)| *l));
                let steps: Vec<String> = b.gathered.iter().map(|(l, a)| format!("{} over {}", self.plan.axes[*a].name, self.plan.levels[*l].name)).collect();
                let axes: BTreeSet<AxisId> = b.gathered.iter().map(|(_, a)| *a).collect();
                let why = if steps.len() > axes.len() { " (the digit that counts least first, so that neighbouring pieces are joined)" } else { "" };
                writeln!(f, "  {} is returned, so it has to be whole: all_gather of {}{why}", name(b.returned), steps.join(", then "))?;
            }
            for a in &b.trimmed {
                writeln!(f, "  {} is padded in it, and the added cells do not belong to the result: trim", self.plan.axes[*a].name)?;
            }
            writeln!(f, "  return {}", name(b.returned))?;
        }
        if !used.is_empty() {
            writeln!(f, "\nlinks (stages: devices that are joined by faster links make their sums first)")?;
        }
        used.iter().try_for_each(|l| writeln!(f, "  {}: {}", self.plan.levels[*l].name, self.links.joint(*l).show()))?;
        if !rules.is_empty() {
            writeln!(f, "\nrules (keep: stays divided; sum: becomes a partial sum; whole: must not be divided; * without a rule: keep)")?;
        }
        rules.values().try_for_each(|r| writeln!(f, "  {r}"))
    }
}
