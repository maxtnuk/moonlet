//! The IR between the model and the system: the steps of the model, what every device has of each value, and why.

use crate::plan::Plan;
use crate::table::*;
use moonlet::verify::State;
use moonlet::{Axis, Mark, MarkKind, Name, Op, Operand, OperandAxis, Placement as Tail, Size, Type, ValueName};
use std::collections::BTreeMap;
use std::fmt::{self, Display, Formatter};

/// A model that is divided over the devices. The pass `divide` makes it.
///
/// [`Display`] writes for every value what a device has of it, and which rule says so. Other crates can read it with
/// [`Divided::values`]; to change a program, work on [`crate::Flat`] or [`moonlet::System`].
#[derive(Debug, Clone, PartialEq)]
pub struct Divided {
    pub(crate) plan: Plan,
    /// The same functions as in the plan. The inputs are the first values of each.
    pub(crate) bodies: Table<FunctionId, Body>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Body {
    pub(crate) values: Table<ValueId, Value>,
    pub(crate) steps: Vec<Step>,
    pub(crate) returned: ValueId,
    /// Axes of the returned value that are gathered at the end, in this order.
    pub(crate) gathered: Vec<AxisId>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Value {
    pub(crate) name: Name,
    /// After partial sums are added up.
    pub(crate) shape: Shape,
}

/// What a device has of a value.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Shape {
    /// The digits that divide an axis, the one that counts most first.
    pub(crate) axes: Vec<(AxisId, Vec<DigitId>)>,
    /// Digits over which it is a partial sum.
    pub(crate) partial: Vec<DigitId>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Step {
    Compute {
        /// The line of the system IR, with the names that the values have in this function.
        op: Op,
        /// The operands.
        reads: Vec<ValueId>,
        /// The results, and the digits over which each is a partial sum before it is reduced.
        makes: Vec<(ValueId, Vec<DigitId>)>,
    },
    /// Every layer of `axis` calls the function with the result of the one before.
    Repeat { function: FunctionId, axis: AxisId, layers: usize, first: ValueId, others: Vec<Argument>, makes: ValueId },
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

    /// The values of a function, inputs first, and what a device has of each. Names in it are those of the logical IR.
    pub fn values(&self, function: &str) -> Option<Vec<(&str, Type)>> {
        let f = self.plan.functions.ids().find(|f| self.plan.functions[*f].name == function)?;
        Some(self.bodies[f].values.iter().map(|v| (v.name.as_str(), self.plan.shape_type(&v.shape))).collect())
    }

    /// Whether every number points to an entry, and all steps follow the rules.
    pub(crate) fn check(&self) -> Result<(), String> {
        self.plan.check()?;
        let good = |ok: bool, what: &str| if ok { Ok(()) } else { Err(what.to_string()) };
        good(self.bodies.ids().eq(self.plan.functions.ids()), "the functions differ from those of the plan")?;
        for f in self.bodies.ids() {
            let (b, name) = (&self.bodies[f], &self.plan.functions[f].name);
            for v in b.values.iter() {
                let axes = v.shape.axes.iter().all(|(a, d)| self.plan.axes.has(*a) && d.iter().all(|d| self.plan.digits.has(*d)));
                good(axes, &format!("{name}: an axis or digit of {}", v.name))?;
                good(v.shape.partial.is_empty(), &format!("{name}: {} stays a partial sum", v.name))?;
            }
            good(b.values.has(b.returned) && b.gathered.iter().all(|a| b.values[b.returned].shape.axes.iter().any(|(x, _)| x == a)), &format!("{name}: the returned value"))?;
            for s in &b.steps {
                match s {
                    Step::Compute { op, reads, makes } => {
                        let all = reads.iter().chain(makes.iter().map(|(v, _)| v)).all(|v| b.values.has(*v));
                        good(all && makes.iter().flat_map(|(_, p)| p).all(|d| self.plan.digits.has(*d)), &format!("{name}: a value or digit of {op}"))?;
                        let types: Vec<Type> = reads.iter().map(|v| self.plan.shape_type(&b.values[*v].shape)).collect();
                        if let Some(r) = moonlet::verify::transfer(op, &types.iter().collect::<Vec<_>>()).broken.first() {
                            return Err(format!("{name}: {op}: {}", r.detail));
                        }
                    }
                    Step::Repeat { function, axis, first, others, makes, .. } => {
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
        let axis = |(a, digits): &(AxisId, Vec<DigitId>)| {
            let a = &self.axes[*a];
            Axis { name: a.name.clone(), size: a.size.map_or(Size::Unknown, Size::Exact), split: self.names(digits) }
        };
        let split: Vec<DigitId> = s.axes.iter().flat_map(|(_, d)| d.iter().copied()).collect();
        let placement = if split.is_empty() && s.partial.is_empty() {
            Tail::Full
        } else {
            let kind = |d: &DigitId| if s.partial.contains(d) { MarkKind::Partial } else { MarkKind::Replicated };
            let marks = self.digits.ids().filter(|d| !split.contains(d));
            Tail::Marks(marks.map(|d| Mark { kind: kind(&d), digit: self.names(&[d]).remove(0) }).collect())
        };
        Type { axes: s.axes.iter().map(axis).collect(), placement, owner: vec![] }
    }

    /// The other way round. `None` if it has an axis, a digit or a size that the plan does not know.
    pub(crate) fn shape_of(&self, s: &State) -> Option<Shape> {
        let digit = |d: &moonlet::Digit| self.digits.ids().find(|i| self.names(&[*i])[0] == *d);
        let digits = |all: &[moonlet::Digit]| all.iter().map(digit).collect::<Option<Vec<_>>>();
        let axis = |a: &Axis| {
            let id = self.axes.ids().find(|i| self.axes[*i].name == a.name)?;
            let size = self.axes[id].size.map_or(Size::Unknown, Size::Exact);
            (size == a.size).then_some((id, digits(&a.split)?))
        };
        let mut partial = digits(&s.partial)?;
        partial.sort();
        s.owner.is_empty().then_some(Shape { axes: s.axes.iter().map(axis).collect::<Option<_>>()?, partial })
    }

    /// An operand that is read as `s` says.
    pub(crate) fn operand(&self, name: &Name, s: &Shape) -> Operand {
        let axes = s.axes.iter().map(|(a, d)| OperandAxis { name: self.axes[*a].name.clone(), split: self.names(d) });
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
        self.plan.head(f)?;
        for id in self.bodies.ids() {
            let (b, function) = (&self.bodies[id], &self.plan.functions[id]);
            writeln!(f, "\n{}", function.name)?;
            let ty = |v: ValueId| self.plan.shape_type(&b.values[v].shape);
            let name = |v: ValueId| b.values[v].name.as_str();
            let repeated = id.index() > 0;
            for v in function.values.ids() {
                let of = divisions(&ty(v));
                let said: Vec<String> = of.iter().map(|(a, d)| format!("{a} over {d}")).collect();
                let why = match (repeated, said.is_empty()) {
                    (true, _) => "input, as where it is called".to_string(),
                    (false, true) => "input: the placement divides none of its axes".to_string(),
                    (false, false) => format!("input: the placement divides {}", said.join(", ")),
                };
                writeln!(f, "  {} : {}\n      {why}", name(v), ty(v))?;
            }
            for s in &b.steps {
                let (op, reads, makes) = match s {
                    Step::Compute { op, reads, makes } => (op, reads, makes),
                    Step::Repeat { function, axis, layers, first, makes, .. } => {
                        let (g, a) = (&self.plan.functions[*function].name, &self.plan.axes[*axis].name);
                        writeln!(f, "  {} : {}\n      {g}, {layers} times over {a}, from {}; every layer gives what it gets", name(*makes), ty(*makes), name(*first))?;
                        continue;
                    }
                };
                if let Some(d) = op.def().definition() {
                    rules.insert(op.mnemonic().to_string(), d.to_string());
                }
                let outs: Vec<String> = makes.iter().map(|(v, _)| format!("{} : {}", name(*v), ty(*v))).collect();
                writeln!(f, "  {}\n      {op}", outs.join(", "))?;
                let from: Vec<(&str, Divisions)> = reads.iter().zip(op.operands()).map(|(v, x)| (name(*v), read_as(x))).collect();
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
                        let gone: Vec<&str> = from.iter().flat_map(|(_, x)| x.keys()).filter(|a| !to.contains_key(*a)).map(|a| a.as_str()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
                        let level = over.iter().map(|d| d.level.to_string()).collect::<std::collections::BTreeSet<_>>().into_iter().collect::<Vec<_>>().join(", ");
                        writeln!(f, "      {} is summed away but divided, so each device has a part of the sum (+{}): all_reduce over {level}", gone.join(", "), digits(&over))?;
                    }
                }
                if quiet {
                    writeln!(f, "      nothing that it reads is divided")?;
                }
            }
            for a in &b.gathered {
                let over = divisions(&ty(b.returned)).remove(self.plan.axes[*a].name.as_str()).unwrap_or_default();
                writeln!(f, "  {} is returned, so it has to be whole: all_gather of {} over {over}", name(b.returned), self.plan.axes[*a].name)?;
            }
            writeln!(f, "  return {}", name(b.returned))?;
        }
        if !rules.is_empty() {
            writeln!(f, "\nrules (keep: stays divided; sum: becomes a partial sum; whole: must not be divided; * without a rule: keep)")?;
        }
        rules.values().try_for_each(|r| writeln!(f, "  {r}"))
    }
}
